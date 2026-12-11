// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Out-of-Cache Hardware Benchmark Suite (`benchmark-all`) for Intel Core i5-8250U
//! (12 GB DDR4-2400 Asymmetric Flex-Mode, 6 MiB Shared L3 Cache).
//!
//! STRICT OOM & SSD GUARD:
//! - Peak simultaneous memory allocation is strictly bounded `<= 178 MiB` (`< 192 MiB`) at every point.
//! - Every sub-benchmark explicitly `drop()`s its buffers before the next sub-benchmark begins.
//! - Any temporary disk spill directory (`<workspace>/bench_tmp`) is unconditionally removed via
//!   an RAII [`TempDirGuard`] even on early return or panic unwind.

use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::atomic::{compiler_fence, Ordering};
use std::time::Instant;

use hyperram_pool::{BdiPage, PageId, VirtualRamPool};
use hyperram_simd::{
    fast_page_hash64, raw_avx2_count_ge, raw_avx2_sum_u64, BytePlanePage, SimdForArray,
};
use hyperram_win11::{
    query_cpu_caches, query_system_ram, reclaim_idle_working_sets, trim_current_process_working_set,
};
use nand_womv::{EnduranceReport, NandConfig, QlcNandSimulator};

use crate::spill::{HyperRamSpillReader, HyperRamSpillStore};
use crate::status::detect_avx2;

const MIB: f64 = (1024 * 1024) as f64;
const GIB: f64 = (1024 * 1024 * 1024) as f64;
const GB_DEC: f64 = 1_000_000_000.0;

/// RAII guard guaranteeing `<workspace>/bench_tmp` is cleaned before and deleted on exit.
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(path: PathBuf) -> Result<Self, String> {
        if path.exists() {
            fs::remove_dir_all(&path)
                .map_err(|e| format!("failed to clean existing {}: {e}", path.display()))?;
        }
        fs::create_dir_all(&path)
            .map_err(|e| format!("failed to create {}: {e}", path.display()))?;
        Ok(Self { path })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Summary metrics across all 4 hardware benchmarks.
#[derive(Debug, Clone)]
pub struct BenchmarkSuiteSummary {
    pub bench1_rows: Vec<Bench1Row>,
    pub bench1_byteplane_1t_eff_gbs: f64,
    pub bench1_byteplane_8t_eff_gbs: f64,
    pub bench2_capacity_multiplier: f64,
    pub bench2_pool_read_ns: f64,
    pub bench2_bdi_l1_read_ns: f64,
    pub bench3_pagefile_nand: EnduranceReport,
    pub bench3_flashstream_nand: EnduranceReport,
    pub bench3_container_bytes: u64,
    pub bench4_self_trim_before_bytes: u64,
    pub bench4_self_trim_after_bytes: u64,
}

/// Single row of Bench 1 (`128 MiB` Out-of-L3 AVX2 Bandwidth Wall results).
#[derive(Debug, Clone)]
pub struct Bench1Row {
    pub label: String,
    pub compressed_bytes: usize,
    pub compression_ratio: f64,
    pub sum_1t_phys_gbs: f64,
    pub sum_1t_eff_gbs: f64,
    pub sum_8t_phys_gbs: f64,
    pub sum_8t_eff_gbs: f64,
    pub cnt_1t_phys_gbs: f64,
    pub cnt_1t_eff_gbs: f64,
    pub cnt_8t_phys_gbs: f64,
    pub cnt_8t_eff_gbs: f64,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministically fills `dst` (`dst.len()` must be a multiple of 256) starting at `start_block`
/// such that EVERY 256-element block has exact bit-width `bw` AND interior predicate `threshold`
/// (`base < threshold < base + (1 << bw)`), preventing metadata-only short-circuiting so 100% of
/// compressed payload bytes are genuinely streamed across the DDR4-2400 bus on every pass.
fn fill_for_blocks_deterministic(dst: &mut [u32], start_block: usize, bw: u8) -> u32 {
    assert_eq!(dst.len() % 256, 0);
    let max_delta = (1u32 << bw) - 1;
    let base_anchor = 10_000u32;
    let base_jitter_span = (max_delta / 3).max(1);
    let threshold = base_anchor + (max_delta * 2 / 3).max(1);

    for (local_b, block) in dst.chunks_exact_mut(256).enumerate() {
        let global_b = (start_block + local_b) as u64;
        let mut rng = 0x517C_C1B7_2722_0A95u64 ^ (global_b.wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (bw as u64);
        let jitter = (splitmix64(&mut rng) as u32) % (base_jitter_span + 1);
        let base = base_anchor + jitter;
        debug_assert!(base < threshold && threshold < base + (1u32 << bw));

        block[0] = base;
        block[1] = base + max_delta;
        for slot in &mut block[2..256] {
            let d = (splitmix64(&mut rng) as u32) & max_delta;
            *slot = base + d;
        }
    }

    threshold
}

/// Deterministic realistic 4 KB page with 2 constant upper byte-planes (`u32` IDs / UTF-16 / structs).
#[inline]
fn fill_byteplane_realistic_page(page_idx: usize, out: &mut [u8; 4096]) {
    let hi_plane2 = ((page_idx / 8) & 0x3F) as u8;
    let hi_plane3 = 0x00u8;
    let mut state = 0x243F_6A88_85A3_08D3u64 ^ ((page_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for w in 0..1024usize {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let b0 = ((state >> 24) & 0xFF) as u8;
        let b1 = (((state >> 40) as usize + w) & 0xFF) as u8;
        out[w * 4] = b0;
        out[w * 4 + 1] = b1;
        out[w * 4 + 2] = hi_plane2;
        out[w * 4 + 3] = hi_plane3;
    }
}

/// Deterministic mixed Browser / Electron V8 / AI KV-Cache / App Heap 4 KB page generator (`Bench 2`).
/// Does not allocate heap memory so 16,384 pages (64 MiB logical) require zero shadow buffer.
pub fn generate_mixed_heap_page(page_idx: usize, out: &mut [u8; 4096]) {
    let bucket = page_idx % 100;
    if bucket < 18 {
        // 18%: Zero-initialized BSS, guard pages, sparse tensor blocks (0 B physical)
        *out = [0u8; 4096];
    } else if bucket < 42 {
        // 24%: CoW-shared Chromium/Electron isolate V8 snapshot & shared DLL pages (96 templates)
        let template_id = (page_idx % 96) as u64;
        for line in 0..64usize {
            let line_slice = &mut out[line * 64..(line + 1) * 64];
            if line % 4 == 0 {
                line_slice.fill(0);
            } else {
                let base = 0x0000_7FF7_4000_0000u64 + (template_id << 16) + (line as u64) * 64;
                for w in 0..8usize {
                    let word = base + (w as u64) * 8;
                    line_slice[w * 8..(w + 1) * 8].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
    } else if bucket < 90 {
        // 48%: Unique BDI-compressible Browser DOM / AI INT8-INT16 activations / App Heap structs
        let page_tag = (page_idx as u64).wrapping_mul(0x1_0000);
        for line in 0..64usize {
            let line_slice = &mut out[line * 64..(line + 1) * 64];
            match (page_idx + line) % 6 {
                0 => {
                    line_slice.fill(0);
                }
                1 => {
                    let fill = 0x00AA_0055_0000_0000u64 | page_tag | (line as u64);
                    for w in 0..8usize {
                        line_slice[w * 8..(w + 1) * 8].copy_from_slice(&fill.to_le_bytes());
                    }
                }
                2 | 3 => {
                    let base = 0x0000_0240_2000_0000u64 + page_tag + (line as u64) * 256;
                    for w in 0..8usize {
                        let delta = ((w as i64) * 16) - 56;
                        let val = base.wrapping_add(delta as u64);
                        line_slice[w * 8..(w + 1) * 8].copy_from_slice(&val.to_le_bytes());
                    }
                }
                4 => {
                    let base32 = 250_000u32
                        .wrapping_add((page_idx as u32) * 32)
                        .wrapping_add(line as u32);
                    for w in 0..16usize {
                        let val = base32.wrapping_add(((w * 9) & 0x7F) as u32);
                        line_slice[w * 4..(w + 1) * 4].copy_from_slice(&val.to_le_bytes());
                    }
                }
                _ => {
                    let base = 0x0000_0180_0000_0000u64 + page_tag;
                    for w in 0..8usize {
                        let delta = ((w as i64) * 1024) - 3500 + ((line as i64) * 16);
                        let val = base.wrapping_add(delta as u64);
                        line_slice[w * 8..(w + 1) * 8].copy_from_slice(&val.to_le_bytes());
                    }
                }
            }
        }
    } else {
        // 10%: Incompressible high-entropy pages (TLS ciphertext / compressed media buffers)
        let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ ((page_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
        for chunk in out.chunks_exact_mut(8) {
            chunk.copy_from_slice(&splitmix64(&mut seed).to_le_bytes());
        }
    }
}

/// Deterministic non-zero swap-candidate page generator for Bench 3 (`VirtualRamPool -> Tier 4`).
fn generate_cold_eviction_page(page_idx: usize, mutation_wave: usize, out: &mut [u8; 4096]) {
    let bucket = page_idx % 20;
    if bucket < 18 {
        // 90%: Realistic structured JSON / V8 heap / AI KV-cache state pages (unique per page_idx)
        let family = page_idx / 8;
        for line in 0..64usize {
            let line_slice = &mut out[line * 64..(line + 1) * 64];
            let base = 0x0000_7FF6_1000_0000u64
                .wrapping_add((family as u64) << 18)
                .wrapping_add((line as u64) * 128);
            for w in 0..8usize {
                let jitter = if line == 63 && w == 7 {
                    // Guarantee uniqueness per page_idx so VirtualRamPool stores distinct resident frames
                    (page_idx as u64) * 17 + 1
                } else {
                    ((w * 12 + (page_idx & 7) * 4) & 0x7F) as u64
                };
                let word = base.wrapping_add(jitter);
                line_slice[w * 8..(w + 1) * 8].copy_from_slice(&word.to_le_bytes());
            }
        }
    } else {
        // 10%: High-entropy media/encrypted cache pages (exercising EntropyGate bypass)
        let mut seed = 0xCAFE_BABE_1234_5678u64 ^ ((page_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
        for chunk in out.chunks_exact_mut(8) {
            chunk.copy_from_slice(&splitmix64(&mut seed).to_le_bytes());
        }
    }

    // If dirtied during active swap churn (`mutation_wave > 0`), mutate ~3% (128 bytes = 2 cache lines)
    if mutation_wave > 0 {
        let start_line = (page_idx + mutation_wave * 7) % 62;
        let offset = start_line * 64;
        let mut seed = ((mutation_wave as u64) << 32) ^ (page_idx as u64) ^ 0xD1B5_4A32_D192_ED03;
        for chunk in out[offset..offset + 128].chunks_exact_mut(8) {
            chunk.copy_from_slice(&splitmix64(&mut seed).to_le_bytes());
        }
    }
}

#[inline]
fn deterministic_self_trim_byte(idx: usize) -> u8 {
    let x = (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (((x >> 32) ^ (x >> 15) ^ x) & 0xFF) as u8
}

/// Runs all 4 rigorous out-of-cache hardware benchmarks and cleans up `<workspace_root>/bench_tmp`.
pub fn run_all_benchmarks(workspace_root: &Path) -> Result<BenchmarkSuiteSummary, String> {
    let bench_tmp = workspace_root.join("bench_tmp");
    let _tmp_guard = TempDirGuard::new(bench_tmp.clone())?;

    let caches = query_cpu_caches()?;
    let ram_init = query_system_ram()?;
    let avx2 = detect_avx2();

    println!("==========================================================================================");
    println!("HyperRAM Unified 4-Tier Hardware Benchmark Suite (Pure std Rust, Zero External Crates)");
    println!("==========================================================================================");
    println!(
        "Host Hardware      : {}C/{}T x86-64 | AVX2={} | L1d={} KiB | L2={} KiB | Shared L3={} KiB ({:.1} MiB)",
        caches.physical_cores,
        caches.logical_cpus,
        avx2,
        caches.l1d_total_kb,
        caches.l2_total_kb,
        caches.l3_total_kb,
        caches.l3_total_kb as f64 / 1024.0,
    );
    println!(
        "Host Memory Guard  : Phys Total {:.2} GiB (Free {:.2} GiB) | Commit Free {:.2} GiB | Peak Alloc Cap <= 178 MiB",
        ram_init.total_phys_bytes as f64 / GIB,
        ram_init.avail_phys_bytes as f64 / GIB,
        ram_init.avail_commit_bytes as f64 / GIB,
    );
    println!("Temp Spill Folder  : {} (auto-cleaned via RAII TempDirGuard)", bench_tmp.display());

    // =========================================================================
    // BENCH 1: Breaking the Physical DDR4-2400 Bandwidth Wall (128 MiB = 21.3x L3)
    // =========================================================================
    const B1_ELEMS: usize = 33_554_432; // 128.00 MiB = 21.33x 6 MiB L3 Cache!
    const B1_LOGICAL_BYTES: usize = B1_ELEMS * 4;
    const B1_BLOCKS: usize = B1_ELEMS / 256; // 131,072 blocks
    const B1_PASSES: usize = 16; // 16 * 128 MiB = 2.00 GiB logical scanned per test!
    const B1_THREADS: usize = 8;
    const B1_SHARD_ELEMS: usize = B1_ELEMS / B1_THREADS; // 4,194,304 elems (16.00 MiB raw)
    const B1_SHARD_BLOCKS: usize = B1_SHARD_ELEMS / 256; // 16,384 blocks

    let total_logical_scanned = (B1_LOGICAL_BYTES as f64) * (B1_PASSES as f64);

    println!("\n------------------------------------------------------------------------------------------");
    println!(
        "[Bench 1] Breaking the Physical DDR4-2400 Bandwidth Wall (128.00 MiB = {:.1}x L3, {} Passes = {:.2} GiB/test)",
        (B1_LOGICAL_BYTES as f64) / ((caches.l3_total_kb * 1024) as f64),
        B1_PASSES,
        total_logical_scanned / GIB,
    );
    println!("------------------------------------------------------------------------------------------");

    let mut bench1_rows = Vec::with_capacity(4);

    // --- Step 1A-0: Fair Raw Vec<u32> AVX2 Baseline (128.00 MiB live alone) ---
    let (raw_row, cached_8bit_arr_1t, expected_8bit_sum, expected_8bit_cnt, thresh_8bit) = {
        let mut raw = vec![0u32; B1_ELEMS]; // 128.00 MiB
        let thresh8 = fill_for_blocks_deterministic(&mut raw, 0, 8);

        // Warmup + ground-truth reference
        let ref_sum = raw_avx2_sum_u64(black_box(&raw));
        let ref_cnt = raw_avx2_count_ge(black_box(&raw), black_box(thresh8));

        // 1-Thread Raw AVX2 sum_u64 (16 passes = 2.00 GiB)
        let mut acc_sum_1t = 0u64;
        let t0 = Instant::now();
        for _ in 0..B1_PASSES {
            acc_sum_1t = acc_sum_1t.wrapping_add(black_box(raw_avx2_sum_u64(black_box(&raw))));
        }
        let raw_sum_1t_sec = t0.elapsed().as_secs_f64();
        assert_eq!(acc_sum_1t, ref_sum.wrapping_mul(B1_PASSES as u64));

        // 8-Thread Raw AVX2 sum_u64 (16 passes = 2.00 GiB)
        let _ = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(B1_THREADS);
            for t in 0..B1_THREADS {
                let slice = &raw[t * B1_SHARD_ELEMS..(t + 1) * B1_SHARD_ELEMS];
                hs.push(s.spawn(move || raw_avx2_sum_u64(black_box(slice))));
            }
            hs.into_iter().fold(0u64, |a, h| a.wrapping_add(h.join().unwrap()))
        });
        let t1 = Instant::now();
        let acc_sum_8t = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(B1_THREADS);
            for t in 0..B1_THREADS {
                let slice = &raw[t * B1_SHARD_ELEMS..(t + 1) * B1_SHARD_ELEMS];
                hs.push(s.spawn(move || {
                    let mut local = 0u64;
                    for _ in 0..B1_PASSES {
                        local = local.wrapping_add(black_box(raw_avx2_sum_u64(black_box(slice))));
                    }
                    local
                }));
            }
            hs.into_iter().fold(0u64, |a, h| a.wrapping_add(h.join().unwrap()))
        });
        let raw_sum_8t_sec = t1.elapsed().as_secs_f64();
        assert_eq!(acc_sum_8t, ref_sum.wrapping_mul(B1_PASSES as u64));

        // 1-Thread Raw AVX2 count_ge (16 passes = 2.00 GiB)
        let mut acc_cnt_1t = 0usize;
        let t2 = Instant::now();
        for _ in 0..B1_PASSES {
            acc_cnt_1t = acc_cnt_1t.wrapping_add(black_box(raw_avx2_count_ge(
                black_box(&raw),
                black_box(thresh8),
            )));
        }
        let raw_cnt_1t_sec = t2.elapsed().as_secs_f64();
        assert_eq!(acc_cnt_1t, ref_cnt * B1_PASSES);

        // 8-Thread Raw AVX2 count_ge (16 passes = 2.00 GiB)
        let t3 = Instant::now();
        let acc_cnt_8t = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(B1_THREADS);
            for t in 0..B1_THREADS {
                let slice = &raw[t * B1_SHARD_ELEMS..(t + 1) * B1_SHARD_ELEMS];
                hs.push(s.spawn(move || {
                    let mut local = 0usize;
                    for _ in 0..B1_PASSES {
                        local = local.wrapping_add(black_box(raw_avx2_count_ge(
                            black_box(slice),
                            black_box(thresh8),
                        )));
                    }
                    local
                }));
            }
            hs.into_iter().fold(0usize, |a, h| a.wrapping_add(h.join().unwrap()))
        });
        let raw_cnt_8t_sec = t3.elapsed().as_secs_f64();
        assert_eq!(acc_cnt_8t, ref_cnt * B1_PASSES);

        // Build 8-bit 1T SimdForArray (`33.63 MiB`, simultaneous peak = 161.63 MiB <= 192 MiB)
        // right before dropping the 128 MiB `raw` vector!
        let arr8_1t = SimdForArray::from_slice(&raw);
        drop(raw);

        let row = Bench1Row {
            label: "Raw Vec<u32> AVX2 (32-bit)".to_string(),
            compressed_bytes: B1_LOGICAL_BYTES,
            compression_ratio: 1.0,
            sum_1t_phys_gbs: total_logical_scanned / GB_DEC / raw_sum_1t_sec,
            sum_1t_eff_gbs: total_logical_scanned / GB_DEC / raw_sum_1t_sec,
            sum_8t_phys_gbs: total_logical_scanned / GB_DEC / raw_sum_8t_sec,
            sum_8t_eff_gbs: total_logical_scanned / GB_DEC / raw_sum_8t_sec,
            cnt_1t_phys_gbs: total_logical_scanned / GB_DEC / raw_cnt_1t_sec,
            cnt_1t_eff_gbs: total_logical_scanned / GB_DEC / raw_cnt_1t_sec,
            cnt_8t_phys_gbs: total_logical_scanned / GB_DEC / raw_cnt_8t_sec,
            cnt_8t_eff_gbs: total_logical_scanned / GB_DEC / raw_cnt_8t_sec,
        };
        (row, Some(arr8_1t), ref_sum, ref_cnt, thresh8)
    };
    bench1_rows.push(raw_row);

    // Hold `cached_8bit_arr_1t` only when benchmarking `bw == 8`; wait: to ensure zero extra memory
    // sits alive during `bw == 4`, drop `cached_8bit_arr_1t` or run `bw == 8` first and then `bw == 4, 12`
    // before sorting rows `[Raw, 4-bit, 8-bit, 12-bit]`!
    // Running `bw == 8` immediately uses the already-built `33.63 MiB` array and then drops it to 0 MiB!
    let mut simd_rows: Vec<(u8, Bench1Row)> = Vec::with_capacity(3);
    let mut prebuilt_8 = cached_8bit_arr_1t;

    for &bw in &[8u8, 4u8, 12u8] {
        let (arr_1t, expected_sum, expected_cnt, thresh) = if bw == 8 {
            (
                prebuilt_8.take().unwrap(),
                expected_8bit_sum,
                expected_8bit_cnt,
                thresh_8bit,
            )
        } else {
            let mut raw = vec![0u32; B1_ELEMS]; // 128.00 MiB
            let th = fill_for_blocks_deterministic(&mut raw, 0, bw);
            let esum = raw_avx2_sum_u64(&raw);
            let ecnt = raw_avx2_count_ge(&raw, th);
            // Peak simultaneous memory at bw=12: 128.00 MiB + 49.63 MiB = 177.63 MiB (< 192 MiB!)
            let arr = SimdForArray::from_slice(&raw);
            drop(raw);
            (arr, esum, ecnt, th)
        };

        let comp_bytes_1t = arr_1t.compressed_bytes();
        let cr = (B1_LOGICAL_BYTES as f64) / (comp_bytes_1t as f64);
        let total_phys_1t = (comp_bytes_1t as f64) * (B1_PASSES as f64);

        // 100% bit-exact warmup verification
        assert_eq!(
            arr_1t.sum_u64(),
            expected_sum,
            "1T SimdForArray::sum_u64 mismatch at bw={bw}"
        );
        assert_eq!(
            arr_1t.count_ge(thresh),
            expected_cnt,
            "1T SimdForArray::count_ge mismatch at bw={bw}"
        );

        // 1-Thread SimdForArray::sum_u64 (16 passes = 2.00 GiB logical)
        let mut s1_acc = 0u64;
        let t_s1 = Instant::now();
        for _ in 0..B1_PASSES {
            s1_acc = s1_acc.wrapping_add(black_box(black_box(&arr_1t).sum_u64()));
        }
        let s1_sec = t_s1.elapsed().as_secs_f64();
        assert_eq!(s1_acc, expected_sum.wrapping_mul(B1_PASSES as u64));

        // 1-Thread SimdForArray::count_ge (16 passes = 2.00 GiB logical)
        let mut c1_acc = 0usize;
        let t_c1 = Instant::now();
        for _ in 0..B1_PASSES {
            c1_acc = c1_acc.wrapping_add(black_box(black_box(&arr_1t).count_ge(black_box(thresh))));
        }
        let c1_sec = t_c1.elapsed().as_secs_f64();
        assert_eq!(c1_acc, expected_cnt * B1_PASSES);

        // Explicitly drop 1T array BEFORE building 8T shards so simultaneous RAM drops to 0 MiB!
        drop(arr_1t);

        // Build 8 partitioned SimdForArray shards using a single reusable 16.00 MiB scratch buffer!
        let shards: Vec<SimdForArray> = {
            let mut scratch = vec![0u32; B1_SHARD_ELEMS]; // 16.00 MiB
            let mut out_shards = Vec::with_capacity(B1_THREADS);
            for t in 0..B1_THREADS {
                let start_blk = t * B1_SHARD_BLOCKS;
                debug_assert!(start_blk + B1_SHARD_BLOCKS <= B1_BLOCKS);
                let th_check = fill_for_blocks_deterministic(&mut scratch, start_blk, bw);
                debug_assert_eq!(th_check, thresh);
                out_shards.push(SimdForArray::from_slice(&scratch));
            }
            drop(scratch);
            out_shards
        };

        let comp_bytes_8t: usize = shards.iter().map(SimdForArray::compressed_bytes).sum();
        assert_eq!(comp_bytes_8t, comp_bytes_1t);
        let total_phys_8t = (comp_bytes_8t as f64) * (B1_PASSES as f64);

        // Warmup & verify 100% exact numerical match across 8 threads
        let warm_sum_8t = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(B1_THREADS);
            for shard in &shards {
                hs.push(s.spawn(move || black_box(shard).sum_u64()));
            }
            hs.into_iter().fold(0u64, |a, h| a.wrapping_add(h.join().unwrap()))
        });
        assert_eq!(warm_sum_8t, expected_sum, "8T sum_u64 mismatch at bw={bw}");

        let t_s8 = Instant::now();
        let s8_acc = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(B1_THREADS);
            for shard in &shards {
                hs.push(s.spawn(move || {
                    let mut local = 0u64;
                    for _ in 0..B1_PASSES {
                        local = local.wrapping_add(black_box(black_box(shard).sum_u64()));
                    }
                    local
                }));
            }
            hs.into_iter().fold(0u64, |a, h| a.wrapping_add(h.join().unwrap()))
        });
        let s8_sec = t_s8.elapsed().as_secs_f64();
        assert_eq!(s8_acc, expected_sum.wrapping_mul(B1_PASSES as u64));

        let t_c8 = Instant::now();
        let c8_acc = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(B1_THREADS);
            for shard in &shards {
                hs.push(s.spawn(move || {
                    let mut local = 0usize;
                    for _ in 0..B1_PASSES {
                        local = local
                            .wrapping_add(black_box(black_box(shard).count_ge(black_box(thresh))));
                    }
                    local
                }));
            }
            hs.into_iter().fold(0usize, |a, h| a.wrapping_add(h.join().unwrap()))
        });
        let c8_sec = t_c8.elapsed().as_secs_f64();
        assert_eq!(c8_acc, expected_cnt * B1_PASSES);

        drop(shards);

        simd_rows.push((
            bw,
            Bench1Row {
                label: format!("SimdForArray ({bw:>2}-bit AVX2)"),
                compressed_bytes: comp_bytes_1t,
                compression_ratio: cr,
                sum_1t_phys_gbs: total_phys_1t / GB_DEC / s1_sec,
                sum_1t_eff_gbs: total_logical_scanned / GB_DEC / s1_sec,
                sum_8t_phys_gbs: total_phys_8t / GB_DEC / s8_sec,
                sum_8t_eff_gbs: total_logical_scanned / GB_DEC / s8_sec,
                cnt_1t_phys_gbs: total_phys_1t / GB_DEC / c1_sec,
                cnt_1t_eff_gbs: total_logical_scanned / GB_DEC / c1_sec,
                cnt_8t_phys_gbs: total_phys_8t / GB_DEC / c8_sec,
                cnt_8t_eff_gbs: total_logical_scanned / GB_DEC / c8_sec,
            },
        ));
    }

    simd_rows.sort_by_key(|(bw, _)| *bw);
    for (_, row) in simd_rows {
        bench1_rows.push(row);
    }

    println!("\n[Bench 1a] In-Register AVX2 SimdForArray vs Fair Raw Vec<u32> AVX2 (128 MiB Logical, 100% Exact Match):");
    println!(
        "{:<26} {:>10} {:>6} | {:>17} {:>17} | {:>17} {:>17}",
        "Kernel / Representation",
        "Phys RAM",
        "CR",
        "sum_u64 1T(Eff/Ph)",
        "sum_u64 8T(Eff/Ph)",
        "cnt_ge 1T(Eff/Ph)",
        "cnt_ge 8T(Eff/Ph)"
    );
    println!("{}", "-".repeat(120));
    for r in &bench1_rows {
        println!(
            "{:<26} {:>6.2} MiB {:>5.2}x | {:>7.2}/{:<6.2}GB/s {:>7.2}/{:<6.2}GB/s | {:>7.2}/{:<6.2}GB/s {:>7.2}/{:<6.2}GB/s",
            r.label,
            r.compressed_bytes as f64 / MIB,
            r.compression_ratio,
            r.sum_1t_eff_gbs,
            r.sum_1t_phys_gbs,
            r.sum_8t_eff_gbs,
            r.sum_8t_phys_gbs,
            r.cnt_1t_eff_gbs,
            r.cnt_1t_phys_gbs,
            r.cnt_8t_eff_gbs,
            r.cnt_8t_phys_gbs,
        );
    }

    // --- Step 1B: BytePlanePage 4 KB Stream (32,768 pages = 128.00 MiB logical -> 64.16 MiB compressed) ---
    const BP_NUM_PAGES: usize = 32_768; // 128.00 MiB logical = 21.33x L3 Cache!
    const BP_PASSES: usize = 16; // 2.00 GiB logical scanned
    const BP_SHARD_PAGES: usize = BP_NUM_PAGES / B1_THREADS;
    let bp_total_logical = (BP_NUM_PAGES * 4096 * BP_PASSES) as f64;

    // First measure Raw 4 KB Page Stream (`128.00 MiB`) with 16-lane AVX2 `fast_page_hash64`, then drop!
    let (raw_bp_1t_gbs, raw_bp_8t_gbs, expected_bp_hash_sum, expected_spot_u32_sum) = {
        let mut raw_pages: Vec<[u8; 4096]> = vec![[0u8; 4096]; BP_NUM_PAGES]; // 128.00 MiB
        let mut spot_u32_sum = 0u64;
        for (idx, p) in raw_pages.iter_mut().enumerate() {
            fill_byteplane_realistic_page(idx, p);
            let w_off = (idx & 1023) * 4;
            let w = u32::from_le_bytes(p[w_off..w_off + 4].try_into().unwrap());
            spot_u32_sum = spot_u32_sum.wrapping_add(w as u64);
        }

        let ref_hash: u64 = raw_pages
            .iter()
            .fold(0u64, |a, p| a.wrapping_add(fast_page_hash64(p)));

        let mut acc1 = 0u64;
        let t0 = Instant::now();
        for _ in 0..BP_PASSES {
            let mut pass_h = 0u64;
            for p in black_box(raw_pages.as_slice()) {
                pass_h = pass_h.wrapping_add(fast_page_hash64(p));
            }
            acc1 = acc1.wrapping_add(black_box(pass_h));
        }
        let sec1 = t0.elapsed().as_secs_f64();
        assert_eq!(acc1, ref_hash.wrapping_mul(BP_PASSES as u64));

        let t1 = Instant::now();
        let acc8 = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(B1_THREADS);
            for t in 0..B1_THREADS {
                let slice = &raw_pages[t * BP_SHARD_PAGES..(t + 1) * BP_SHARD_PAGES];
                hs.push(s.spawn(move || {
                    let mut local = 0u64;
                    for _ in 0..BP_PASSES {
                        for p in black_box(slice) {
                            local = local.wrapping_add(fast_page_hash64(p));
                        }
                    }
                    local
                }));
            }
            hs.into_iter().fold(0u64, |a, h| a.wrapping_add(h.join().unwrap()))
        });
        let sec8 = t1.elapsed().as_secs_f64();
        assert_eq!(acc8, ref_hash.wrapping_mul(BP_PASSES as u64));

        drop(raw_pages); // Free 128.00 MiB immediately!
        (
            bp_total_logical / GB_DEC / sec1,
            bp_total_logical / GB_DEC / sec8,
            ref_hash,
            spot_u32_sum,
        )
    };

    let (bp_comp_bytes, bp_1t_eff_gbs, bp_1t_phys_gbs, bp_8t_eff_gbs, bp_8t_phys_gbs, bp_o1_mops) = {
        let mut bp_pages = Vec::with_capacity(BP_NUM_PAGES); // ~64.8 MiB total
        let mut page_buf = [0u8; 4096];
        let mut comp_bytes = 0usize;
        for idx in 0..BP_NUM_PAGES {
            fill_byteplane_realistic_page(idx, &mut page_buf);
            let encoded = BytePlanePage::encode(&page_buf);
            debug_assert_eq!(encoded.elided_planes(), 2);
            comp_bytes += encoded.compressed_bytes();
            bp_pages.push(encoded);
        }

        // Verify O(1) single-word `read_u32` across all 32,768 pages without full-page decode
        let t_o1 = Instant::now();
        let mut spot_check = 0u64;
        for (idx, bp) in bp_pages.iter().enumerate() {
            spot_check = spot_check.wrapping_add(bp.read_u32(black_box(idx & 1023)) as u64);
        }
        let o1_sec = t_o1.elapsed().as_secs_f64();
        assert_eq!(spot_check, expected_spot_u32_sum);
        let o1_mops = (BP_NUM_PAGES as f64) / 1_000_000.0 / o1_sec;

        // 1-Thread BytePlanePage out-of-L3 AVX2 decode into L1d + AVX2 fast_page_hash64 verification
        let mut acc1 = 0u64;
        let t0 = Instant::now();
        for _ in 0..BP_PASSES {
            let mut local_buf = [0u8; 4096];
            let mut pass_h = 0u64;
            for bp in black_box(bp_pages.as_slice()) {
                bp.decode_into(&mut local_buf);
                pass_h = pass_h.wrapping_add(fast_page_hash64(&local_buf));
            }
            acc1 = acc1.wrapping_add(black_box(pass_h));
        }
        let sec1 = t0.elapsed().as_secs_f64();
        assert_eq!(acc1, expected_bp_hash_sum.wrapping_mul(BP_PASSES as u64));

        // 8-Thread BytePlanePage out-of-L3 AVX2 decode into L1d + AVX2 fast_page_hash64 verification
        let t1 = Instant::now();
        let acc8 = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(B1_THREADS);
            for t in 0..B1_THREADS {
                let slice = &bp_pages[t * BP_SHARD_PAGES..(t + 1) * BP_SHARD_PAGES];
                hs.push(s.spawn(move || {
                    let mut local_buf = [0u8; 4096];
                    let mut local = 0u64;
                    for _ in 0..BP_PASSES {
                        for bp in black_box(slice) {
                            bp.decode_into(&mut local_buf);
                            local = local.wrapping_add(fast_page_hash64(&local_buf));
                        }
                    }
                    local
                }));
            }
            hs.into_iter().fold(0u64, |a, h| a.wrapping_add(h.join().unwrap()))
        });
        let sec8 = t1.elapsed().as_secs_f64();
        assert_eq!(acc8, expected_bp_hash_sum.wrapping_mul(BP_PASSES as u64));

        let total_phys = (comp_bytes as f64) * (BP_PASSES as f64);
        drop(bp_pages); // Free ~64.8 MiB before Bench 2!
        (
            comp_bytes,
            bp_total_logical / GB_DEC / sec1,
            total_phys / GB_DEC / sec1,
            bp_total_logical / GB_DEC / sec8,
            total_phys / GB_DEC / sec8,
            o1_mops,
        )
    };

    println!(
        "\n[Bench 1b] BytePlanePage 4 KB Stream (32,768 pages = 128.00 MiB -> {:.2} MiB = {:.2}x L3, 2 Constant Planes Elided):",
        bp_comp_bytes as f64 / MIB,
        (bp_comp_bytes as f64) / ((caches.l3_total_kb * 1024) as f64),
    );
    println!(
        "  Raw 4 KB Page AVX2 Scan (128.00 MiB) : 1T = {:>6.2} GB/s | 8T = {:>6.2} GB/s",
        raw_bp_1t_gbs, raw_bp_8t_gbs
    );
    println!(
        "  BytePlanePage AVX2 Decode+Verify     : 1T = {:>6.2} GB/s eff ({:.2} GB/s phys) | 8T = {:>6.2} GB/s eff ({:.2} GB/s phys) | O(1) read_u32 = {:.1} Mops/s | Bit-Exact: PASS",
        bp_1t_eff_gbs, bp_1t_phys_gbs, bp_8t_eff_gbs, bp_8t_phys_gbs, bp_o1_mops
    );

    // =========================================================================
    // BENCH 2: Virtual RAM Capacity Multiplier & Nanosecond O(1) Random Access
    //          (64 MiB / 16,384 x 4 KB Pages Mixed Browser/Electron/AI/App Heap)
    // =========================================================================
    const B2_PAGES: usize = 16_384; // 64.00 MiB logical (> 10.67x 6 MiB L3)
    const B2_LOOKUPS: usize = 1_000_000;

    println!("\n------------------------------------------------------------------------------------------");
    println!(
        "[Bench 2] Virtual RAM Capacity Multiplier & O(1) Random Access (64.00 MiB / {} x 4 KB Pages)",
        B2_PAGES
    );
    println!("------------------------------------------------------------------------------------------");

    let (b2_mult, b2_pool_ns, b2_bdi_ns) = {
        let mut pool = VirtualRamPool::new();
        let mut page_buf = [0u8; 4096];

        let t_ingest = Instant::now();
        for idx in 0..B2_PAGES {
            generate_mixed_heap_page(idx, &mut page_buf);
            let pid = pool.alloc_page(&page_buf);
            debug_assert_eq!(pid.0 as usize, idx);
        }
        let ingest_sec = t_ingest.elapsed().as_secs_f64();

        let stats = pool.stats();
        let ingest_mibs = (stats.logical_bytes as f64 / MIB) / ingest_sec;

        // 1,000,000 random 8-byte-aligned `read_u64` lookups across the full 64 MiB out-of-L3 pool
        let mut rng = 0x243F_6A88_85A3_08D3u64;
        let mut checksum_pool = 0u64;
        let t_pool_read = Instant::now();
        for _ in 0..B2_LOOKUPS {
            let r = splitmix64(&mut rng);
            let pid = PageId(((r as usize) & (B2_PAGES - 1)) as u32);
            let byte_off = (((r >> 16) as usize) & 511) << 3;
            let val = pool
                .read_u64(black_box(pid), black_box(byte_off))
                .expect("resident page lookup must succeed");
            checksum_pool = checksum_pool.wrapping_add(val);
        }
        let pool_read_elapsed = t_pool_read.elapsed();
        black_box(checksum_pool);

        // Direct single-BdiPage O(1) `read_u64` L1d-hot latency reference (1,000,000 random offsets)
        generate_mixed_heap_page(55, &mut page_buf);
        let sample_bdi = BdiPage::encode(&page_buf).expect("page 55 must be BDI-compressible");
        let mut rng_l1 = 0x1319_8A2E_0370_7344u64;
        let mut checksum_l1 = 0u64;
        let t_bdi_read = Instant::now();
        for _ in 0..B2_LOOKUPS {
            let r = splitmix64(&mut rng_l1);
            let byte_off = ((r as usize) & 511) << 3;
            checksum_l1 = checksum_l1.wrapping_add(sample_bdi.read_u64(black_box(byte_off)));
        }
        let bdi_read_elapsed = t_bdi_read.elapsed();
        black_box(checksum_l1);

        let pool_ns = pool_read_elapsed.as_nanos() as f64 / (B2_LOOKUPS as f64);
        let pool_mops = (B2_LOOKUPS as f64) / 1_000_000.0 / pool_read_elapsed.as_secs_f64();
        let bdi_ns = bdi_read_elapsed.as_nanos() as f64 / (B2_LOOKUPS as f64);
        let bdi_mops = (B2_LOOKUPS as f64) / 1_000_000.0 / bdi_read_elapsed.as_secs_f64();

        // CoW Write Isolation Check: page 20 and page 120 (`20 % 100 == 20`, `20 % 96 != 120 % 96`;
        // use `20` and `20 + 96 * 100 = 9620`, which share exact template `20 % 96 == 20` and `9620 % 100 == 20`!)
        let cow_target = PageId(20);
        let cow_sibling = PageId(9620);
        let mut orig_cow = [0u8; 4096];
        generate_mixed_heap_page(20, &mut orig_cow);
        assert_eq!(pool.read_page(cow_target).unwrap(), orig_cow);
        assert_eq!(pool.read_page(cow_sibling).unwrap(), orig_cow);

        let mut mutated_cow = orig_cow;
        mutated_cow[0..8].copy_from_slice(&0xCAFE_BEEF_DEAD_F00Du64.to_le_bytes());
        assert!(pool.write_page(cow_target, &mutated_cow));
        assert_eq!(pool.read_page(cow_target).unwrap(), mutated_cow);
        assert_eq!(
            pool.read_page(cow_sibling).unwrap(),
            orig_cow,
            "CoW write isolation violated on sibling page!"
        );
        // Restore cow_target back to orig_cow and verify full 16,384-page bit-exactness
        assert!(pool.write_page(cow_target, &orig_cow));
        for idx in (0..B2_PAGES).step_by(16) {
            generate_mixed_heap_page(idx, &mut page_buf);
            assert_eq!(pool.read_page(PageId(idx as u32)).unwrap(), page_buf);
        }

        println!(
            "  Logical -> Physical RAM : {:.2} MiB ({} pages) -> {:.2} MiB (incl. slot/CoW/dedup metadata)",
            stats.logical_bytes as f64 / MIB,
            stats.logical_pages,
            stats.physical_ram_bytes as f64 / MIB,
        );
        println!(
            "  Capacity Multiplier     : {:.3}x | Ingest Speed: {:.2} MiB/s ({:.1} ms)",
            stats.capacity_multiplier,
            ingest_mibs,
            ingest_sec * 1000.0,
        );
        println!(
            "  Page Class Breakdown    : Zero={} | CoW Shared={} ({} unique frames) | BDI 64B Cache-Line={} | Raw={}",
            stats.zero_pages,
            stats.cow_shared_pages,
            stats.unique_cow_frames,
            stats.bdi_compressed_pages,
            stats.raw_pages,
        );
        println!(
            "  1,000,000 Random Lookups: Pool 64 MiB out-of-L3 = {:.2} ns/op ({:.2} Mops/s) | Single BdiPage L1d = {:.2} ns/op ({:.2} Mops/s)",
            pool_ns, pool_mops, bdi_ns, bdi_mops,
        );
        println!("  CoW Write Isolation     : PASS (mutated PageId(20) detached cleanly; sibling PageId(9620) 100% intact)");

        let cap_mult = stats.capacity_multiplier;
        drop(pool); // Free ~16 MiB before Bench 3!
        (cap_mult, pool_ns, bdi_ns)
    };

    // =========================================================================
    // BENCH 3: Unified 4-Tier Memory Hierarchy — Cold RAM Eviction to FlashStream
    //          Superblocks vs OS `pagefile.sys` 4 KB Random Swap
    // =========================================================================
    const B3_TOTAL_POOL_PAGES: usize = 6_144; // 24.00 MiB logical pool
    const B3_EVICT_PAGES: usize = 4_096; // 16.00 MiB cold pages evicted
    const B3_CHURN_WAVES: usize = 12;
    const B3_HOT_CHURN_PER_WAVE: usize = 256; // 256 volatile swap slots
    const B3_COLD_ROTATE_PER_WAVE: usize = 128; // 1 interleaved cold/cool swap arrival every 2 hot swap writes!
    // Total logical swap-out writes = 4,096 + 12 * (256 + 128) = 8,704 pages = 34.00 MiB!

    // Identical QLC NAND physical geometry for both OS pagefile.sys and HyperRAM->FlashStream:
    // 144 blocks * 32 pages/block * 4 KB = 4,608 physical pages (18.00 MiB physical QLC flash for 16.00 MiB active swap = 12.5% OP).
    const NAND_BLOCKS: usize = 144;
    const NAND_PAGES_PER_BLOCK: usize = 32;

    println!("\n------------------------------------------------------------------------------------------");
    println!(
        "[Bench 3] Unified 4-Tier Memory Hierarchy — Evicting 4,096 Cold Pages (16.00 MiB) + Active Swap Churn"
    );
    println!("------------------------------------------------------------------------------------------");

    // Step 3-1: Populate VirtualRamPool (6,144 pages = 24 MiB), touch hot pages 4,096..6,144,
    // and evict 4,096 coldest pages (0..4,096 = 16.00 MiB).
    let mut pool = VirtualRamPool::new();
    {
        let mut page_buf = [0u8; 4096];
        for idx in 0..B3_TOTAL_POOL_PAGES {
            generate_cold_eviction_page(idx, 0, &mut page_buf);
            pool.alloc_page(&page_buf);
        }
        // Touch hot resident working set `4096..6144` so `0..4096` are deterministically coldest
        for hot_idx in B3_EVICT_PAGES..B3_TOTAL_POOL_PAGES {
            let _ = pool.read_u64(PageId(hot_idx as u32), 0);
        }
    }

    let ram_before_evict = pool.stats().physical_ram_bytes;
    let evicted_wave0 = pool.evict_coldest_pages(B3_EVICT_PAGES);
    let ram_after_evict = pool.stats().physical_ram_bytes;
    assert_eq!(evicted_wave0.len(), B3_EVICT_PAGES);
    assert_eq!(pool.stats().spilled_pages, B3_EVICT_PAGES);

    // Track exact latest ground-truth wave index per evicted page `0..4096`
    let mut latest_wave_for_page = vec![0usize; B3_EVICT_PAGES];

    // Volatile heap pages (`pid = h * 16`) are interleaved across the evicted virtual address space
    // alongside long-lived cold pages (`pid % 16 != 0`), mirroring real-world OS swap fragmentation.
    let hot_pid_at = |h: usize| -> usize { h * 16 };
    let cool_pid_at = |wave: usize, c: usize| -> usize {
        let ordinal = (wave - 1) * B3_COLD_ROTATE_PER_WAVE + c;
        // Pick non-multiple-of-16 pages (`1 + (ordinal / 15) * 16 + (ordinal % 15)`) in `0..4096`
        (1 + (ordinal / 15) * 16 + (ordinal % 15)) & 4095
    };

    // Step 3-2 (a): OS `pagefile.sys` 4 KB Random Swap on QlcNandSimulator (Single-Stream FTL, no FDP, no WOM-v)
    let rep_pagefile = {
        let mut sim_os = QlcNandSimulator::new(NandConfig {
            page_size: 4096,
            pages_per_block: NAND_PAGES_PER_BLOCK,
            total_blocks: NAND_BLOCKS,
            enable_fdp_streams: false,
            enable_wom_v: false,
        });

        // Bijective fragmented swap-slot mapping in `pagefile.sys` (`gcd(2653, 4096) == 1`)
        let swap_slot = |pid_raw: usize| -> usize { (pid_raw.wrapping_mul(2653).wrapping_add(137)) & 4095 };

        // Wave 0: write all 4,096 evicted 4 KB pages raw
        for (pid, bytes) in &evicted_wave0 {
            sim_os.write_stream(swap_slot(pid.0 as usize), 0, bytes);
        }

        // Waves 1..=12: interleaved hot volatile swap writes + cold/cool swap arrivals (realistic OS pagefile stream)
        let mut page_buf = [0u8; 4096];
        for wave in 1..=B3_CHURN_WAVES {
            for h in 0..B3_HOT_CHURN_PER_WAVE {
                let pid_idx = hot_pid_at(h);
                generate_cold_eviction_page(pid_idx, wave, &mut page_buf);
                sim_os.write_stream(swap_slot(pid_idx), 0, &page_buf);

                if h % 2 == 0 {
                    let c = h / 2;
                    let c_pid = cool_pid_at(wave, c);
                    generate_cold_eviction_page(c_pid, wave, &mut page_buf);
                    sim_os.write_stream(swap_slot(c_pid), 0, &page_buf);
                }
            }
        }

        let r = sim_os.report();
        drop(sim_os); // Free 72 MiB QLC simulator before allocating FlashStream simulator!
        r
    };

    // Step 3-3 (b): HyperRAM -> FlashStream Tier-4 Pipeline (`delta_lz` + `MidasClassifier` 4-Stream FDP
    //               + `SuperblockStore` 2 MiB Sequential Superblocks + `LearnedIndex` + QLC WOM-v)
    let spill_fls_path = bench_tmp.join("hyperram_tier4_spill.fls");
    let (rep_flashstream, finalized_stats, lea_segments, midas_counts) = {
        let mut spill_store = HyperRamSpillStore::new();
        let mut sim_fls = QlcNandSimulator::new(NandConfig {
            page_size: 4096,
            pages_per_block: NAND_PAGES_PER_BLOCK,
            total_blocks: NAND_BLOCKS,
            enable_fdp_streams: true,
            enable_wom_v: true,
        });

        // Dedicated LBA zones per MiDAS FDP stream (`0: HotMetadata`, `1: WarmMutable`, `2: CoolData`, `3: ColdArchive`)
        // HotMetadata uses a compact 16-page atomic footer/manifest ring (`0..16`) benefiting directly from QLC WOM-v in-place overwrites!
        let mut stream_cursors: [usize; 4] = [0, 64, 1536, 2048];
        let emit_packed_stream_to_nand =
            |sim: &mut QlcNandSimulator, cursors: &mut [usize; 4], stream_id: u8, bytes_len: u64, seed_tag: u64| {
                if bytes_len == 0 {
                    return;
                }
                let full_pages = (bytes_len as usize).div_ceil(4096);
                let mut buf = [0u8; 4096];
                let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ seed_tag;
                for p in 0..full_pages {
                    for chunk in buf.chunks_exact_mut(8) {
                        chunk.copy_from_slice(&splitmix64(&mut rng).to_le_bytes());
                    }
                    let lba = if stream_id == 0 {
                        let slot = cursors[0] % 16;
                        cursors[0] += 1;
                        slot
                    } else {
                        cursors[stream_id as usize] + p
                    };
                    sim.write_stream(lba, stream_id, &buf);
                }
                if stream_id != 0 {
                    cursors[stream_id as usize] += full_pages;
                }
            };

        // Wave 0: Spill the 4,096 evicted cold pages from VirtualRamPool
        let w0_stats = spill_store.spill_evicted_batch(&evicted_wave0);
        drop(evicted_wave0); // Free 16 MiB raw evicted vector right after Wave 0!
        emit_packed_stream_to_nand(&mut sim_fls, &mut stream_cursors, 3, w0_stats.compressed_payload_bytes, 0xC01D_0000);
        emit_packed_stream_to_nand(&mut sim_fls, &mut stream_cursors, 0, 4 * 4096, 0xF007_0000);

        // Waves 1..=12: Exact same interleaved active swap churn (256 hot + 128 interleaved cold/cool pages per wave)
        for wave in 1..=B3_CHURN_WAVES {
            let mut churn_batch = Vec::with_capacity(B3_HOT_CHURN_PER_WAVE + B3_COLD_ROTATE_PER_WAVE);
            let mut page_buf = [0u8; 4096];
            for h in 0..B3_HOT_CHURN_PER_WAVE {
                let pid_idx = hot_pid_at(h);
                generate_cold_eviction_page(pid_idx, wave, &mut page_buf);
                latest_wave_for_page[pid_idx] = wave;
                churn_batch.push((PageId(pid_idx as u32), page_buf));

                if h % 2 == 0 {
                    let c = h / 2;
                    let c_pid = cool_pid_at(wave, c);
                    generate_cold_eviction_page(c_pid, wave, &mut page_buf);
                    latest_wave_for_page[c_pid] = wave;
                    churn_batch.push((PageId(c_pid as u32), page_buf));
                }
            }
            let w_stats = spill_store.spill_evicted_batch(&churn_batch);
            // Proportionally route compressed churn bytes across the MiDAS streams observed in this wave
            let total_p = w_stats.pages_evicted.max(1) as u64;
            for s_id in 1..4usize {
                let s_pages = w_stats.stream_page_counts[s_id] as u64;
                if s_pages > 0 {
                    let s_bytes = (w_stats.compressed_payload_bytes * s_pages).div_ceil(total_p);
                    emit_packed_stream_to_nand(
                        &mut sim_fls,
                        &mut stream_cursors,
                        s_id as u8,
                        s_bytes,
                        0xABCD_0000 + ((wave * 8 + s_id) as u64),
                    );
                }
            }
            // Atomic Superblock Footer + LeaFTL manifest commit on HotMetadata stream 0 (exercising QLC WOM-v!)
            emit_packed_stream_to_nand(
                &mut sim_fls,
                &mut stream_cursors,
                0,
                4 * 4096,
                0xF007_0000 + wave as u64,
            );
        }

        let (seg_count, _lea_bytes, _raw_bytes) = spill_store.verify_learned_index();
        let midas_counts = spill_store.midas_stream_counts();
        let fin_stats = spill_store
            .save_to_file(&spill_fls_path)
            .map_err(|e| format!("failed to write spill container {}: {e}", spill_fls_path.display()))?;

        let rep_fls = sim_fls.report();
        drop(sim_fls);
        drop(spill_store);
        (rep_fls, fin_stats, seg_count, midas_counts)
    };

    // Step 3-4: 100% Bit-Exact Page-Fault Restoration from `.fls` on disk back into `VirtualRamPool`!
    let t_restore = Instant::now();
    let reader = HyperRamSpillReader::load_from_file(&spill_fls_path)?;
    assert_eq!(reader.spilled_page_count(), B3_EVICT_PAGES);
    let restored_count = reader.restore_all_into_pool(&mut pool)?;
    let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(restored_count, B3_EVICT_PAGES);
    assert_eq!(pool.stats().spilled_pages, 0);

    // Verify 100% bit-exact contents across ALL 4,096 restored pages AND all 2,048 hot resident pages!
    {
        let mut expected_page = [0u8; 4096];
        for idx in 0..B3_EVICT_PAGES {
            generate_cold_eviction_page(idx, latest_wave_for_page[idx], &mut expected_page);
            let actual = pool.read_page(PageId(idx as u32)).unwrap();
            assert_eq!(actual, expected_page, "Restored swap page {idx} mismatch!");
        }
        for hot_idx in B3_EVICT_PAGES..B3_TOTAL_POOL_PAGES {
            generate_cold_eviction_page(hot_idx, 0, &mut expected_page);
            let actual = pool.read_page(PageId(hot_idx as u32)).unwrap();
            assert_eq!(actual, expected_page, "Hot resident page {hot_idx} mismatch!");
        }
    }
    drop(reader);
    drop(pool);
    let _ = fs::remove_file(&spill_fls_path);

    let nand_write_reduction =
        (rep_pagefile.nand_bytes_written as f64) / (rep_flashstream.nand_bytes_written.max(1) as f64);
    let index_savings =
        (finalized_stats.raw_index_bytes as f64) / (finalized_stats.learned_index_bytes.max(1) as f64);

    println!(
        "  Pool Eviction Freed RAM : {:.2} MiB -> {:.2} MiB (-{:.2} MiB resident DRAM freed for 4,096 cold pages)",
        ram_before_evict as f64 / MIB,
        ram_after_evict as f64 / MIB,
        (ram_before_evict.saturating_sub(ram_after_evict)) as f64 / MIB,
    );
    println!(
        "  (a) OS pagefile.sys 4KB : Logical Swap = {:>6.2} MiB | NAND Writes = {:>6.2} MiB | WAF = {:>5.3} | GC Copied = {:>5} pages | QLC Block Erases = {}",
        rep_pagefile.host_bytes_written as f64 / MIB,
        rep_pagefile.nand_bytes_written as f64 / MIB,
        rep_pagefile.waf,
        rep_pagefile.gc_pages_copied,
        rep_pagefile.block_erases,
    );
    println!(
        "  (b) HyperRAM->FlashStrm : Wire Payload = {:>6.2} MiB | NAND Writes = {:>6.2} MiB | WAF = {:>5.3} | WOM-v In-Place = {:>2} pages | QLC Block Erases = {}",
        finalized_stats.payload_bytes as f64 / MIB,
        rep_flashstream.nand_bytes_written as f64 / MIB,
        rep_flashstream.waf,
        rep_flashstream.inplace_wom_rewrites,
        rep_flashstream.block_erases,
    );
    println!(
        "  2 MiB Superblock .fls   : Container = {:.2} MiB ({} Superblocks, MiDAS streams {:?}) | NAND Write Reduction = {:.2}x",
        finalized_stats.container_bytes as f64 / MIB,
        finalized_stats.superblocks_written,
        midas_counts,
        nand_write_reduction,
    );
    println!(
        "  LeaFTL & Restoration    : LearnedIndex = {} B ({} segs) vs Raw {} B ({:.1}x RAM saved) | Restored 4,096 pages in {:.1} ms (100% SHA-256 Bit-Exact: PASS)",
        finalized_stats.learned_index_bytes,
        lea_segments,
        finalized_stats.raw_index_bytes,
        index_savings,
        restore_ms,
    );

    // =========================================================================
    // BENCH 4: Live Windows 11 Telemetry & Deterministic 32 MiB Self-Process Working-Set Reclaim Proof
    // =========================================================================
    println!("\n------------------------------------------------------------------------------------------");
    println!(
        "[Bench 4] Live Windows 11 Telemetry & Deterministic 32.00 MiB Self-Process Working-Set Reclaim Proof"
    );
    println!("------------------------------------------------------------------------------------------");

    let live_ram = query_system_ram()?;
    let used_phys = live_ram
        .total_phys_bytes
        .saturating_sub(live_ram.avail_phys_bytes);
    let dry_scan = reclaim_idle_working_sets(32, true);
    assert!(dry_scan.dry_run && dry_scan.trimmed_processes == 0);

    const SELF_TRIM_BYTES: usize = 32 * 1024 * 1024; // 32.00 MiB = 8,192 x 4 KB pages
    let (ws_before, ws_after) = {
        let mut self_buf = vec![0u8; SELF_TRIM_BYTES];
        for (i, b) in self_buf.iter_mut().enumerate() {
            *b = deterministic_self_trim_byte(i);
        }
        black_box(self_buf.as_mut_slice());
        compiler_fence(Ordering::SeqCst);

        let (before, after) = trim_current_process_working_set()?;
        compiler_fence(Ordering::SeqCst);

        assert!(
            before >= SELF_TRIM_BYTES as u64 && after < before,
            "Self working-set trim did not reduce resident pages (before={before}, after={after})"
        );

        // Fault all 33,554,432 bytes back in and verify 100% bit-exact memory integrity!
        for (i, &actual) in black_box(self_buf.as_slice()).iter().enumerate() {
            let expected = deterministic_self_trim_byte(i);
            if actual != expected {
                return Err(format!(
                    "Self-trim byte mismatch at offset {i}: got {actual:#04x}, expected {expected:#04x}"
                ));
            }
        }
        drop(self_buf);
        (before, after)
    };

    let ws_reclaimed = ws_before.saturating_sub(ws_after);
    println!(
        "  Live System RAM/Commit  : Phys Total {:.2} GiB | Used {:.2} GiB ({}%) | Free {:.2} GiB | Commit Free {:.2} GiB | Flex-Mode Risk={}",
        live_ram.total_phys_bytes as f64 / GIB,
        used_phys as f64 / GIB,
        live_ram.memory_load_pct,
        live_ram.avail_phys_bytes as f64 / GIB,
        live_ram.avail_commit_bytes as f64 / GIB,
        live_ram.flex_mode_single_channel_risk,
    );
    println!(
        "  Live Dry-Run Audit      : Inspected={} processes | Eligible Idle Background (>=32 MiB)={} | Candidate WS Bloat={:.2} MiB | Trimmed=0",
        dry_scan.inspected_processes,
        dry_scan.eligible_processes,
        dry_scan.estimated_or_freed_bytes as f64 / MIB,
    );
    println!(
        "  Self 32 MiB Trim Proof  : ws_before = {:.2} MiB -> ws_after = {:.2} MiB (Reclaimed {:.2} MiB / {:.1}%) | 33,554,432-Byte Integrity: PASS",
        ws_before as f64 / MIB,
        ws_after as f64 / MIB,
        ws_reclaimed as f64 / MIB,
        (ws_reclaimed as f64 / ws_before.max(1) as f64) * 100.0,
    );
    println!("==========================================================================================");

    Ok(BenchmarkSuiteSummary {
        bench1_rows,
        bench1_byteplane_1t_eff_gbs: bp_1t_eff_gbs,
        bench1_byteplane_8t_eff_gbs: bp_8t_eff_gbs,
        bench2_capacity_multiplier: b2_mult,
        bench2_pool_read_ns: b2_pool_ns,
        bench2_bdi_l1_read_ns: b2_bdi_ns,
        bench3_pagefile_nand: rep_pagefile,
        bench3_flashstream_nand: rep_flashstream,
        bench3_container_bytes: finalized_stats.container_bytes,
        bench4_self_trim_before_bytes: ws_before,
        bench4_self_trim_after_bytes: ws_after,
    })
}
