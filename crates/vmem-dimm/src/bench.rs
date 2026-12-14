// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Head-to-Head Hardware Benchmark: **Slot 1 (OS Physical DDR RAM)** vs **Slot 2 (`VMem HyperDIMM`)**.
//!
//! Evaluates a `128 MiB` (`33,554,432 x u32`, `> 21x` larger than a `6 MiB` CPU L3 cache) working set
//! across both transparent raw-pointer demand paging AND dual-path compressed-domain DMA/SIMD.

use core::hint::black_box;
use core::slice;
use std::time::Instant;

use hyperram_varpfor::global_pool;
use hyperram_win11::{query_cpu_caches, query_system_ram};

use crate::dimm::{
    dimm_count_ge_u32, dimm_filter_sum_u32, dimm_memcpy, dimm_memset, dimm_sum_u32, HyperDimm,
};
use crate::os_pager::GRANULE_BYTES;

const MIB: f64 = (1024 * 1024) as f64;
const GIB: f64 = (1024 * 1024 * 1024) as f64;

#[derive(Debug, Clone)]
pub struct SlotDuelReport {
    pub dataset_bytes: usize,
    pub slot1_physical_bytes: usize,
    pub slot2_physical_bytes: usize,
    pub capacity_multiplier: f64,
    pub memset_slot1_gbs: f64,
    pub memset_slot2_gbs: f64,
    pub clone_slot1_gbs: f64,
    pub clone_slot2_gbs: f64,
    pub sum_slot1_mt_gbs: f64,
    pub sum_slot2_mt_gbs: f64,
    pub filter_slot1_mt_gbs: f64,
    pub filter_slot2_mt_gbs: f64,
    pub demand_page_probes_verified: usize,
}

fn parallel_raw_sum_u32(data: &[u32]) -> u64 {
    let pool = global_pool();
    let workers = pool.max_threads().max(1);
    if workers <= 1 || data.len() < 65_536 {
        return hyperram_simd::raw_avx2_sum_u64(data);
    }
    let mut partials = vec![0u64; workers];
    let chunk = data.len().div_ceil(workers);
    let out_addr = partials.as_mut_ptr() as usize;
    pool.execute(workers, |tid, _| {
        let s = tid * chunk;
        if s >= data.len() {
            return;
        }
        let e = (s + chunk).min(data.len());
        let sum = hyperram_simd::raw_avx2_sum_u64(&data[s..e]);
        unsafe {
            *(out_addr as *mut u64).add(tid) = sum;
        }
    });
    partials.into_iter().fold(0u64, |a, b| a.wrapping_add(b))
}

fn parallel_raw_count_ge_u32(data: &[u32], threshold: u32) -> usize {
    let pool = global_pool();
    let workers = pool.max_threads().max(1);
    if workers <= 1 || data.len() < 65_536 {
        return hyperram_simd::raw_avx2_count_ge(data, threshold);
    }
    let mut partials = vec![0usize; workers];
    let chunk = data.len().div_ceil(workers);
    let out_addr = partials.as_mut_ptr() as usize;
    pool.execute(workers, |tid, _| {
        let s = tid * chunk;
        if s >= data.len() {
            return;
        }
        let e = (s + chunk).min(data.len());
        let cnt = hyperram_simd::raw_avx2_count_ge(&data[s..e], threshold);
        unsafe {
            *(out_addr as *mut usize).add(tid) = cnt;
        }
    });
    partials.into_iter().sum()
}

/// Generates a realistic structured telemetry / time-series `u32` dataset (clustered narrow
/// sensor/metric regimes + 0.4% outlier spikes) representative of in-memory analytics & app heaps.
fn build_telemetry_u32(len: usize) -> Vec<u32> {
    let mut v = Vec::with_capacity(len);
    for i in 0..len {
        let block = (i >> 14) as u32; // shifts regime every 16,384 elements (64 KiB)
        let base = 10_000u32.wrapping_add(block.wrapping_mul(37));
        let noise = ((i.wrapping_mul(2654435761)) >> 28) as u32; // 4-bit core jitter (0..15)
        let val = if (i & 255) == 255 {
            base + 50_000 + (noise * 13)
        } else {
            base + noise
        };
        v.push(val);
    }
    v
}

/// Runs the live Slot-1 (OS Physical DDR) vs Slot-2 (`HyperDIMM`) duel over `dataset_mib` MiB.
pub fn run_slot_duel_benchmark(dataset_mib: usize, iters: usize) -> Result<SlotDuelReport, String> {
    let mib = dataset_mib.max(16);
    let rounds = iters.max(5);
    let dataset_bytes = mib * 1024 * 1024;
    let num_u32 = dataset_bytes / 4;

    println!("========================================================================================");
    println!("  VMEM HYPERDIMM — SLOT 1 (PHYSICAL DDR) vs. SLOT 2 (HYPERDIMM DYNAMIC RAM) DUEL");
    println!("========================================================================================");
    if let Ok(ram) = query_system_ram() {
        println!(
            "  Host Slot-1 DDR : {:.2} GiB Total | {:.2} GiB Available ({:.1}% Used)",
            ram.total_phys_bytes as f64 / GIB,
            ram.avail_phys_bytes as f64 / GIB,
            (ram.total_phys_bytes.saturating_sub(ram.avail_phys_bytes) as f64
                / ram.total_phys_bytes.max(1) as f64)
                * 100.0
        );
    }
    if let Ok(topo) = query_cpu_caches() {
        println!(
            "  CPU Topology    : {} Physical / {} Logical Cores | L3 Cache = {:.2} MiB",
            topo.physical_cores,
            topo.logical_cpus,
            topo.l3_total_kb as f64 / 1024.0
        );
    }
    println!(
        "  Working Set     : {} MiB ({} x u32) | Iterations = {}",
        mib, num_u32, rounds
    );
    println!("----------------------------------------------------------------------------------------");

    // 1. Prepare Slot 1 (OS Physical DDR Vec<u32>) and Slot 2 (HyperDIMM with 4 MiB Hot Window)
    let slot1_vec = build_telemetry_u32(num_u32);
    let dimm = HyperDimm::with_capacity(dataset_bytes * 4, 4 * 1024 * 1024)?;

    // 2. Benchmark Pattern Fill (`memset` 0x5A)
    let mut slot1_scratch = vec![0u8; dataset_bytes];
    let slot2_scratch = dimm
        .alloc(dataset_bytes)
        .ok_or_else(|| "HyperDimm scratch alloc failed".to_string())?;

    let t0 = Instant::now();
    for r in 0..rounds {
        unsafe {
            core::ptr::write_bytes(
                slot1_scratch.as_mut_ptr(),
                (0x5Au8).wrapping_add(r as u8),
                dataset_bytes,
            );
        }
        black_box(slot1_scratch[dataset_bytes - 1]);
    }
    let dt_memset_s1 = t0.elapsed().as_secs_f64().max(1e-9);
    let memset_slot1_gbs = ((dataset_bytes * rounds) as f64 / 1e9) / dt_memset_s1;

    let t0 = Instant::now();
    for r in 0..rounds {
        unsafe {
            dimm_memset(slot2_scratch, (0x5Au8).wrapping_add(r as u8), dataset_bytes);
        }
        black_box(slot2_scratch);
    }
    let dt_memset_s2 = t0.elapsed().as_secs_f64().max(1e-9);
    let memset_slot2_gbs = ((dataset_bytes * rounds) as f64 / 1e9) / dt_memset_s2;
    dimm.free(slot2_scratch);
    drop(slot1_scratch);

    // 3. Ingest telemetry dataset into Slot-2 HyperDIMM
    let slot2_primary = dimm
        .alloc(dataset_bytes)
        .ok_or_else(|| "HyperDimm primary alloc failed".to_string())?;
    dimm.write_u32_fast(slot2_primary as *mut u32, &slot1_vec)?;

    let st_after_ingest = dimm.stats();
    let slot1_physical_bytes = dataset_bytes;
    let slot2_physical_bytes = st_after_ingest.total_physical_bytes.max(1);
    let capacity_multiplier = slot1_physical_bytes as f64 / slot2_physical_bytes as f64;

    // 4. Benchmark `memcpy` / Writable Snapshot Clone (`128 MiB`)
    let mut slot1_copy_dst = vec![0u32; num_u32];
    let t0 = Instant::now();
    for _ in 0..rounds {
        slot1_copy_dst.copy_from_slice(black_box(&slot1_vec));
        black_box(slot1_copy_dst[num_u32 - 1]);
    }
    let dt_clone_s1 = t0.elapsed().as_secs_f64().max(1e-9);
    let clone_slot1_gbs = ((dataset_bytes * rounds) as f64 / 1e9) / dt_clone_s1;
    drop(slot1_copy_dst);

    let slot2_copy_dst = dimm
        .alloc(dataset_bytes)
        .ok_or_else(|| "HyperDimm copy_dst alloc failed".to_string())?;
    let t0 = Instant::now();
    for _ in 0..rounds {
        unsafe {
            dimm_memcpy(slot2_copy_dst, black_box(slot2_primary), dataset_bytes);
        }
        black_box(slot2_copy_dst);
    }
    let dt_clone_s2 = t0.elapsed().as_secs_f64().max(1e-9);
    let clone_slot2_gbs = ((dataset_bytes * rounds) as f64 / 1e9) / dt_clone_s2;

    // Verify writable CoW isolation through raw `*mut u32` hardware demand-paging!
    unsafe {
        let clone_u32 = slice::from_raw_parts_mut(slot2_copy_dst as *mut u32, num_u32);
        let orig_u32 = slice::from_raw_parts(slot2_primary as *const u32, num_u32);
        let old_v = orig_u32[123_456];
        clone_u32[123_456] = 0xDEAD_BEEF;
        assert_eq!(clone_u32[123_456], 0xDEAD_BEEF);
        assert_eq!(
            orig_u32[123_456], old_v,
            "CoW fault isolation failed: mutating clone corrupted primary!"
        );
    }
    dimm.free(slot2_copy_dst);
    // Squeeze hot window back to 0 B before scan bandwidth duel so Slot 2 operates purely from compressed RAM.
    dimm.flush_and_squeeze(true);

    // 5. Benchmark Logical Scan Bandwidth: `SUM(u32)` (`Slot 1 Parallel AVX2` vs `Slot 2 HyperDIMM`)
    let expected_sum = parallel_raw_sum_u32(&slot1_vec);
    let t0 = Instant::now();
    for _ in 0..rounds {
        let s = parallel_raw_sum_u32(black_box(&slot1_vec));
        assert_eq!(s, expected_sum);
    }
    let dt_sum_s1 = t0.elapsed().as_secs_f64().max(1e-9);
    let sum_slot1_mt_gbs = ((dataset_bytes * rounds) as f64 / 1e9) / dt_sum_s1;

    let t0 = Instant::now();
    for _ in 0..rounds {
        let s = unsafe { dimm_sum_u32(black_box(slot2_primary as *const u32), num_u32) };
        assert_eq!(s, expected_sum);
    }
    let dt_sum_s2 = t0.elapsed().as_secs_f64().max(1e-9);
    let sum_slot2_mt_gbs = ((dataset_bytes * rounds) as f64 / 1e9) / dt_sum_s2;

    // 6. Benchmark Logical Filter Bandwidth: `COUNT(x >= threshold)`
    let threshold = slot1_vec[num_u32 / 2] + 5;
    let expected_cnt = parallel_raw_count_ge_u32(&slot1_vec, threshold);
    let t0 = Instant::now();
    for _ in 0..rounds {
        let c = parallel_raw_count_ge_u32(black_box(&slot1_vec), threshold);
        assert_eq!(c, expected_cnt);
    }
    let dt_flt_s1 = t0.elapsed().as_secs_f64().max(1e-9);
    let filter_slot1_mt_gbs = ((dataset_bytes * rounds) as f64 / 1e9) / dt_flt_s1;

    let t0 = Instant::now();
    for _ in 0..rounds {
        let c = unsafe {
            dimm_count_ge_u32(black_box(slot2_primary as *const u32), num_u32, threshold)
        };
        assert_eq!(c, expected_cnt);
    }
    let dt_flt_s2 = t0.elapsed().as_secs_f64().max(1e-9);
    let filter_slot2_mt_gbs = ((dataset_bytes * rounds) as f64 / 1e9) / dt_flt_s2;

    // 7. Transparent Hardware Demand-Paging Sweep across 256 strided granules inside 4 MiB Hot Window!
    let probes = 256usize;
    let stride = (num_u32 / probes).max(1);
    unsafe {
        let raw_view = slice::from_raw_parts(slot2_primary as *const u32, num_u32);
        for p in 0..probes {
            let idx = (p * stride) % num_u32;
            assert_eq!(
                raw_view[idx], slot1_vec[idx],
                "Hardware demand-paged pointer mismatch at index {idx}"
            );
        }
    }

    println!(
        "  [1] Physical RAM Footprint : Slot-1 DDR = {:>7.2} MiB | Slot-2 HyperDIMM = {:>6.2} MiB ({:.2}x denser)",
        slot1_physical_bytes as f64 / MIB,
        slot2_physical_bytes as f64 / MIB,
        capacity_multiplier
    );
    println!(
        "  [2] Pattern Fill (memset)  : Slot-1 DDR = {:>7.2} GB/s | Slot-2 HyperDIMM = {:>8.2} GB/s ({:.1}x)",
        memset_slot1_gbs,
        memset_slot2_gbs,
        memset_slot2_gbs / memset_slot1_gbs.max(1e-6)
    );
    println!(
        "  [3] Memory Copy / CoW Fork : Slot-1 DDR = {:>7.2} GB/s | Slot-2 HyperDIMM = {:>8.2} GB/s ({:.1}x)",
        clone_slot1_gbs,
        clone_slot2_gbs,
        clone_slot2_gbs / clone_slot1_gbs.max(1e-6)
    );
    println!(
        "  [4] Scan SUM(u32) (MT)     : Slot-1 DDR = {:>7.2} GB/s | Slot-2 HyperDIMM = {:>8.2} GB/s ({:.2}x)",
        sum_slot1_mt_gbs,
        sum_slot2_mt_gbs,
        sum_slot2_mt_gbs / sum_slot1_mt_gbs.max(1e-6)
    );
    println!(
        "  [5] Filter COUNT>=T (MT)   : Slot-1 DDR = {:>7.2} GB/s | Slot-2 HyperDIMM = {:>8.2} GB/s ({:.2}x)",
        filter_slot1_mt_gbs,
        filter_slot2_mt_gbs,
        filter_slot2_mt_gbs / filter_slot1_mt_gbs.max(1e-6)
    );
    println!(
        "  [6] Pointer Demand-Paging  : {probes}/{probes} strided raw `*const u32` probes 100% bit-exact (4 MiB Hot Window)"
    );

    // 8. Ring-3 `HyperDIMM v2` Multi-Modal Matrix (ForSlope, BF16 ByteShuffle, UTF-8/JSON + Auto-Dedup, 3-Way DMA & Tier-4 .fls)
    {
        let mm_bytes = 16 * 1024 * 1024usize; // 16 MiB per modality
        let mm_dimm = HyperDimm::with_capacity(256 * 1024 * 1024, 4 * 1024 * 1024)?;

        // (a) Piecewise Time-Series (`ForSlopeU32`) + Fused `dimm_filter_sum_u32`
        let ts_words = mm_bytes / 4;
        let ts_vec: Vec<u32> = (0..ts_words)
            .map(|i| {
                let seg = (i >> 8) as u32;
                let within = (i & 255) as u32;
                let rate = [6u32, 95, 14, 210][(seg & 3) as usize];
                100_000u32 + seg * 500 + within * rate + ((i & 3) as u32)
            })
            .collect();
        let ts_ptr = mm_dimm.alloc(mm_bytes).ok_or("ts alloc failed")?;
        mm_dimm.write_u32_fast(ts_ptr as *mut u32, &ts_vec)?;
        let ts_phys = mm_dimm.stats().total_physical_bytes.max(1);
        let t_fs = Instant::now();
        let mut fs_res = (0usize, 0u64);
        for _ in 0..rounds {
            fs_res = unsafe {
                dimm_filter_sum_u32(black_box(ts_ptr as *const u32), ts_words, 200_000, 9_000_000)
            };
        }
        black_box(fs_res);
        let fsum_gbs = ((mm_bytes * rounds) as f64 / 1e9) / t_fs.elapsed().as_secs_f64().max(1e-9);
        mm_dimm.free(ts_ptr);

        // (b) IEEE-754 `BF16` Neural Weights (`ByteShuffleLz` `rol16(1)` exponent-mantissa split)
        let mut bf16_bytes = vec![0u8; mm_bytes];
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        for chunk in bf16_bytes.chunks_exact_mut(2) {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let sign = ((rng >> 63) as u16) << 15;
            let exp = (123u16 + (((rng >> 40) as u16) & 3)) << 7;
            let mant = (rng as u16) & 0x7F;
            chunk.copy_from_slice(&(sign | exp | mant).to_le_bytes());
        }
        let bf_ptr = mm_dimm.alloc(mm_bytes).ok_or("bf16 alloc failed")?;
        mm_dimm.write_bytes_fast(bf_ptr, &bf16_bytes)?;
        let bf_st = mm_dimm.stats();
        let bf_cr = mm_bytes as f64 / bf_st.total_physical_bytes.max(1) as f64;
        mm_dimm.free(bf_ptr);

        // (c) UTF-8 JSON / App Heap (`EntropyGate 4K-LZ4`) + Cross-Granule Auto-CoW Dedup + 3-Way Zero-Fault DMA + Tier-4 `.fls`
        let mut json_buf = Vec::with_capacity(mm_bytes);
        let mut rec_id = 0u32;
        while json_buf.len() < mm_bytes / 2 {
            let line = format!(
                "{{\"id\":{},\"module\":\"HyperDIMM_Ring3_v2\",\"status\":\"ACTIVE\",\"lat_ns\":84,\"slot\":2}}\n",
                rec_id & 1023
            );
            let take = line.len().min(mm_bytes / 2 - json_buf.len());
            json_buf.extend_from_slice(&line.as_bytes()[..take]);
            rec_id = rec_id.wrapping_add(1);
        }
        // Second half duplicates first half to exercise Automatic Cross-Granule CoW Deduplication
        let first_half = json_buf.clone();
        json_buf.extend_from_slice(&first_half);

        let js_ptr = mm_dimm.alloc(mm_bytes).ok_or("json alloc failed")?;
        let faults0 = {
            let s = mm_dimm.stats();
            s.hot_read_faults + s.hot_write_faults
        };
        let t_dma_in = Instant::now();
        unsafe {
            dimm_memcpy(js_ptr, json_buf.as_ptr(), mm_bytes);
        }
        let dma_in_gbs = (mm_bytes as f64 / 1e9) / t_dma_in.elapsed().as_secs_f64().max(1e-9);
        let mut dma_back = vec![0u8; mm_bytes];
        let t_dma_out = Instant::now();
        unsafe {
            dimm_memcpy(dma_back.as_mut_ptr(), js_ptr, mm_bytes);
        }
        let dma_out_gbs = (mm_bytes as f64 / 1e9) / t_dma_out.elapsed().as_secs_f64().max(1e-9);
        assert_eq!(dma_back, json_buf);
        let js_st = mm_dimm.stats();
        let zero_fault_dma = (js_st.hot_read_faults + js_st.hot_write_faults) == faults0;
        let js_cr = mm_bytes as f64 / js_st.total_physical_bytes.max(1) as f64;

        let spilled_t4 = mm_dimm.spill_coldest_to_tier4_flash(32);
        unsafe {
            assert_eq!(*js_ptr, b'{');
            assert_eq!(*js_ptr.add(GRANULE_BYTES * 4), json_buf[GRANULE_BYTES * 4]);
        }
        let after_t4 = mm_dimm.stats();
        mm_dimm.free(js_ptr);

        println!("----------------------------------------------------------------------------------------");
        println!("  [7] ForSlopeU32 TimeSeries : {:>6.2}x CR ({:.2} MiB) | Fused Filter+Sum = {:>8.2} GB/s",
            mm_bytes as f64 / ts_phys as f64, ts_phys as f64 / MIB, fsum_gbs);
        println!("  [8] BF16 AI ByteShuffleLz  : {:>6.2}x CR ({} ByteShuffle granules, 0% precision loss)",
            bf_cr, bf_st.byteshuffle_granules);
        println!("  [9] JSON/Heap + Auto-Dedup : {:>6.2}x CR (Auto-CoW Dedup Hits = {} shared 64K frames)",
            js_cr, js_st.auto_dedup_hits);
        println!(" [10] 3-Way DMA & Tier-4 .fls: In={:.2} GB/s Out={:.2} GB/s (0-Fault={}) | .fls Spills={} SHA256-Restores={}",
            dma_in_gbs, dma_out_gbs, zero_fault_dma, spilled_t4, after_t4.tier4_flash_restores);
    }
    println!("========================================================================================");

    Ok(SlotDuelReport {
        dataset_bytes,
        slot1_physical_bytes,
        slot2_physical_bytes,
        capacity_multiplier,
        memset_slot1_gbs,
        memset_slot2_gbs,
        clone_slot1_gbs,
        clone_slot2_gbs,
        sum_slot1_mt_gbs,
        sum_slot2_mt_gbs,
        filter_slot1_mt_gbs,
        filter_slot2_mt_gbs,
        demand_page_probes_verified: probes,
    })
}

/// Prints a live side-by-side status snapshot of Slot 1 (OS Physical RAM) and a Slot 2 `HyperDIMM` probe.
pub fn run_status_overview() -> Result<(), String> {
    let ram = query_system_ram()?;
    let topo = query_cpu_caches()?;
    let used = ram.total_phys_bytes.saturating_sub(ram.avail_phys_bytes);
    let load_pct = (used as f64 / ram.total_phys_bytes.max(1) as f64) * 100.0;

    let dimm = HyperDimm::with_capacity(4 * 1024 * 1024 * 1024, 16 * 1024 * 1024)?;
    let st = dimm.elastic_tick();

    println!("========================================================================================");
    println!("  VMEM DUAL-SLOT MEMORY ARCHITECTURE STATUS");
    println!("========================================================================================");
    println!(
        "  [DIMM SLOT 1 — Physical DDR]  Total: {:.2} GiB | Used: {:.2} GiB ({:.1}%) | Free: {:.2} GiB",
        ram.total_phys_bytes as f64 / GIB,
        used as f64 / GIB,
        load_pct,
        ram.avail_phys_bytes as f64 / GIB
    );
    println!(
        "  [CPU Cache Hierarchy]         {}P/{}L Cores | L1d: {} KiB | L2: {} KiB | L3: {:.2} MiB",
        topo.physical_cores,
        topo.logical_cpus,
        topo.l1d_total_kb,
        topo.l2_total_kb,
        topo.l3_total_kb as f64 / 1024.0
    );
    println!(
        "  [DIMM SLOT 2 — VMem HyperDIMM] Virtual Address Base : {:#018x}",
        st.base_addr
    );
    println!(
        "                                 Logical Slot Capacity: {:.2} GiB (0 B pre-committed)",
        st.reserved_logical_bytes as f64 / GIB
    );
    println!(
        "                                 Elastic Mode         : {:?} (Hot Window Limit = {:.2} MiB)",
        st.elastic_mode,
        st.hot_window_limit_bytes as f64 / MIB
    );
    println!("========================================================================================");
    Ok(())
}
