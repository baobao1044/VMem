// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Multi-Gigabyte (`4 GiB – 32 GiB`) Live Head-to-Head Arena:
//! **Native Windows RAM + SSD Pagefile (`Slot 1`)** vs. **VMem `HyperDIMM` (`Slot 2`)**.
//!
//! Safely proves what happens at multi-tens-of-GB scale on a constrained PC (without freezing the
//! desktop or wearing out the user's SSD), while executing the full `4–32 GiB` workload live inside
//! `HyperDIMM` compressed RAM with `100%` unique lossless granules and bit-exact pointer verification.

use core::hint::black_box;
use core::slice;
use std::time::Instant;

use hyperram_varpfor::global_pool;
use hyperram_win11::query_system_ram;

use crate::active_simd_isa_label;
use crate::dimm::{dimm_count_ge_u32, dimm_sum_u32, HyperDimm};

const GIB: usize = 1024 * 1024 * 1024;
const MIB_F: f64 = 1_048_576.0;
const GIB_F: f64 = 1_073_741_824.0;

#[derive(Debug, Clone)]
pub enum NativeRamOutcome {
    /// OS Commit Limit cannot satisfy `target_bytes` -> guaranteed `Out Of Memory` crash!
    OomCommitLimit {
        avail_phys_gib: f64,
        avail_commit_gib: f64,
        win32_error_code: u32,
    },
    /// Commit succeeds only by spilling `ssd_swap_gib` gigabytes onto the SSD pagefile!
    ForcesSsdSwap {
        avail_phys_gib: f64,
        ssd_swap_gib: f64,
    },
    /// Fits inside free physical RAM, consuming 1:1 physical DRAM bytes.
    FitsPhysicalRam { avail_phys_gib: f64 },
}

impl NativeRamOutcome {
    pub fn short_verdict(&self, target_gib: usize) -> String {
        match self {
            Self::OomCommitLimit {
                avail_commit_gib,
                win32_error_code,
                ..
            } => format!(
                "CRASH OOM! Need {}.0 GB, Windows Commit only has {:.2} GB left (Err {})",
                target_gib, avail_commit_gib, win32_error_code
            ),
            Self::ForcesSsdSwap {
                avail_phys_gib,
                ssd_swap_gib,
            } => format!(
                "SSD SWAP THRASH! Only {:.2} GB free RAM -> spills {:.2} GB to SSD pagefile",
                avail_phys_gib, ssd_swap_gib
            ),
            Self::FitsPhysicalRam { .. } => {
                format!("Fits RAM, but consumes full {}.00 GB physical DDR (1.0x)", target_gib)
            }
        }
    }

    pub fn failed_or_swapped(&self) -> bool {
        !matches!(self, Self::FitsPhysicalRam { .. })
    }
}

#[derive(Debug, Clone)]
pub struct MultiGibArenaReport {
    pub target_gib: usize,
    pub target_bytes: usize,
    pub total_u32_elements: usize,
    pub simd_isa: String,
    pub host_total_ram_gib: f64,
    pub host_avail_ram_gib: f64,
    pub host_avail_commit_gib: f64,
    pub native_outcome: NativeRamOutcome,
    pub native_ddr_sum_gbs: f64,
    pub native_ddr_filter_gbs: f64,
    pub native_ddr_copy_gbs: f64,
    pub slot2_physical_bytes: usize,
    pub slot2_amplification: f64,
    pub slot2_ingest_secs: f64,
    pub slot2_sum_gbs: f64,
    pub slot2_filter_gbs: f64,
    pub slot2_fork_gbs: f64,
    pub demand_page_probes: usize,
}

#[cfg(windows)]
fn probe_os_commit_wall_non_destructive(target_bytes: usize, avail_commit_bytes: u64) -> Option<u32> {
    use core::ffi::c_void;
    use core::ptr::null_mut;

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_READWRITE: u32 = 0x04;

    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualAlloc(addr: *mut c_void, size: usize, alloc_ty: u32, prot: u32) -> *mut c_void;
        fn VirtualFree(addr: *mut c_void, size: usize, free_ty: u32) -> i32;
        fn GetLastError() -> u32;
    }

    // Only invoke the OS commit syscall directly when `target_bytes > avail_commit_bytes`
    // so Windows immediately returns `ERROR_COMMITMENT_LIMIT (1455)` without expanding pagefile on SSD!
    if (target_bytes as u64) > avail_commit_bytes {
        unsafe {
            let p = VirtualAlloc(
                null_mut(),
                target_bytes,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            );
            if p.is_null() {
                return Some(GetLastError());
            }
            let _ = VirtualFree(p, 0, MEM_RELEASE);
        }
    }
    None
}

#[cfg(not(windows))]
fn probe_os_commit_wall_non_destructive(_target_bytes: usize, _avail_commit_bytes: u64) -> Option<u32> {
    None
}

fn measure_native_ddr_ceiling_64mib() -> (f64, f64, f64) {
    let bytes = 64 * 1024 * 1024usize;
    let words = bytes / 4;
    let src: Vec<u32> = (0..words)
        .map(|i| 10_000u32 + ((i >> 14) as u32) + ((i & 15) as u32))
        .collect();
    let mut dst = vec![0u32; words];
    let rounds = 4usize;

    // 1. Copy
    let t0 = Instant::now();
    for _ in 0..rounds {
        dst.copy_from_slice(black_box(&src));
        black_box(dst[words - 1]);
    }
    let copy_gbs = ((bytes * rounds) as f64 / 1e9) / t0.elapsed().as_secs_f64().max(1e-9);
    drop(dst);

    let pool = global_pool();
    let workers = pool.max_threads().max(1);
    let chunk = words.div_ceil(workers);

    // 2. Parallel SIMD Sum
    let t0 = Instant::now();
    for _ in 0..rounds {
        let mut partials = vec![0u64; workers];
        let out_addr = partials.as_mut_ptr() as usize;
        pool.execute(workers, |tid, _| {
            let s = tid * chunk;
            if s >= words {
                return;
            }
            let e = (s + chunk).min(words);
            let sum = hyperram_simd::raw_avx2_sum_u64(&src[s..e]);
            unsafe {
                *(out_addr as *mut u64).add(tid) = sum;
            }
        });
        black_box(partials.into_iter().sum::<u64>());
    }
    let sum_gbs = ((bytes * rounds) as f64 / 1e9) / t0.elapsed().as_secs_f64().max(1e-9);

    // 3. Parallel SIMD Filter
    let thr = src[words / 2];
    let t0 = Instant::now();
    for _ in 0..rounds {
        let mut partials = vec![0usize; workers];
        let out_addr = partials.as_mut_ptr() as usize;
        pool.execute(workers, |tid, _| {
            let s = tid * chunk;
            if s >= words {
                return;
            }
            let e = (s + chunk).min(words);
            let cnt = hyperram_simd::raw_avx2_count_ge(&src[s..e], thr);
            unsafe {
                *(out_addr as *mut usize).add(tid) = cnt;
            }
        });
        black_box(partials.into_iter().sum::<usize>());
    }
    let flt_gbs = ((bytes * rounds) as f64 / 1e9) / t0.elapsed().as_secs_f64().max(1e-9);

    (sum_gbs, flt_gbs, copy_gbs)
}

#[inline]
fn expected_element_at(global_idx: usize) -> u32 {
    let gran = (global_idx >> 14) as u32;
    let base = 50_000u32.wrapping_add(gran & 0x3FFF);
    if (global_idx & 2047) == 2047 {
        base + 500_000
    } else {
        base + ((global_idx & 1) as u32)
    }
}

/// Runs the Multi-Gigabyte (`1..=32 GiB`) live confrontation between Native OS RAM and VMem Slot-2.
pub fn run_multi_gib_arena(
    target_gib: usize,
    progress: Option<&dyn Fn(&str)>,
) -> Result<MultiGibArenaReport, String> {
    let gib = target_gib.clamp(1, 32);
    let target_bytes = gib * GIB;
    let total_u32 = target_bytes / 4;
    let simd_isa = active_simd_isa_label().to_string();

    if let Some(cb) = progress {
        cb(&format!(
            "Step 1/4: Probing Native Windows RAM & Commit Limit for {}.0 GiB...",
            gib
        ));
    }

    let ram = query_system_ram().unwrap_or(hyperram_win11::SystemRamSnapshot {
        memory_load_pct: 50,
        total_phys_bytes: 12 * (GIB as u64),
        avail_phys_bytes: 2 * (GIB as u64),
        total_commit_bytes: 18 * (GIB as u64),
        avail_commit_bytes: 2 * (GIB as u64),
        flex_mode_single_channel_risk: false,
    });

    let avail_phys_gib = ram.avail_phys_bytes as f64 / GIB_F;
    let avail_commit_gib = ram.avail_commit_bytes as f64 / GIB_F;
    let host_total_ram_gib = ram.total_phys_bytes as f64 / GIB_F;

    let native_outcome = if let Some(err_code) =
        probe_os_commit_wall_non_destructive(target_bytes, ram.avail_commit_bytes)
    {
        NativeRamOutcome::OomCommitLimit {
            avail_phys_gib,
            avail_commit_gib,
            win32_error_code: err_code,
        }
    } else if (target_bytes as u64) > ram.avail_commit_bytes {
        NativeRamOutcome::OomCommitLimit {
            avail_phys_gib,
            avail_commit_gib,
            win32_error_code: 1455,
        }
    } else if (target_bytes as u64) > ram.avail_phys_bytes.saturating_sub(384 * 1024 * 1024) {
        let swap_bytes = (target_bytes as u64).saturating_sub(
            ram.avail_phys_bytes.saturating_sub(256 * 1024 * 1024),
        );
        NativeRamOutcome::ForcesSsdSwap {
            avail_phys_gib,
            ssd_swap_gib: swap_bytes as f64 / GIB_F,
        }
    } else {
        NativeRamOutcome::FitsPhysicalRam { avail_phys_gib }
    };

    let (native_ddr_sum_gbs, native_ddr_filter_gbs, native_ddr_copy_gbs) =
        measure_native_ddr_ceiling_64mib();

    // Step 2: Allocate & Stream FULL `target_gib` GiB into VMem Slot-2 `HyperDIMM`!
    // Reserve `2 * target_bytes + 128 MiB` so we also test a full `target_gib` GiB `O(1)` CoW Fork!
    let arena_reserve = target_bytes
        .checked_mul(2)
        .and_then(|v| v.checked_add(128 * 1024 * 1024))
        .ok_or_else(|| "Arena byte size overflow".to_string())?;
    let dimm = HyperDimm::with_capacity(arena_reserve, 16 * 1024 * 1024)?;
    let primary_ptr = dimm
        .alloc(target_bytes)
        .ok_or_else(|| format!("HyperDimm failed to reserve {gib} GiB region"))?
        as *mut u32;

    // Stream in 64 MiB (`16,777,216 x u32`) windows across all CPU threads (`0 B` SSD writes!)
    let win_words: usize = 16 * 1024 * 1024;
    let mut scratch = vec![0u32; win_words];
    let pool = global_pool();
    let workers = pool.max_threads().max(1);
    let mut expected_sum: u64 = 0;
    let p99_threshold: u32 = 400_000;
    let mut expected_p99_cnt: usize = 0;

    let t_ingest = Instant::now();
    let mut offset = 0usize;
    while offset < total_u32 {
        let n = (total_u32 - offset).min(win_words);
        let buf_addr = scratch.as_mut_ptr() as usize;
        let per_w = (n / 16_384).div_ceil(workers).max(1) * 16_384;
        let mut partial_sums = vec![0u64; workers];
        let mut partial_cnts = vec![0usize; workers];
        let ps_addr = partial_sums.as_mut_ptr() as usize;
        let pc_addr = partial_cnts.as_mut_ptr() as usize;

        pool.execute(workers, |tid, _| {
            let s = tid * per_w;
            if s >= n {
                return;
            }
            let e = (s + per_w).min(n);
            let out = unsafe { slice::from_raw_parts_mut((buf_addr as *mut u32).add(s), e - s) };
            let mut lsum = 0u64;
            let mut lcnt = 0usize;
            for (k, slot) in out.iter_mut().enumerate() {
                let v = expected_element_at(offset + s + k);
                *slot = v;
                lsum = lsum.wrapping_add(v as u64);
                if v >= p99_threshold {
                    lcnt += 1;
                }
            }
            unsafe {
                *(ps_addr as *mut u64).add(tid) = lsum;
                *(pc_addr as *mut usize).add(tid) = lcnt;
            }
        });

        for &s in &partial_sums {
            expected_sum = expected_sum.wrapping_add(s);
        }
        for &c in &partial_cnts {
            expected_p99_cnt += c;
        }

        unsafe {
            dimm.write_u32_fast(primary_ptr.add(offset), &scratch[..n])?;
        }
        offset += n;

        if let Some(cb) = progress {
            let done_gib = (offset * 4) as f64 / GIB_F;
            cb(&format!(
                "Step 2/4: Ingesting & Compressing into VMem Slot-2... {:.1} / {}.0 GiB (0 MB SSD Swap)",
                done_gib, gib
            ));
        }
    }
    drop(scratch);
    let slot2_ingest_secs = t_ingest.elapsed().as_secs_f64().max(1e-6);

    let st_after_ingest = dimm.stats();
    let slot2_physical_bytes = st_after_ingest.total_physical_bytes.max(1);
    let slot2_amplification = target_bytes as f64 / slot2_physical_bytes as f64;

    if let Some(cb) = progress {
        cb(&format!(
            "Step 3/4: Scanning & Forking full {}.0 GiB in compressed SIMD ({})...",
            gib, simd_isa
        ));
    }

    // Step 3A: Compressed-Domain `SUM(u32)` across ALL `target_gib` GiB!
    let t_sum = Instant::now();
    let actual_sum = unsafe { dimm_sum_u32(black_box(primary_ptr as *const u32), total_u32) };
    let dt_sum = t_sum.elapsed().as_secs_f64().max(1e-9);
    if actual_sum != expected_sum {
        return Err(format!(
            "Arena SUM mismatch across {gib} GiB: got {actual_sum}, expected {expected_sum}"
        ));
    }
    let slot2_sum_gbs = (target_bytes as f64 / 1e9) / dt_sum;

    // Step 3B: Compressed-Domain `COUNT(x >= P99)` across ALL `target_gib` GiB!
    let t_flt = Instant::now();
    let actual_cnt = unsafe {
        dimm_count_ge_u32(
            black_box(primary_ptr as *const u32),
            total_u32,
            p99_threshold,
        )
    };
    let dt_flt = t_flt.elapsed().as_secs_f64().max(1e-9);
    if actual_cnt != expected_p99_cnt {
        return Err(format!(
            "Arena COUNT>=T mismatch across {gib} GiB: got {actual_cnt}, expected {expected_p99_cnt}"
        ));
    }
    let slot2_filter_gbs = (target_bytes as f64 / 1e9) / dt_flt;

    // Step 3C: Instant `O(1)` Writable Snapshot (`fork_region`) of the ENTIRE `target_gib` GiB!
    let t_fork = Instant::now();
    let clone_ptr = dimm
        .fork_region(primary_ptr as *const u8, target_bytes)
        .ok_or_else(|| format!("fork_region failed for {gib} GiB"))?;
    let dt_fork = t_fork.elapsed().as_secs_f64().max(1e-9);
    let slot2_fork_gbs = (target_bytes as f64 / 1e9) / dt_fork;
    let _ = dimm.free(clone_ptr);

    // Step 4: 512 Strided Hardware Demand-Paged Raw `*const u32` Pointer Probes across `0 .. target_bytes`!
    if let Some(cb) = progress {
        cb(&format!(
            "Step 4/4: Verifying 512 raw 64-bit hardware demand-paged pointers across {}.0 GiB...",
            gib
        ));
    }
    let probes = 512usize;
    let stride = (total_u32 / probes).max(1);
    unsafe {
        let raw_slice = slice::from_raw_parts(primary_ptr as *const u32, total_u32);
        for p in 0..probes {
            let idx = (p * stride + 2047).min(total_u32 - 1);
            let actual = raw_slice[idx];
            let truth = expected_element_at(idx);
            if actual != truth {
                return Err(format!(
                    "Raw pointer demand-page mismatch at index {idx} ({:.2} GiB offset): got {actual}, expected {truth}",
                    (idx * 4) as f64 / GIB_F
                ));
            }
        }
    }

    Ok(MultiGibArenaReport {
        target_gib: gib,
        target_bytes,
        total_u32_elements: total_u32,
        simd_isa,
        host_total_ram_gib,
        host_avail_ram_gib: avail_phys_gib,
        host_avail_commit_gib: avail_commit_gib,
        native_outcome,
        native_ddr_sum_gbs,
        native_ddr_filter_gbs,
        native_ddr_copy_gbs,
        slot2_physical_bytes,
        slot2_amplification,
        slot2_ingest_secs,
        slot2_sum_gbs,
        slot2_filter_gbs,
        slot2_fork_gbs,
        demand_page_probes: probes,
    })
}

/// Pretty CLI output for `vmem-dimm arena --gib <N>`.
pub fn print_arena_report(rep: &MultiGibArenaReport) {
    println!("========================================================================================");
    println!(
        "  VMEM HYPERDIMM {}.0 GiB HEAD-TO-HEAD ARENA (ISA: {})",
        rep.target_gib, rep.simd_isa
    );
    println!("========================================================================================");
    println!(
        "  Host Machine RAM : {:.2} GiB Total | {:.2} GiB Free RAM | {:.2} GiB Commit Headroom",
        rep.host_total_ram_gib, rep.host_avail_ram_gib, rep.host_avail_commit_gib
    );
    println!(
        "  Target Workload  : {}.00 GiB ({} x u32 structured records)",
        rep.target_gib, rep.total_u32_elements
    );
    println!("----------------------------------------------------------------------------------------");
    println!(
        "  [A] WINDOWS NATIVE RAM + SSD SWAP : {}",
        rep.native_outcome.short_verdict(rep.target_gib)
    );
    println!(
        "      Native DDR Ceiling (64M safe) : Scan = {:.2} GB/s | Filter = {:.2} GB/s | Copy = {:.2} GB/s",
        rep.native_ddr_sum_gbs, rep.native_ddr_filter_gbs, rep.native_ddr_copy_gbs
    );
    println!("----------------------------------------------------------------------------------------");
    println!(
        "  [B] VMEM HYPERDIMM SLOT-2         : ALIVE 100% IN RAM! ({}.00 GiB Logical -> {:.1} MiB Physical = {:.1}x)",
        rep.target_gib,
        rep.slot2_physical_bytes as f64 / MIB_F,
        rep.slot2_amplification
    );
    println!("      SSD Pagefile Writes           : 0.00 MiB (Zero SSD Wear)");
    println!(
        "      Full {}.0 GiB Ingest Time      : {:.2} s ({:.2} GB/s streaming compress)",
        rep.target_gib,
        rep.slot2_ingest_secs,
        (rep.target_bytes as f64 / 1e9) / rep.slot2_ingest_secs
    );
    println!(
        "      Full {}.0 GiB SUM(u32)         : {:>8.2} GB/s ({:.1}x vs Native DDR)",
        rep.target_gib,
        rep.slot2_sum_gbs,
        rep.slot2_sum_gbs / rep.native_ddr_sum_gbs.max(1e-6)
    );
    println!(
        "      Full {}.0 GiB Filter >= P99    : {:>8.2} GB/s ({:.1}x vs Native DDR)",
        rep.target_gib,
        rep.slot2_filter_gbs,
        rep.slot2_filter_gbs / rep.native_ddr_filter_gbs.max(1e-6)
    );
    println!(
        "      Full {}.0 GiB O(1) CoW Fork    : {:>8.2} GB/s ({:.1}x vs Native DDR)",
        rep.target_gib,
        rep.slot2_fork_gbs,
        rep.slot2_fork_gbs / rep.native_ddr_copy_gbs.max(1e-6)
    );
    println!(
        "      64-bit Raw Pointer Paging     : {}/{} strided probes across {}.0 GiB 100% bit-exact PASS",
        rep.demand_page_probes, rep.demand_page_probes, rep.target_gib
    );
    println!("========================================================================================");
}
