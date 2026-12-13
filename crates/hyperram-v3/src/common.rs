// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Shared deterministic PRNG, thread-scoped map helper, live RAPL window profiler,
//! and Win32 virtual-commit / working-set anti-paging guard (`<= 140 MiB` peak per suite).

#[cfg(windows)]
use core::mem::{size_of, zeroed};
use std::time::{Duration, Instant};

use hyperram_profiler::{query_process_os_snapshot, ProcessOsSnapshot, ProfilerSession};

pub const KIB: usize = 1024;
pub const MIB: usize = 1024 * 1024;
pub const MAX_SUITE_COMMIT_DELTA_BYTES: usize = 140 * MIB;

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
}

/// System-wide available physical RAM and virtual commit bytes (`GlobalMemoryStatusEx` / `/proc/meminfo`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HostMemSummary {
    pub avail_phys_bytes: u64,
    pub avail_commit_bytes: u64,
}

#[cfg(windows)]
pub fn query_host_mem_summary() -> Option<HostMemSummary> {
    // SAFETY: `MemoryStatusEx` is initialized with exact `dw_length` per Win32 ABI.
    unsafe {
        let mut st: MemoryStatusEx = zeroed();
        st.dw_length = size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut st) != 0 {
            Some(HostMemSummary {
                avail_phys_bytes: st.ull_avail_phys,
                avail_commit_bytes: st.ull_avail_page_file,
            })
        } else {
            None
        }
    }
}

#[cfg(unix)]
pub fn query_host_mem_summary() -> Option<HostMemSummary> {
    let content = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut mem_avail_kb: Option<u64> = None;
    let mut mem_free_kb: u64 = 0;
    let mut buffers_kb: u64 = 0;
    let mut cached_kb: u64 = 0;
    let mut swap_free_kb: u64 = 0;
    let mut commit_limit_kb: Option<u64> = None;
    let mut committed_as_kb: Option<u64> = None;

    for line in content.lines() {
        let Some((k, rest)) = line.split_once(':') else {
            continue;
        };
        let Some(v) = rest
            .split_whitespace()
            .next()
            .and_then(|t| t.parse::<u64>().ok())
        else {
            continue;
        };
        match k.trim() {
            "MemAvailable" => mem_avail_kb = Some(v),
            "MemFree" => mem_free_kb = v,
            "Buffers" => buffers_kb = v,
            "Cached" => cached_kb = v,
            "SwapFree" => swap_free_kb = v,
            "CommitLimit" => commit_limit_kb = Some(v),
            "Committed_AS" => committed_as_kb = Some(v),
            _ => {}
        }
    }

    let avail_kb = mem_avail_kb.unwrap_or_else(|| {
        mem_free_kb
            .saturating_add(buffers_kb)
            .saturating_add(cached_kb)
    });
    let avail_phys_bytes = avail_kb.saturating_mul(1024);
    let avail_phys_plus_swap = avail_phys_bytes.saturating_add(swap_free_kb.saturating_mul(1024));
    let avail_commit_bytes = match (commit_limit_kb, committed_as_kb) {
        (Some(cl), Some(cas)) => cl
            .saturating_sub(cas)
            .saturating_mul(1024)
            .max(avail_phys_plus_swap),
        _ => avail_phys_plus_swap,
    };

    Some(HostMemSummary {
        avail_phys_bytes,
        avail_commit_bytes,
    })
}

#[cfg(not(any(windows, unix)))]
pub fn query_host_mem_summary() -> Option<HostMemSummary> {
    None
}

/// Tracks a sub-suite's baseline and peak process private commit delta to enforce `<= 140 MiB`.
#[derive(Debug, Clone, Copy)]
pub struct SuiteMemGuard {
    suite_name: &'static str,
    baseline: ProcessOsSnapshot,
    peak_commit_delta_bytes: usize,
    peak_ws_bytes: usize,
}

impl SuiteMemGuard {
    pub fn enter(suite_name: &'static str) -> Self {
        // Pre-warm persistent singleton Spin-Park pools once per process so one-time OS worker
        // stack reservations are not misattributed to a sub-suite's tensor/table commit delta.
        let _ = hyperram_varpfor::global_pool();
        let _ = hyperram_faiss_duel::global_vector_pool();
        let _ = hyperram_vram::GemvPool::global();
        let baseline = query_process_os_snapshot().unwrap_or_default();
        print_mem_checkpoint(&format!("{suite_name} [START]"));
        Self {
            suite_name,
            baseline,
            peak_commit_delta_bytes: 0,
            peak_ws_bytes: baseline.working_set_bytes,
        }
    }

    pub fn sample(&mut self, stage: &str) {
        if let Ok(cur) = query_process_os_snapshot() {
            let delta = cur
                .private_commit_bytes
                .saturating_sub(self.baseline.private_commit_bytes);
            if delta > self.peak_commit_delta_bytes {
                self.peak_commit_delta_bytes = delta;
            }
            if cur.working_set_bytes > self.peak_ws_bytes {
                self.peak_ws_bytes = cur.working_set_bytes;
            }
            assert!(
                delta <= MAX_SUITE_COMMIT_DELTA_BYTES,
                "[LOW-COMMIT GUARD] Suite `{}` stage `{}` commit delta {:.2} MiB exceeded 140.00 MiB cap!",
                self.suite_name,
                stage,
                delta as f64 / MIB as f64
            );
        }
    }

    pub fn peak_commit_delta_mib(&self) -> f64 {
        self.peak_commit_delta_bytes as f64 / MIB as f64
    }

    pub fn finish(mut self) -> f64 {
        self.sample("exit");
        let peak_mib = self.peak_commit_delta_mib();
        print_mem_checkpoint(&format!(
            "{} [DONE | PeakCommitDelta={:.2} MiB <= 140 MiB]",
            self.suite_name, peak_mib
        ));
        peak_mib
    }
}

pub fn print_mem_checkpoint(label: &str) {
    let host = query_host_mem_summary();
    let proc_mem = query_process_os_snapshot().ok();
    match (host, proc_mem) {
        (Some(h), Some(p)) => {
            println!(
                "  [MEM GUARD: {label}] FreePhys={:.1} MiB | AvailCommit={:.1} MiB | ProcWS={:.2} MiB | ProcCommit={:.2} MiB | PF={}",
                h.avail_phys_bytes as f64 / MIB as f64,
                h.avail_commit_bytes as f64 / MIB as f64,
                p.working_set_bytes as f64 / MIB as f64,
                p.private_commit_bytes as f64 / MIB as f64,
                p.page_fault_count,
            );
        }
        _ => {
            println!("  [MEM GUARD: {label}] (OS memory snapshot unavailable)");
        }
    }
}

/// Fast deterministic SplitMix64 PRNG.
#[derive(Clone, Copy, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

/// Executes `op(shard_idx, item)` across `num_threads` persistent `SpinParkPool` workers (`< 80 ns` wakeup).
pub fn parallel_map_slices<T, R, F>(items: &[T], num_threads: usize, op: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
{
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let threads = num_threads.max(1).min(n);
    if threads == 1 {
        return items.iter().enumerate().map(|(i, x)| op(i, x)).collect();
    }
    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
    let slots_addr = slots.as_mut_ptr() as usize;
    hyperram_varpfor::global_pool().execute_tasks(n, threads, |idx, _| {
        let val = op(idx, &items[idx]);
        // SAFETY: Each `idx in 0..n` is claimed atomically by at most one worker before completion barrier.
        unsafe {
            *(slots_addr as *mut Option<R>).add(idx) = Some(val);
        }
    });
    slots
        .into_iter()
        .map(|s| s.expect("SpinParkPool left unpopulated shard slot"))
        .collect()
}

/// Per-operation latency, logical bandwidth, and live Intel RAPL energy reading.
#[derive(Debug, Clone, Copy)]
pub struct WindowProfile {
    pub iters: usize,
    pub latency_ms: f64,
    pub logical_gbps: f64,
    pub pkg_mj: f64,
    pub dram_mj: f64,
    pub pp0_mj: f64,
    pub avg_pkg_watts: f64,
    pub avg_dram_watts: f64,
    pub rapl_live: bool,
}

/// Profiles `op()` over at least `min_window_ms` (and at least `min_iters` iterations)
/// using live Intel RAPL (`EMI \Energy` picowatt-hour counters cross-checked with `\Power` mW).
pub fn profile_window_rapl<F>(
    session: &mut ProfilerSession,
    logical_bytes_per_op: usize,
    min_window_ms: u64,
    min_iters: usize,
    mut op: F,
) -> WindowProfile
where
    F: FnMut() -> u64,
{
    // Warmup pass outside timed/RAPL window.
    std::hint::black_box(op());

    let window = Duration::from_millis(min_window_ms.max(15));
    let target_iters = min_iters.max(1);

    let ((iters, sink), prof) = session.profile(|| {
        let t0 = Instant::now();
        let mut count = 0usize;
        let mut acc = 0u64;
        loop {
            acc ^= op();
            count += 1;
            if count >= target_iters && t0.elapsed() >= window {
                break;
            }
        }
        (count, acc)
    });
    std::hint::black_box(sink);

    let cc = session.last_power_crosscheck();
    let inv = 1.0 / (iters as f64);
    let t_sec = (prof.wall_sec * inv).max(1e-9);
    let latency_ms = t_sec * 1_000.0;
    let logical_gbps = (logical_bytes_per_op as f64 * 1e-9) / t_sec;

    let (pkg_j, dram_j, pp0_j, rapl_live) = if prof.pkg_joules > 0.0 {
        let dram = if prof.dram_joules > 0.0 {
            prof.dram_joules * inv
        } else {
            cc.pdh_dram_watts.max(0.0) * t_sec
        };
        let pp0 = if prof.core_pp0_joules > 0.0 {
            prof.core_pp0_joules * inv
        } else {
            cc.pdh_core_pp0_watts.max(0.0) * t_sec
        };
        (prof.pkg_joules * inv, dram, pp0, true)
    } else if cc.pdh_pkg_watts > 0.0 {
        (
            cc.pdh_pkg_watts * t_sec,
            cc.pdh_dram_watts.max(0.0) * t_sec,
            cc.pdh_core_pp0_watts.max(0.0) * t_sec,
            true,
        )
    } else {
        (0.0, 0.0, 0.0, false)
    };

    WindowProfile {
        iters,
        latency_ms,
        logical_gbps,
        pkg_mj: pkg_j * 1_000.0,
        dram_mj: dram_j * 1_000.0,
        pp0_mj: pp0_j * 1_000.0,
        avg_pkg_watts: pkg_j / t_sec,
        avg_dram_watts: dram_j / t_sec,
        rapl_live,
    }
}
