// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Shared utilities, RAII temp-directory guards, PRNGs, and parallel helpers for `hyperram-v2`.

use std::fs;
use std::path::{Path, PathBuf};
use std::thread;

use hyperram_profiler::{query_process_os_snapshot, HardwareProfile, ProcessOsSnapshot};
use hyperram_win11::query_system_ram;

pub const MIB: usize = 1024 * 1024;
pub const GIB: usize = 1024 * 1024 * 1024;

/// RAII guard that creates a temporary directory and removes it completely on `Drop`.
pub struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    pub fn new(path: impl Into<PathBuf>) -> std::io::Result<Self> {
        let path = path.into();
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if self.path.exists() {
            let _ = fs::remove_dir_all(&self.path);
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

/// Executes `op(shard_idx, item)` across `num_threads` using `std::thread::scope`,
/// returning collected per-shard results.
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
    let chunk_size = (n + threads - 1) / threads;
    thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for (t_idx, chunk) in items.chunks(chunk_size).enumerate() {
            let base_idx = t_idx * chunk_size;
            let op_ref = &op;
            handles.push(s.spawn(move || {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(j, item)| op_ref(base_idx + j, item))
                    .collect::<Vec<R>>()
            }));
        }
        let mut out = Vec::with_capacity(n);
        for h in handles {
            out.extend(h.join().expect("worker thread panicked"));
        }
        out
    })
}

/// Prints a compact system RAM & process memory status line for anti-paging verification.
pub fn print_mem_checkpoint(label: &str) {
    let sys = query_system_ram().ok();
    let proc_mem = query_process_os_snapshot().ok();
    match (sys, proc_mem) {
        (Some(s), Some(p)) => {
            println!(
                "  [MEM CHECK: {label}] FreePhys={:.1} MiB | AvailCommit={:.1} MiB | ProcWS={:.1} MiB | ProcCommit={:.1} MiB | PageFaults={}",
                s.avail_phys_bytes as f64 / MIB as f64,
                s.avail_commit_bytes as f64 / MIB as f64,
                p.working_set_bytes as f64 / MIB as f64,
                p.private_commit_bytes as f64 / MIB as f64,
                p.page_fault_count
            );
        }
        _ => {
            println!("  [MEM CHECK: {label}] (telemetry unavailable)");
        }
    }
}

/// Formats `HardwareProfile` summary metrics in a consistent one-line format.
pub fn format_profile_line(label: &str, prof: &HardwareProfile, logical_bytes: usize) -> String {
    let gb = logical_bytes as f64 * 1e-9;
    let gb_s = if prof.wall_sec > 0.0 { gb / prof.wall_sec } else { 0.0 };
    if prof.rapl_available {
        format!(
            "{label:<32} | {:>7.2} ms | {:>7.2} GB/s | Pkg {:>6.3} J ({:>5.2} W) | DRAM {:>6.3} J ({:>5.2} W) | PF {:>5}",
            prof.wall_sec * 1e3,
            gb_s,
            prof.pkg_joules,
            prof.avg_pkg_watts,
            prof.dram_joules,
            prof.avg_dram_watts,
            prof.page_fault_delta,
        )
    } else {
        format!(
            "{label:<32} | {:>7.2} ms | {:>7.2} GB/s | RAPL N/A | PF {:>5}",
            prof.wall_sec * 1e3,
            gb_s,
            prof.page_fault_delta,
        )
    }
}

/// Returns current process OS snapshot or default if unavailable.
pub fn os_snapshot_or_default() -> ProcessOsSnapshot {
    query_process_os_snapshot().unwrap_or_default()
}
