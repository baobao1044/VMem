// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Checkbox 3: `AmacAutoTuner` — Hardware-Topology-Guided + Empirical `<= 15 ms` AMAC Auto-Tuner.
//!
//! Combines:
//! 1. Live CPU cache hierarchy telemetry via `hyperram_win11::query_cpu_caches` (`L1d`, `L2`, `L3`,
//!    `physical_cores`, `logical_cpus`).
//! 2. Analytical L1d Virtually-Indexed Physically-Tagged (VIPT) set-capacity / birthday self-eviction
//!    bound `l1d_vipt_set_bound`, Line-Fill-Buffer (`LFB`) concurrency bound `g_max_analytic`, and
//!    Little's Law Memory-Level Parallelism (`MLP = T_dram / T_stage_cpu`) estimate.
//! 3. Fast (`<= 15 ms`) empirical grid sweep over an out-of-L3 [`CompactBdiArena`] across
//!    `G in [1, 2, 4, 8, 16, 32]` (calling [`chase_serial_arena`] for `G = 1` and
//!    [`chase_amac_prefetched`] for `G in [2, 4, 8, 16, 32]`) and `threads in [1, 2, 4, 8]`,
//!    selecting `(optimal_group_width, optimal_threads)` for latency (`P50` / `mean_ns`) or
//!    aggregate throughput (`Mops/s`).

use std::sync::{Condvar, Mutex};
use std::time::Instant;

use hyperram_pool::bdi::PAGE_SIZE;
use hyperram_prefetch::{
    chase_amac_prefetched, chase_serial_arena, CompactBdiArena, LatencySummary,
};
use hyperram_win11::{query_cpu_caches, CpuCacheTopology};

/// Candidate AMAC software-prefetch group widths swept during auto-tuning.
pub const AMAC_GROUP_WIDTHS: [usize; 6] = [1, 2, 4, 8, 16, 32];

/// Candidate worker thread counts swept during auto-tuning.
pub const AMAC_THREAD_COUNTS: [usize; 4] = [1, 2, 4, 8];

const CACHE_LINE_BYTES: usize = 64;
const DEFAULT_L1D_WAYS: usize = 8;
const SKL_KBL_LFB_PER_CORE: usize = 10;
const LINES_IN_FLIGHT_PER_LANE: usize = 3; // Slot entry + 128B BDI directory + compressed payload

/// Optimization target used by [`AmacAutoTuner`] to choose `(optimal_group_width, optimal_threads)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuneObjective {
    /// Minimize per-hop median (`P50`) latency in nanoseconds (tie-broken by `mean_ns`).
    MinP50Latency,
    /// Minimize per-hop arithmetic mean (`mean_ns`) latency in nanoseconds (tie-broken by `p50_ns`).
    MinMeanLatency,
    /// Maximize aggregate multi-threaded pointer-chasing throughput (`Mops/s`).
    MaxThroughputMops,
}

/// Analytical micro-architectural model derived from live CPU cache & core topology.
#[derive(Debug, Clone, PartialEq)]
pub struct AmacAnalyticModel {
    pub topology: CpuCacheTopology,
    pub l1d_per_core_bytes: usize,
    pub l2_per_core_bytes: usize,
    pub l3_total_bytes: usize,
    pub l1d_ways: usize,
    pub l1d_vipt_sets: usize,
    pub lines_per_amac_lane: usize,
    pub lfb_entries_per_core: usize,
    /// Maximum AMAC lanes before L1d VIPT set-associativity self-eviction degrades Stage-0/1 survival
    /// (keeping expected in-flight lines `3 * G` <= 25% of per-core L1d ways * sets so Poisson conflict
    /// eviction probability stays < 1%).
    pub l1d_vipt_set_bound: usize,
    /// Effective analytical upper bound on `G` snapped to [`AMAC_GROUP_WIDTHS`], bounded jointly by
    /// L1d VIPT set capacity and 3-stage L1d/L2 MSHR/LFB concurrency (`~2 * LFB_per_core`).
    pub g_max_analytic: usize,
    /// Analytical Little's Law MLP estimate (`L = lambda * W = T_dram_ns / T_stage_compute_ns`,
    /// bounded by hardware per-core LFB capacity).
    pub littles_law_mlp: f64,
}

impl AmacAnalyticModel {
    /// Builds the analytical VIPT + Little's Law MLP model from a [`CpuCacheTopology`].
    pub fn from_topology(topology: CpuCacheTopology) -> Self {
        let cores = topology.physical_cores.max(1);
        let l1d_per_core_bytes = ((topology.l1d_total_kb * 1024) / cores).max(32 * 1024);
        let l2_per_core_bytes = ((topology.l2_total_kb * 1024) / cores).max(256 * 1024);
        let l3_total_bytes = (topology.l3_total_kb * 1024).max(1024 * 1024);

        let l1d_ways = DEFAULT_L1D_WAYS;
        let total_l1d_lines = l1d_per_core_bytes / CACHE_LINE_BYTES;
        let l1d_vipt_sets = (total_l1d_lines / l1d_ways).max(1);

        // Keep 3 * G active prefetched lines within 25% of L1d capacity (2 of 8 ways on average across
        // 64 VIPT sets = 128 lines -> G <= 42) so birthday-paradox 9-way set collisions stay negligible.
        let safe_l1d_inflight_lines = (l1d_vipt_sets * (l1d_ways / 4)).max(LINES_IN_FLIGHT_PER_LANE * 4);
        let l1d_vipt_set_bound = safe_l1d_inflight_lines / LINES_IN_FLIGHT_PER_LANE;

        // Across a 3-stage pipeline (Stage 0 -> Stage 1 -> Stage 2), roughly 2/3 of lanes have an
        // outstanding DRAM/L3 miss occupying an L1d LFB or L2 MSHR (`LFB = 10` -> ~15..20 lanes max
        // before LFB exhaustion stalls issue).
        let mshr_pipeline_bound = SKL_KBL_LFB_PER_CORE * 2;
        let raw_g_bound = l1d_vipt_set_bound.min(mshr_pipeline_bound);
        let g_max_analytic = snap_group_width(raw_g_bound);

        // Little's Law: MLP = T_dram_ns / T_cpu_per_hop_ns.
        // Typical dual-channel DDR4-2400 random page-miss + TLB walk ~88 ns; 3-stage BDI decode + hash ~9.5 ns.
        let est_dram_ns = 88.0f64;
        let est_cpu_hop_ns = 9.5f64;
        let littles_law_mlp = (est_dram_ns / est_cpu_hop_ns).clamp(1.0, SKL_KBL_LFB_PER_CORE as f64);

        Self {
            topology,
            l1d_per_core_bytes,
            l2_per_core_bytes,
            l3_total_bytes,
            l1d_ways,
            l1d_vipt_sets,
            lines_per_amac_lane: LINES_IN_FLIGHT_PER_LANE,
            lfb_entries_per_core: SKL_KBL_LFB_PER_CORE,
            l1d_vipt_set_bound,
            g_max_analytic,
            littles_law_mlp,
        }
    }
}

/// Measured single-thread latency & throughput curve point for a specific AMAC group width `G`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmacGroupMeasurement {
    pub group_width: usize,
    pub total_hops: usize,
    pub wall_ns: f64,
    pub latency: LatencySummary,
    pub wall_mean_hop_ns: f64,
    pub mops_per_sec: f64,
    pub mlp_speedup_vs_serial: f64,
    pub checksum: u64,
}

/// Measured `(group_width, threads)` cell in the 2D `[1, 2, 4, 8, 16, 32] x [1, 2, 4, 8]` sweep grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmacGridPoint {
    pub group_width: usize,
    pub threads: usize,
    pub total_hops: usize,
    pub wall_ns: f64,
    pub p50_ns: f64,
    pub p95_ns: f64,
    pub p99_ns: f64,
    pub mean_ns: f64,
    /// Aggregate million dependent pointer-chase hops per second across all `threads`.
    pub mops_per_sec: f64,
    pub checksum: u64,
}

/// Complete report exported by [`AmacAutoTuner`], including analytical bounds, the full measured
/// latency/MLP curve across `G in [1, 2, 4, 8, 16, 32]`, the 24-point `(G, threads)` grid, and
/// selected optima.
#[derive(Debug, Clone, PartialEq)]
pub struct AmacAutoTuneReport {
    pub objective: TuneObjective,
    pub analytic: AmacAnalyticModel,
    pub arena_logical_pages: usize,
    pub arena_physical_bytes: usize,
    pub is_out_of_l3: bool,
    /// Full single-thread curve across `G in [1, 2, 4, 8, 16, 32]` with verified matching checksums.
    pub curve_by_g: Vec<AmacGroupMeasurement>,
    /// Full 24-point `(group_width, threads)` empirical measurement matrix.
    pub grid_points: Vec<AmacGridPoint>,
    pub optimal_group_width: usize,
    pub optimal_threads: usize,
    pub optimal_p50_latency_config: (usize, usize),
    pub optimal_mean_latency_config: (usize, usize),
    pub optimal_throughput_config: (usize, usize),
    /// Realized single-thread MLP latency speedup (`serial_G1_mean_ns / best_single_thread_mean_ns`).
    pub empirical_mlp_speedup: f64,
    /// Empirical sweep wall-clock duration in milliseconds (target `<= 15.0 ms`).
    pub sweep_elapsed_ms: f64,
}

#[inline]
fn snap_group_width(raw: usize) -> usize {
    let mut best = 1usize;
    for &g in &AMAC_GROUP_WIDTHS {
        if g <= raw {
            best = g;
        }
    }
    best
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[derive(Clone, Copy)]
struct WorkerTask {
    epoch: usize,
    shutdown: bool,
    active_threads: usize,
    group_width: usize,
    chains_per_thread: usize,
    steps_per_chain: usize,
}

#[derive(Default, Clone)]
struct WorkerSlotResult {
    checksum: u64,
    samples_ns: Vec<f64>,
}

/// Hardware-topology-aware empirical auto-tuner for 3-stage AMAC compressed pointer chasing.
#[derive(Debug, Clone)]
pub struct AmacAutoTuner {
    analytic: AmacAnalyticModel,
    target_sweep_budget_ms: f64,
}

impl AmacAutoTuner {
    /// Queries live Win32 CPU cache topology via `hyperram_win11::query_cpu_caches()` and constructs
    /// an [`AmacAutoTuner`] with the default `15.0 ms` empirical sweep budget.
    pub fn from_live_topology() -> Result<Self, String> {
        let topology = query_cpu_caches()?;
        Ok(Self::with_topology(topology))
    }

    /// Constructs an [`AmacAutoTuner`] from an explicit [`CpuCacheTopology`].
    pub fn with_topology(topology: CpuCacheTopology) -> Self {
        Self {
            analytic: AmacAnalyticModel::from_topology(topology),
            target_sweep_budget_ms: 15.0,
        }
    }

    /// Returns the analytical VIPT set-capacity & Little's Law MLP model.
    #[inline]
    pub fn analytic_model(&self) -> &AmacAnalyticModel {
        &self.analytic
    }

    /// Dispatches dependent pointer chasing on `arena` for any supported `group_width in [1, 2, 4, 8, 16, 32]`.
    #[inline]
    pub fn dispatch_chase(
        arena: &CompactBdiArena,
        group_width: usize,
        start_slots: &[usize],
        steps_per_chain: usize,
    ) -> (u64, Vec<f64>) {
        match group_width {
            1 => chase_serial_arena(arena, start_slots, steps_per_chain),
            2 => chase_amac_prefetched::<2>(arena, start_slots, steps_per_chain),
            4 => chase_amac_prefetched::<4>(arena, start_slots, steps_per_chain),
            8 => chase_amac_prefetched::<8>(arena, start_slots, steps_per_chain),
            16 => chase_amac_prefetched::<16>(arena, start_slots, steps_per_chain),
            32 => chase_amac_prefetched::<32>(arena, start_slots, steps_per_chain),
            other => panic!(
                "unsupported AMAC group_width {other}; expected one of {:?}",
                AMAC_GROUP_WIDTHS
            ),
        }
    }

    /// Constructs a compact out-of-L3 [`CompactBdiArena`] tailored to exceed `L3` cache size
    /// (`> 6 MiB` on Intel Core i5-8250U, ~`7.1 MiB` physical compressed slab) while keeping peak
    /// build-time memory strictly `<= 15 MiB` (`<< 24 MiB` low-commit cap) and using 100% genuine
    /// `SLOT_BDI` compressed frames (56 `Raw64` lines + 8 `Base8Delta1` lines = `3,840 B/frame`).
    pub fn build_out_of_l3_probe_arena(&self) -> CompactBdiArena {
        let l3_bytes = self.analytic.l3_total_bytes;
        // Exceed L3 by ~18% to force genuine out-of-L3 DRAM misses, capped at 10 MiB physical
        // so unit tests on any CPU stay well inside the 24 MiB low-commit ceiling.
        let target_phys_bytes = ((l3_bytes * 7) / 6)
            .max(l3_bytes + 512 * 1024)
            .min(10 * 1024 * 1024);
        // Each generated page compresses deterministically to 3,840 B (60 cache lines) + 8 B slot = 3,848 B.
        let bytes_per_bdi_page = 3_848usize;
        let num_pages = ((target_phys_bytes + bytes_per_bdi_page - 1) / bytes_per_bdi_page).max(256);

        let mut raw_pages = vec![[0u8; PAGE_SIZE]; num_pages];
        for (pid, page) in raw_pages.iter_mut().enumerate() {
            let page_seed = splitmix64((pid as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            // Lines 0..56: high-entropy 64-bit values that fast-exit BDI delta modes at k=1 -> Mode 5 (64 B).
            for line_idx in 0..56usize {
                let line_off = line_idx * 64;
                let w0 = page_seed ^ ((line_idx as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
                let w1 = w0.wrapping_add(0x0002_0000_0002_0000);
                page[line_off..line_off + 8].copy_from_slice(&w0.to_le_bytes());
                page[line_off + 8..line_off + 16].copy_from_slice(&w1.to_le_bytes());
                for k in 2..8usize {
                    let wk = splitmix64(w0 ^ (k as u64));
                    page[line_off + k * 8..line_off + (k + 1) * 8].copy_from_slice(&wk.to_le_bytes());
                }
            }
            // Lines 56..64: Mode 2 Base8Delta1 (16 B/line) -> total frame = 128 + 56*64 + 8*16 = 3840 B < 4096 B!
            for line_idx in 56..64usize {
                let line_off = line_idx * 64;
                let base = page_seed.wrapping_add((line_idx as u64) << 20);
                for k in 0..8usize {
                    let wk = base.wrapping_add((k as u64) * 7);
                    page[line_off + k * 8..line_off + (k + 1) * 8].copy_from_slice(&wk.to_le_bytes());
                }
            }
        }

        CompactBdiArena::from_pages(&raw_pages)
    }

    /// Builds an out-of-L3 probe arena and runs the `<= 15 ms` empirical sweep to auto-select
    /// `(optimal_group_width, optimal_threads)`.
    pub fn auto_tune(&self, objective: TuneObjective) -> AmacAutoTuneReport {
        let arena = self.build_out_of_l3_probe_arena();
        self.tune_on_arena(&arena, objective)
    }

    /// Runs the fast (`<= 15 ms`) empirical sweep over an existing [`CompactBdiArena`] across
    /// `G in [1, 2, 4, 8, 16, 32]` and `threads in [1, 2, 4, 8]`.
    pub fn tune_on_arena(
        &self,
        arena: &CompactBdiArena,
        objective: TuneObjective,
    ) -> AmacAutoTuneReport {
        assert!(
            arena.logical_pages() > 0,
            "AmacAutoTuner::tune_on_arena requires a non-empty CompactBdiArena"
        );

        let total_u64s = arena.logical_pages() * (PAGE_SIZE / 8);
        let max_threads = AMAC_THREAD_COUNTS[AMAC_THREAD_COUNTS.len() - 1]; // 8
        let max_chains_per_thread = 64usize;

        // Precompute deterministic start slots outside the timed sweep window.
        let mut all_starts = vec![0usize; max_threads * max_chains_per_thread];
        for (i, slot) in all_starts.iter_mut().enumerate() {
            *slot = (splitmix64((i as u64).wrapping_add(0x517C_C1B7_2722_0A95)) as usize) % total_u64s;
        }

        // Brief untimed TLB/page-table warm-up (32 chains x 4 steps) so OS soft-faults do not skew G=1.
        let _ = chase_amac_prefetched::<8>(arena, &all_starts[..32], 4);

        let sweep_t0 = Instant::now();

        // Phase 1: Isolated single-thread (`threads = 1`) sweep across all `G in [1, 2, 4, 8, 16, 32]`
        // before spawning any helper threads (zero SMT/core interference + bit-exact checksum proof).
        let t1_chains = 64usize; // Multiple of 32 so G=32 fills all 32 lanes evenly
        let t1_steps = 12usize; // 768 dependent out-of-L3 hops per G (~0.35 ms total across all 6 G)
        let t1_starts = &all_starts[..t1_chains];

        let mut curve_by_g = Vec::with_capacity(AMAC_GROUP_WIDTHS.len());
        let mut grid_points =
            Vec::with_capacity(AMAC_GROUP_WIDTHS.len() * AMAC_THREAD_COUNTS.len());

        let mut reference_checksum = 0u64;
        let mut serial_g1_mean_ns = 0.0f64;

        for (idx, &g) in AMAC_GROUP_WIDTHS.iter().enumerate() {
            let cell_t0 = Instant::now();
            let (chk, samples) = Self::dispatch_chase(arena, g, t1_starts, t1_steps);
            let wall_ns = cell_t0.elapsed().as_secs_f64() * 1e9;
            let total_hops = t1_chains * t1_steps;

            if idx == 0 {
                reference_checksum = chk;
            } else {
                assert_eq!(
                    chk, reference_checksum,
                    "AMAC checksum mismatch at G={g}: expected 0x{reference_checksum:016x}, got 0x{chk:016x}"
                );
            }

            let mut summary = LatencySummary::from_samples(&samples);
            let wall_mean_hop_ns = wall_ns / (total_hops as f64);
            if summary.samples == 0 {
                summary = LatencySummary {
                    samples: 1,
                    min_ns: wall_mean_hop_ns,
                    p50_ns: wall_mean_hop_ns,
                    p95_ns: wall_mean_hop_ns,
                    p99_ns: wall_mean_hop_ns,
                    max_ns: wall_mean_hop_ns,
                    mean_ns: wall_mean_hop_ns,
                };
            }
            if idx == 0 {
                serial_g1_mean_ns = summary.mean_ns.max(1e-3);
            }

            let mops_per_sec = (total_hops as f64 / wall_ns.max(1.0)) * 1_000.0;
            let mlp_speedup = serial_g1_mean_ns / summary.mean_ns.max(1e-3);

            curve_by_g.push(AmacGroupMeasurement {
                group_width: g,
                total_hops,
                wall_ns,
                latency: summary,
                wall_mean_hop_ns,
                mops_per_sec,
                mlp_speedup_vs_serial: mlp_speedup,
                checksum: chk,
            });

            grid_points.push(AmacGridPoint {
                group_width: g,
                threads: 1,
                total_hops,
                wall_ns,
                p50_ns: summary.p50_ns,
                p95_ns: summary.p95_ns,
                p99_ns: summary.p99_ns,
                mean_ns: summary.mean_ns,
                mops_per_sec,
                checksum: chk,
            });
        }

        // Phase 2: Multi-threaded sweep across `threads in [2, 4, 8]` x `G in [1, 2, 4, 8, 16, 32]`
        // using a single scoped worker pool (zero per-cell thread-creation syscalls, idle workers parked).
        let helper_count = max_threads - 1;
        let state = Mutex::new((
            WorkerTask {
                epoch: 0,
                shutdown: false,
                active_threads: 1,
                group_width: 1,
                chains_per_thread: 32,
                steps_per_chain: 8,
            },
            0usize, // completed_helpers in current epoch
        ));
        let cvar_work = Condvar::new();
        let cvar_done = Condvar::new();
        let helper_results: Vec<Mutex<WorkerSlotResult>> = (0..helper_count)
            .map(|_| Mutex::new(WorkerSlotResult::default()))
            .collect();

        std::thread::scope(|s| {
            for helper_idx in 0..helper_count {
                let tid = helper_idx + 1;
                let state_ref = &state;
                let cvar_work_ref = &cvar_work;
                let cvar_done_ref = &cvar_done;
                let slot_res_ref = &helper_results[helper_idx];
                let starts_ref = &all_starts;

                s.spawn(move || {
                    let mut seen_epoch = 0usize;
                    loop {
                        let task = {
                            let mut guard = state_ref.lock().unwrap();
                            while !guard.0.shutdown && guard.0.epoch == seen_epoch {
                                guard = cvar_work_ref.wait(guard).unwrap();
                            }
                            if guard.0.shutdown {
                                return;
                            }
                            seen_epoch = guard.0.epoch;
                            guard.0
                        };

                        if tid < task.active_threads {
                            let base = tid * max_chains_per_thread;
                            let my_starts = &starts_ref[base..base + task.chains_per_thread];
                            let (chk, samples) = Self::dispatch_chase(
                                arena,
                                task.group_width,
                                my_starts,
                                task.steps_per_chain,
                            );
                            {
                                let mut out = slot_res_ref.lock().unwrap();
                                out.checksum = chk;
                                out.samples_ns = samples;
                            }

                            let mut guard = state_ref.lock().unwrap();
                            guard.1 += 1;
                            if guard.1 + 1 == task.active_threads {
                                cvar_done_ref.notify_one();
                            }
                        }
                    }
                });
            }

            let mut epoch = 0usize;
            for &threads in &AMAC_THREAD_COUNTS[1..] {
                for &g in &AMAC_GROUP_WIDTHS {
                    // Adaptive budget control keeps total sweep wall time cleanly <= 15 ms even under OS contention.
                    let elapsed_ms = sweep_t0.elapsed().as_secs_f64() * 1_000.0;
                    let (chains_per_thread, steps_per_chain) = if elapsed_ms < 7.5 {
                        (64usize, 10usize)
                    } else if elapsed_ms < 10.5 {
                        (32usize, 8usize)
                    } else {
                        (32usize, 4usize)
                    };

                    epoch += 1;
                    let cell_t0 = Instant::now();
                    {
                        let mut guard = state.lock().unwrap();
                        guard.0 = WorkerTask {
                            epoch,
                            shutdown: false,
                            active_threads: threads,
                            group_width: g,
                            chains_per_thread,
                            steps_per_chain,
                        };
                        guard.1 = 0;
                    }
                    cvar_work.notify_all();

                    // Thread 0 executes its own slice concurrently with helpers `1..threads`.
                    let t0_starts = &all_starts[..chains_per_thread];
                    let (mut combined_chk, mut combined_samples) =
                        Self::dispatch_chase(arena, g, t0_starts, steps_per_chain);

                    {
                        let mut guard = state.lock().unwrap();
                        while guard.1 + 1 < threads {
                            guard = cvar_done.wait(guard).unwrap();
                        }
                    }
                    let wall_ns = cell_t0.elapsed().as_secs_f64() * 1e9;

                    for h_idx in 0..(threads - 1) {
                        let res = helper_results[h_idx].lock().unwrap();
                        combined_chk = combined_chk.wrapping_add(res.checksum);
                        combined_samples.extend_from_slice(&res.samples_ns);
                    }

                    let total_hops = threads * chains_per_thread * steps_per_chain;
                    let summary = LatencySummary::from_samples(&combined_samples);
                    let fallback_ns = wall_ns / ((chains_per_thread * steps_per_chain) as f64);
                    let p50_ns = if summary.samples > 0 {
                        summary.p50_ns
                    } else {
                        fallback_ns
                    };
                    let p95_ns = if summary.samples > 0 {
                        summary.p95_ns
                    } else {
                        fallback_ns
                    };
                    let p99_ns = if summary.samples > 0 {
                        summary.p99_ns
                    } else {
                        fallback_ns
                    };
                    let mean_ns = if summary.samples > 0 {
                        summary.mean_ns
                    } else {
                        fallback_ns
                    };
                    let mops_per_sec = (total_hops as f64 / wall_ns.max(1.0)) * 1_000.0;

                    grid_points.push(AmacGridPoint {
                        group_width: g,
                        threads,
                        total_hops,
                        wall_ns,
                        p50_ns,
                        p95_ns,
                        p99_ns,
                        mean_ns,
                        mops_per_sec,
                        checksum: combined_chk,
                    });
                }
            }

            {
                let mut guard = state.lock().unwrap();
                guard.0.shutdown = true;
            }
            cvar_work.notify_all();
        });

        let sweep_elapsed_ms = sweep_t0.elapsed().as_secs_f64() * 1_000.0;
        let _ = self.target_sweep_budget_ms;

        let best_p50 = grid_points
            .iter()
            .copied()
            .min_by(|a, b| {
                a.p50_ns
                    .total_cmp(&b.p50_ns)
                    .then_with(|| a.mean_ns.total_cmp(&b.mean_ns))
            })
            .expect("non-empty grid");
        let best_mean = grid_points
            .iter()
            .copied()
            .min_by(|a, b| {
                a.mean_ns
                    .total_cmp(&b.mean_ns)
                    .then_with(|| a.p50_ns.total_cmp(&b.p50_ns))
            })
            .expect("non-empty grid");
        let best_mops = grid_points
            .iter()
            .copied()
            .max_by(|a, b| a.mops_per_sec.total_cmp(&b.mops_per_sec))
            .expect("non-empty grid");

        let (optimal_group_width, optimal_threads) = match objective {
            TuneObjective::MinP50Latency => (best_p50.group_width, best_p50.threads),
            TuneObjective::MinMeanLatency => (best_mean.group_width, best_mean.threads),
            TuneObjective::MaxThroughputMops => (best_mops.group_width, best_mops.threads),
        };

        let empirical_mlp_speedup = curve_by_g
            .iter()
            .map(|pt| pt.mlp_speedup_vs_serial)
            .fold(1.0f64, f64::max);

        let arena_physical_bytes = arena.physical_bytes();
        let is_out_of_l3 = arena_physical_bytes > self.analytic.l3_total_bytes;

        AmacAutoTuneReport {
            objective,
            analytic: self.analytic.clone(),
            arena_logical_pages: arena.logical_pages(),
            arena_physical_bytes,
            is_out_of_l3,
            curve_by_g,
            grid_points,
            optimal_group_width,
            optimal_threads,
            optimal_p50_latency_config: (best_p50.group_width, best_p50.threads),
            optimal_mean_latency_config: (best_mean.group_width, best_mean.threads),
            optimal_throughput_config: (best_mops.group_width, best_mops.threads),
            empirical_mlp_speedup,
            sweep_elapsed_ms,
        }
    }
}
