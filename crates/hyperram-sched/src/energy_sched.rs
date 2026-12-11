// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Checkbox 4: `EnergyAwareScheduler` — Live Intel RAPL Energy-Delay-SLA Optimizer
//! with 2-Competitive Ski-Rental Hysteresis.
//!
//! Uses `hyperram_profiler::ProfilerSession` live Intel RAPL (`RAPL_Package0_DRAM`,
//! `RAPL_Package0_PP0`, `RAPL_Package0_PKG` Joules & Watts) to profile and schedule
//! `(CodecVariant, ThreadCount)` operating points under four policies:
//! - [`EnergyPolicy::MaxThroughput`]: $\min T_{\text{sec}}$
//! - [`EnergyPolicy::MinEnergy`]: $\min E_{\text{pkg}}$
//! - [`EnergyPolicy::MinEdp`]: $\min (E_{\text{pkg}} \cdot T_{\text{sec}})$ (Pareto-optimal Energy-Delay Product)
//! - [`EnergyPolicy::SlaBounded`]: $\min E_{\text{pkg}}$ subject to $T_{\text{ms}} \le \text{max\_latency\_ms}$
//!
//! Online reconfigurations `(c_cur, k_cur) -> (c_new, k_new)` are gated by a 2-competitive
//! Ski-Rental hysteresis barrier $\text{regret}[p] \ge (1 + \gamma)\,\Phi_{\text{switch}}(\text{cur} \to p)$
//! with exponential decay, preventing ping-pong oscillation thrashing on transient fluctuations.

use std::time::{Duration, Instant};

use hyperram_algebra::SplitPlanePfor;
use hyperram_bitslice::BsiColumn;
use hyperram_competitors::{
    FastLanes1024, NativeU16Column, NativeU32Column, NativeU8Column,
};
use hyperram_pool::bdi::PAGE_SIZE;
use hyperram_prefetch::{chase_amac_prefetched, CompactBdiArena};
use hyperram_profiler::ProfilerSession;

/// Worker thread concurrency count (e.g. `1, 2, 4, 8`).
pub type ThreadCount = usize;

/// Storage & compressed-execution codec representations managed by [`EnergyAwareScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodecVariant {
    RawU32,
    NarrowU16,
    NarrowU8,
    FastLanesBitPack,
    SplitPlane8_4,
    BitSlice,
    BdiAmac4K,
}

impl CodecVariant {
    /// Human-readable short identifier for reporting.
    pub const fn name(self) -> &'static str {
        match self {
            Self::RawU32 => "RawU32",
            Self::NarrowU16 => "NarrowU16",
            Self::NarrowU8 => "NarrowU8",
            Self::FastLanesBitPack => "FastLanes1024",
            Self::SplitPlane8_4 => "SplitPlane8_4",
            Self::BitSlice => "BitSliceBsi",
            Self::BdiAmac4K => "BdiAmac4K",
        }
    }
}

/// Coordinates `(CodecVariant, ThreadCount)` in the scheduler configuration space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SchedConfigPoint {
    pub codec: CodecVariant,
    pub threads: ThreadCount,
}

/// Joint time-energy optimization policy for [`EnergyAwareScheduler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EnergyPolicy {
    /// Minimize wall-clock execution time `T_sec` (maximize throughput).
    MaxThroughput,
    /// Minimize CPU package energy `E_pkg` in Joules (tie-broken by `E_dram + E_pp0`, then `T_sec`).
    MinEnergy,
    /// Minimize Energy-Delay Product `EDP = E_pkg * T_sec` (`J * s`), guaranteed to lie on the
    /// `(T_sec, E_pkg)` Pareto frontier.
    MinEdp,
    /// Minimize `E_pkg` subject to `latency_ms <= max_latency_ms` (falls back to fastest `min T_sec`
    /// with `sla_satisfied = false` if no point can meet `max_latency_ms`).
    SlaBounded { max_latency_ms: f64 },
}

/// Query workload executed across segments of [`CodecCorpus`] during live RAPL profiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecQueryKind {
    /// Full-column decompression-free `sum_u64`.
    FullSum,
    /// Selective range filter `count_ge(threshold)` (unlocks MSB/high-plane DRAM skipping).
    SelectiveCountGe { threshold: u32 },
    /// Dependent random 4 KB page reads / AMAC pointer-chasing hops.
    RandomReads { chains_per_thread: usize, steps_per_chain: usize },
}

/// Hardware-profiled `(T_sec, E_joules, Watts, EDP)` measurement for a single `(CodecVariant, ThreadCount)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyProfilePoint {
    pub config: SchedConfigPoint,
    /// Per-operation execution time in seconds.
    pub t_sec: f64,
    /// Per-operation execution latency in milliseconds (`t_sec * 1000.0`).
    pub latency_ms: f64,
    /// Per-operation Intel RAPL DRAM energy in Joules.
    pub dram_joules: f64,
    /// Per-operation Intel RAPL Core (`PP0`) energy in Joules.
    pub core_pp0_joules: f64,
    /// Per-operation Intel RAPL Package (`PKG`) energy in Joules.
    pub pkg_joules: f64,
    /// Average DRAM power draw in Watts (`dram_joules / t_sec`).
    pub avg_dram_watts: f64,
    /// Average Core (`PP0`) power draw in Watts (`core_pp0_joules / t_sec`).
    pub avg_core_watts: f64,
    /// Average Package (`PKG`) power draw in Watts (`pkg_joules / t_sec`).
    pub avg_pkg_watts: f64,
    /// Energy-Delay Product `E_pkg * T_sec` (`Joule * sec`).
    pub edp_joule_sec: f64,
    /// Effective logical throughput in `GB/s` (`logical_bytes * 1e-9 / t_sec`).
    pub logical_gb_s: f64,
    /// Physical compressed in-RAM footprint in bytes.
    pub physical_bytes: usize,
    /// Whether this point lies on the non-dominated 2D `(t_sec, pkg_joules)` Pareto frontier.
    pub is_pareto_optimal: bool,
    /// True when energy was read directly from live hardware Intel RAPL counters.
    pub rapl_live_measured: bool,
}

/// Per-epoch telemetry emitted by [`EnergyAwareScheduler::observe_epoch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyEpochDecision {
    pub epoch: usize,
    pub policy: EnergyPolicy,
    pub previous_config: SchedConfigPoint,
    pub active_config: SchedConfigPoint,
    pub switched: bool,
    pub sla_satisfied: bool,
    pub exec_t_sec: f64,
    pub exec_pkg_joules: f64,
    pub switch_t_sec: f64,
    pub switch_pkg_joules: f64,
    pub peak_candidate_regret: f64,
    pub required_switch_threshold: f64,
}

/// Multi-segment, multi-codec in-RAM dataset (`<= 12 MiB` total for `1M` `u32` elements)
/// enabling lock-free parallel scans across `1..=8` threads and real Intel RAPL profiling.
pub struct CodecCorpus {
    total_elems: usize,
    num_segments: usize,
    raw_u32: Vec<NativeU32Column>,
    narrow_u16: Option<Vec<NativeU16Column>>,
    narrow_u8: Option<Vec<NativeU8Column>>,
    fastlanes: Vec<FastLanes1024>,
    split_plane: Vec<SplitPlanePfor>,
    bitslice: Vec<BsiColumn>,
    bdi_arena: CompactBdiArena,
}

impl CodecCorpus {
    /// Encodes `data` into `num_segments` (default `8`) independent parallel partitions across
    /// all applicable [`CodecVariant`]s so `1, 2, 4, 8` threads scan disjoint segments cleanly.
    pub fn from_u32_slice(data: &[u32], num_segments: usize) -> Self {
        assert!(!data.is_empty(), "CodecCorpus requires non-empty u32 slice");
        let segs = num_segments.max(1);
        let chunk_len = (data.len() + segs - 1) / segs;

        let mut min_v = u32::MAX;
        let mut max_v = 0u32;
        for &v in data {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let span = max_v - min_v;
        let fits_u16 = span <= u16::MAX as u32;
        let fits_u8 = span <= u8::MAX as u32;

        let mut raw_u32 = Vec::with_capacity(segs);
        let mut narrow_u16 = if fits_u16 {
            Some(Vec::with_capacity(segs))
        } else {
            None
        };
        let mut narrow_u8 = if fits_u8 {
            Some(Vec::with_capacity(segs))
        } else {
            None
        };
        let mut fastlanes = Vec::with_capacity(segs);
        let mut split_plane = Vec::with_capacity(segs);
        let mut bitslice = Vec::with_capacity(segs);

        for chunk in data.chunks(chunk_len) {
            raw_u32.push(NativeU32Column::from_slice(chunk));
            if let Some(ref mut v16) = narrow_u16 {
                v16.push(NativeU16Column::from_slice(chunk));
            }
            if let Some(ref mut v8) = narrow_u8 {
                v8.push(NativeU8Column::from_slice(chunk));
            }
            fastlanes.push(FastLanes1024::from_slice(chunk));
            split_plane.push(SplitPlanePfor::from_slice(chunk));
            bitslice.push(BsiColumn::from_slice(chunk));
        }

        // Build 4 KB BDI pages from `data` (1024 u32s per 4 KB page).
        let num_pages = (data.len() * 4 + PAGE_SIZE - 1) / PAGE_SIZE;
        let mut pages = vec![[0u8; PAGE_SIZE]; num_pages];
        for (i, &val) in data.iter().enumerate() {
            let byte_pos = i * 4;
            let pid = byte_pos / PAGE_SIZE;
            let off = byte_pos % PAGE_SIZE;
            pages[pid][off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        let bdi_arena = CompactBdiArena::from_pages(&pages);

        Self {
            total_elems: data.len(),
            num_segments: raw_u32.len(),
            raw_u32,
            narrow_u16,
            narrow_u8,
            fastlanes,
            split_plane,
            bitslice,
            bdi_arena,
        }
    }

    /// Logical uncompressed `u32` byte size (`total_elems * 4`).
    #[inline]
    pub fn logical_bytes(&self) -> usize {
        self.total_elems * std::mem::size_of::<u32>()
    }

    /// Lists all lossless [`CodecVariant`]s available in this corpus for `query`.
    pub fn available_codecs(&self, query: CodecQueryKind) -> Vec<CodecVariant> {
        if matches!(query, CodecQueryKind::RandomReads { .. }) {
            return vec![CodecVariant::RawU32, CodecVariant::BdiAmac4K];
        }
        let mut out = vec![CodecVariant::RawU32];
        if self.narrow_u16.is_some() {
            out.push(CodecVariant::NarrowU16);
        }
        if self.narrow_u8.is_some() {
            out.push(CodecVariant::NarrowU8);
        }
        out.push(CodecVariant::FastLanesBitPack);
        out.push(CodecVariant::SplitPlane8_4);
        out.push(CodecVariant::BitSlice);
        out
    }

    /// Physical in-RAM bytes occupied by `codec` across all segments.
    pub fn physical_bytes_of(&self, codec: CodecVariant) -> usize {
        match codec {
            CodecVariant::RawU32 => self.raw_u32.iter().map(|c| c.compressed_bytes()).sum(),
            CodecVariant::NarrowU16 => self
                .narrow_u16
                .as_ref()
                .map(|v| v.iter().map(|c| c.compressed_bytes()).sum())
                .unwrap_or(self.logical_bytes()),
            CodecVariant::NarrowU8 => self
                .narrow_u8
                .as_ref()
                .map(|v| v.iter().map(|c| c.compressed_bytes()).sum())
                .unwrap_or(self.logical_bytes()),
            CodecVariant::FastLanesBitPack => {
                self.fastlanes.iter().map(|c| c.compressed_bytes()).sum()
            }
            CodecVariant::SplitPlane8_4 => {
                self.split_plane.iter().map(|c| c.compressed_bytes()).sum()
            }
            CodecVariant::BitSlice => self.bitslice.iter().map(|c| c.compressed_bytes()).sum(),
            CodecVariant::BdiAmac4K => self.bdi_arena.physical_bytes(),
        }
    }

    #[inline]
    fn exec_segment(&self, codec: CodecVariant, seg_idx: usize, query: CodecQueryKind) -> u64 {
        match query {
            CodecQueryKind::FullSum => match codec {
                CodecVariant::RawU32 => self.raw_u32[seg_idx].sum_u64(),
                CodecVariant::NarrowU16 => self.narrow_u16.as_ref().unwrap()[seg_idx].sum_u64(),
                CodecVariant::NarrowU8 => self.narrow_u8.as_ref().unwrap()[seg_idx].sum_u64(),
                CodecVariant::FastLanesBitPack => self.fastlanes[seg_idx].sum_u64(),
                CodecVariant::SplitPlane8_4 => self.split_plane[seg_idx].sum_u64(),
                CodecVariant::BitSlice => self.bitslice[seg_idx].sum_u64(),
                CodecVariant::BdiAmac4K => {
                    // Sample 64 page headers if invoked on BDI
                    let pages = self.bdi_arena.logical_pages();
                    let mut acc = 0u64;
                    let mut p = seg_idx;
                    while p < pages {
                        acc = acc.wrapping_add(self.bdi_arena.read_u64(p, 0));
                        p += self.num_segments;
                    }
                    acc
                }
            },
            CodecQueryKind::SelectiveCountGe { threshold } => match codec {
                CodecVariant::RawU32 => self.raw_u32[seg_idx].count_ge(threshold) as u64,
                CodecVariant::NarrowU16 => {
                    self.narrow_u16.as_ref().unwrap()[seg_idx].count_ge(threshold) as u64
                }
                CodecVariant::NarrowU8 => {
                    self.narrow_u8.as_ref().unwrap()[seg_idx].count_ge(threshold) as u64
                }
                CodecVariant::FastLanesBitPack => {
                    self.fastlanes[seg_idx].count_ge(threshold) as u64
                }
                CodecVariant::SplitPlane8_4 => {
                    self.split_plane[seg_idx].count_ge(threshold).0 as u64
                }
                CodecVariant::BitSlice => self.bitslice[seg_idx].count_ge(threshold).0 as u64,
                CodecVariant::BdiAmac4K => 0,
            },
            CodecQueryKind::RandomReads {
                chains_per_thread,
                steps_per_chain,
            } => {
                let total_u64s = self.bdi_arena.logical_pages() * (PAGE_SIZE / 8);
                let mut starts = [0usize; 64];
                let count = chains_per_thread.min(64);
                for (i, slot) in starts[..count].iter_mut().enumerate() {
                    *slot = ((seg_idx * 131 + i * 977) ^ 0x5A5A) % total_u64s.max(1);
                }
                chase_amac_prefetched::<8>(&self.bdi_arena, &starts[..count], steps_per_chain).0
            }
        }
    }

    /// Executes one full query operation across all segments using `threads` parallel worker threads.
    pub fn execute_query(&self, codec: CodecVariant, threads: ThreadCount, query: CodecQueryKind) -> u64 {
        let t = threads.max(1);
        if t == 1 {
            let mut sum = 0u64;
            for seg in 0..self.num_segments {
                sum = sum.wrapping_add(self.exec_segment(codec, seg, query));
            }
            return std::hint::black_box(sum);
        }

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(t - 1);
            for tid in 1..t {
                handles.push(s.spawn(move || {
                    let mut local = 0u64;
                    let mut seg = tid;
                    while seg < self.num_segments {
                        local = local.wrapping_add(self.exec_segment(codec, seg, query));
                        seg += t;
                    }
                    local
                }));
            }
            let mut total = 0u64;
            let mut seg = 0usize;
            while seg < self.num_segments {
                total = total.wrapping_add(self.exec_segment(codec, seg, query));
                seg += t;
            }
            for h in handles {
                total = total.wrapping_add(h.join().unwrap());
            }
            std::hint::black_box(total)
        })
    }

    /// Executes `iters` back-to-back query passes reusing a single scoped thread pool across all
    /// `iters` passes (eliminating per-query OS `CreateThread` overhead during timed RAPL windows),
    /// or runs until `min_duration` elapses, returning `(completed_iters, checksum)`.
    pub fn execute_query_window(
        &self,
        codec: CodecVariant,
        threads: ThreadCount,
        query: CodecQueryKind,
        min_duration: Duration,
    ) -> (usize, u64) {
        let t = threads.max(1);
        if t == 1 {
            let t0 = Instant::now();
            let mut iters = 0usize;
            let mut acc = 0u64;
            loop {
                let mut sum = 0u64;
                for seg in 0..self.num_segments {
                    sum = sum.wrapping_add(self.exec_segment(codec, seg, query));
                }
                acc ^= std::hint::black_box(sum);
                iters += 1;
                if t0.elapsed() >= min_duration {
                    break;
                }
            }
            return (iters, acc);
        }

        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
        let step_gen = AtomicUsize::new(0);
        let done_workers = AtomicUsize::new(0);
        let stop_flag = AtomicBool::new(false);
        let partial_acc = AtomicU64::new(0);

        std::thread::scope(|s| {
            for tid in 1..t {
                let step_ref = &step_gen;
                let done_ref = &done_workers;
                let stop_ref = &stop_flag;
                let acc_ref = &partial_acc;
                s.spawn(move || {
                    let mut seen = 0usize;
                    loop {
                        let mut spins = 0u32;
                        let cur = loop {
                            if stop_ref.load(Ordering::Acquire) {
                                return;
                            }
                            let g = step_ref.load(Ordering::Acquire);
                            if g != seen {
                                break g;
                            }
                            spins += 1;
                            if spins < 64 {
                                std::hint::spin_loop();
                            } else {
                                std::thread::yield_now();
                            }
                        };
                        seen = cur;

                        let mut local = 0u64;
                        let mut seg = tid;
                        while seg < self.num_segments {
                            local = local.wrapping_add(self.exec_segment(codec, seg, query));
                            seg += t;
                        }
                        acc_ref.fetch_xor(local, Ordering::Relaxed);
                        done_ref.fetch_add(1, Ordering::Release);
                    }
                });
            }

            let t0 = Instant::now();
            let mut iters = 0usize;
            let mut master_acc = 0u64;
            loop {
                done_workers.store(0, Ordering::Relaxed);
                step_gen.fetch_add(1, Ordering::Release);

                let mut local0 = 0u64;
                let mut seg = 0usize;
                while seg < self.num_segments {
                    local0 = local0.wrapping_add(self.exec_segment(codec, seg, query));
                    seg += t;
                }

                let mut wait_spins = 0u32;
                while done_workers.load(Ordering::Acquire) < t - 1 {
                    wait_spins += 1;
                    if wait_spins < 64 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
                master_acc ^= std::hint::black_box(local0);
                iters += 1;
                if t0.elapsed() >= min_duration {
                    break;
                }
            }

            stop_flag.store(true, Ordering::Release);
            master_acc ^= partial_acc.load(Ordering::Relaxed);
            (iters, master_acc)
        })
    }
}

/// Marks non-dominated `(t_sec, pkg_joules)` points (`is_pareto_optimal = true`).
///
/// Point `a` dominates point `b` iff `a.t_sec <= b.t_sec && a.pkg_joules <= b.pkg_joules`
/// with at least one strict inequality (up to `1e-12` numerical tolerance).
pub fn mark_pareto_frontier(points: &mut [EnergyProfilePoint]) {
    const EPS: f64 = 1e-12;
    for i in 0..points.len() {
        let ti = points[i].t_sec;
        let ei = points[i].pkg_joules;
        let mut dominated = false;
        for j in 0..points.len() {
            if i == j {
                continue;
            }
            let tj = points[j].t_sec;
            let ej = points[j].pkg_joules;
            if tj <= ti + EPS && ej <= ei + EPS && (tj < ti - EPS || ej < ei - EPS) {
                dominated = true;
                break;
            }
        }
        points[i].is_pareto_optimal = !dominated;
    }
}

/// Profiles a `(CodecVariant, ThreadCount)` grid on live hardware via [`ProfilerSession`],
/// measuring real Intel RAPL `DRAM` + `PP0` + `PKG` Joules & Watts over at least `min_window_ms`
/// per point so Windows EMI energy counters latch true hardware deltas.
pub fn profile_corpus_grid_live(
    corpus: &CodecCorpus,
    query: CodecQueryKind,
    codecs: &[CodecVariant],
    thread_counts: &[ThreadCount],
    min_window_ms: u64,
) -> Vec<EnergyProfilePoint> {
    let mut session = ProfilerSession::new();
    let window = Duration::from_millis(min_window_ms.max(15));
    let logical_bytes = corpus.logical_bytes();
    let mut points = Vec::with_capacity(codecs.len() * thread_counts.len());

    for &codec in codecs {
        let phys_bytes = corpus.physical_bytes_of(codec);
        for &threads in thread_counts {
            let t_clamped = threads.max(1);
            // Warm up 1 iteration so caches/threads settle before RAPL window latches.
            let _ = corpus.execute_query(codec, t_clamped, query);

            let ((iters, _sink), prof) = session.profile(|| {
                corpus.execute_query_window(codec, t_clamped, query, window)
            });
            let crosscheck = session.last_power_crosscheck();

            let inv_iters = 1.0 / (iters.max(1) as f64);
            let t_sec = (prof.wall_sec * inv_iters).max(1e-9);
            let latency_ms = t_sec * 1_000.0;

            // Extract live Intel RAPL Joules/op:
            // 1. Prefer direct EMI `\Energy` picowatt-hour delta (`prof.pkg_joules > 0.0`).
            // 2. Cross-fill from EMI `\Power` (`crosscheck.pdh_pkg_watts > 0.0`) if measurement window
            //    fell between EMI energy counter ticks.
            // 3. Analytical CMOS + DDR4 fallback only if host exposes neither counter.
            let (dram_joules, core_pp0_joules, pkg_joules, rapl_live_measured) =
                if prof.pkg_joules > 0.0 {
                    (
                        prof.dram_joules * inv_iters,
                        prof.core_pp0_joules * inv_iters,
                        prof.pkg_joules * inv_iters,
                        true,
                    )
                } else if crosscheck.pdh_pkg_watts > 0.0 {
                    (
                        crosscheck.pdh_dram_watts.max(0.0) * t_sec,
                        crosscheck.pdh_core_pp0_watts.max(0.0) * t_sec,
                        crosscheck.pdh_pkg_watts * t_sec,
                        true,
                    )
                } else {
                    // Calibrated mobile 15W TDP (i5-8250U) fallback model when RAPL driver is absent.
                    let active_cores = (t_clamped.min(4) as f64)
                        + ((t_clamped.saturating_sub(4) as f64) * 0.30);
                    let freq = if prof.effective_freq_ghz > 0.2 {
                        prof.effective_freq_ghz.clamp(0.8, 3.6)
                    } else {
                        2.4
                    };
                    let core_w = 1.2 + active_cores * 2.1 * (freq / 2.4);
                    let dram_bw_gb_s = ((phys_bytes as f64) * 1e-9) / t_sec;
                    let dram_w = 0.45 + 0.14 * dram_bw_gb_s.min(28.0);
                    let pkg_w = core_w + dram_w + 0.9; // uncore / ring
                    (dram_w * t_sec, core_w * t_sec, pkg_w * t_sec, false)
                };

            let avg_dram_watts = dram_joules / t_sec;
            let avg_core_watts = core_pp0_joules / t_sec;
            let avg_pkg_watts = pkg_joules / t_sec;
            let edp_joule_sec = pkg_joules * t_sec;
            let logical_gb_s = (logical_bytes as f64 * 1e-9) / t_sec;

            points.push(EnergyProfilePoint {
                config: SchedConfigPoint {
                    codec,
                    threads: t_clamped,
                },
                t_sec,
                latency_ms,
                dram_joules,
                core_pp0_joules,
                pkg_joules,
                avg_dram_watts,
                avg_core_watts,
                avg_pkg_watts,
                edp_joule_sec,
                logical_gb_s,
                physical_bytes: phys_bytes,
                is_pareto_optimal: false,
                rapl_live_measured,
            });
        }
    }

    mark_pareto_frontier(&mut points);
    points
}

/// RAPL Energy-Aware Scheduler optimizing `(CodecVariant, ThreadCount)` across
/// [`EnergyPolicy`] objectives with 2-competitive Ski-Rental hysteresis against thrashing.
#[derive(Debug, Clone)]
pub struct EnergyAwareScheduler {
    policy: EnergyPolicy,
    current_config: SchedConfigPoint,
    points: Vec<EnergyProfilePoint>,
    accumulated_regret: Vec<f64>,
    hysteresis_gamma: f64,
    decay: f64,
    /// Equivalence factor converting 1x op reconfiguration work into migration `(T_mig, E_mig)`.
    migration_work_multiplier: f64,
    epochs_observed: usize,
    switches_count: usize,
    cumulative_t_sec: f64,
    cumulative_pkg_joules: f64,
}

impl EnergyAwareScheduler {
    /// Constructs an [`EnergyAwareScheduler`] from profiled `(CodecVariant, ThreadCount)` points,
    /// initial configuration, policy, and Ski-Rental parameters (`hysteresis_gamma >= 0.0`,
    /// `decay in (0.0, 1.0]`).
    ///
    /// - Setting `hysteresis_gamma = 0.0` and `decay = 1.0` yields the classic deterministic
    ///   **2-competitive Ski-Rental** online algorithm (`TotalCost <= 2 * OPT`).
    /// - Default production hysteresis (`with_defaults`: `gamma = 0.25`, `decay = 0.88`) suppresses
    ///   adversarial alternating ping-pong thrashing to zero switches while converging cleanly on
    ///   sustained regime or policy shifts.
    pub fn from_points(
        mut points: Vec<EnergyProfilePoint>,
        policy: EnergyPolicy,
        initial_config: Option<SchedConfigPoint>,
        hysteresis_gamma: f64,
        decay: f64,
    ) -> Self {
        assert!(
            !points.is_empty(),
            "EnergyAwareScheduler requires at least one EnergyProfilePoint"
        );
        assert!(hysteresis_gamma >= 0.0, "hysteresis_gamma must be >= 0.0");
        assert!(decay > 0.0 && decay <= 1.0, "decay must be in (0.0, 1.0]");

        mark_pareto_frontier(&mut points);
        let start_cfg = initial_config.unwrap_or_else(|| {
            Self::select_optimal_in_slice(&points, policy).0.config
        });
        assert!(
            points.iter().any(|p| p.config == start_cfg),
            "initial_config {:?} must exist in points",
            start_cfg
        );
        let n = points.len();

        Self {
            policy,
            current_config: start_cfg,
            points,
            accumulated_regret: vec![0.0; n],
            hysteresis_gamma,
            decay,
            migration_work_multiplier: 4.0,
            epochs_observed: 0,
            switches_count: 0,
            cumulative_t_sec: 0.0,
            cumulative_pkg_joules: 0.0,
        }
    }

    /// Creates an [`EnergyAwareScheduler`] with tuned Ski-Rental hysteresis defaults
    /// (`hysteresis_gamma = 0.25`, `decay = 0.95`).
    pub fn with_defaults(
        points: Vec<EnergyProfilePoint>,
        policy: EnergyPolicy,
        initial_config: Option<SchedConfigPoint>,
    ) -> Self {
        Self::from_points(points, policy, initial_config, 0.25, 0.95)
    }

    /// Profiles `corpus` live via Intel RAPL (`hyperram_profiler::ProfilerSession`) across
    /// `codecs x thread_counts` and initializes an [`EnergyAwareScheduler`].
    pub fn calibrate_live(
        corpus: &CodecCorpus,
        query: CodecQueryKind,
        codecs: &[CodecVariant],
        thread_counts: &[ThreadCount],
        min_window_ms: u64,
        policy: EnergyPolicy,
    ) -> Self {
        let points = profile_corpus_grid_live(corpus, query, codecs, thread_counts, min_window_ms);
        Self::with_defaults(points, policy, None)
    }

    #[inline]
    pub fn policy(&self) -> EnergyPolicy {
        self.policy
    }

    /// Updates the active [`EnergyPolicy`] and resets out-of-unit accumulated regret so subsequent
    /// epochs evaluate Ski-Rental hysteresis under the new policy's exact objective units.
    pub fn set_policy(&mut self, new_policy: EnergyPolicy) {
        if self.policy != new_policy {
            self.policy = new_policy;
            self.accumulated_regret.fill(0.0);
        }
    }

    #[inline]
    pub fn current_config(&self) -> SchedConfigPoint {
        self.current_config
    }

    #[inline]
    pub fn points(&self) -> &[EnergyProfilePoint] {
        &self.points
    }

    /// Returns all points lying on the non-dominated 2D `(T_sec, E_pkg)` Pareto frontier.
    pub fn pareto_frontier(&self) -> Vec<EnergyProfilePoint> {
        self.points
            .iter()
            .copied()
            .filter(|p| p.is_pareto_optimal)
            .collect()
    }

    #[inline]
    pub fn epochs_observed(&self) -> usize {
        self.epochs_observed
    }

    #[inline]
    pub fn switches_count(&self) -> usize {
        self.switches_count
    }

    #[inline]
    pub fn cumulative_t_sec(&self) -> f64 {
        self.cumulative_t_sec
    }

    #[inline]
    pub fn cumulative_pkg_joules(&self) -> f64 {
        self.cumulative_pkg_joules
    }

    /// Overrides the format-conversion / thread-repartition cost multiplier (default `4.0` op-equivalents).
    pub fn set_migration_work_multiplier(&mut self, mult: f64) {
        assert!(mult > 0.0, "migration_work_multiplier must be positive");
        self.migration_work_multiplier = mult;
    }

    /// Statelessly selects the global optimal [`EnergyProfilePoint`] under `policy`, returning
    /// `(optimal_point, sla_satisfied)`.
    pub fn select_static_optimal(&self, policy: EnergyPolicy) -> (EnergyProfilePoint, bool) {
        Self::select_optimal_in_slice(&self.points, policy)
    }

    /// Statelessly evaluates `policy` over an arbitrary slice of [`EnergyProfilePoint`]s.
    pub fn select_optimal_in_slice(
        points: &[EnergyProfilePoint],
        policy: EnergyPolicy,
    ) -> (EnergyProfilePoint, bool) {
        assert!(!points.is_empty(), "points must be non-empty");
        match policy {
            EnergyPolicy::MaxThroughput => {
                let best = points
                    .iter()
                    .copied()
                    .min_by(|a, b| {
                        a.t_sec
                            .total_cmp(&b.t_sec)
                            .then_with(|| a.pkg_joules.total_cmp(&b.pkg_joules))
                    })
                    .unwrap();
                (best, true)
            }
            EnergyPolicy::MinEnergy => {
                let best = points
                    .iter()
                    .copied()
                    .min_by(|a, b| {
                        a.pkg_joules
                            .total_cmp(&b.pkg_joules)
                            .then_with(|| {
                                (a.dram_joules + a.core_pp0_joules)
                                    .total_cmp(&(b.dram_joules + b.core_pp0_joules))
                            })
                            .then_with(|| a.t_sec.total_cmp(&b.t_sec))
                    })
                    .unwrap();
                (best, true)
            }
            EnergyPolicy::MinEdp => {
                let best = points
                    .iter()
                    .copied()
                    .min_by(|a, b| {
                        a.edp_joule_sec
                            .total_cmp(&b.edp_joule_sec)
                            .then_with(|| a.pkg_joules.total_cmp(&b.pkg_joules))
                    })
                    .unwrap();
                (best, true)
            }
            EnergyPolicy::SlaBounded { max_latency_ms } => {
                let feasible: Vec<EnergyProfilePoint> = points
                    .iter()
                    .copied()
                    .filter(|p| p.latency_ms <= max_latency_ms)
                    .collect();
                if !feasible.is_empty() {
                    let best = feasible
                        .into_iter()
                        .min_by(|a, b| {
                            a.pkg_joules
                                .total_cmp(&b.pkg_joules)
                                .then_with(|| a.t_sec.total_cmp(&b.t_sec))
                        })
                        .unwrap();
                    (best, true)
                } else {
                    // Fail-safe when SLA is tighter than hardware speed limit: choose min latency.
                    let fastest = points
                        .iter()
                        .copied()
                        .min_by(|a, b| a.t_sec.total_cmp(&b.t_sec))
                        .unwrap();
                    (fastest, false)
                }
            }
        }
    }

    /// Estimates transition overhead `(t_switch_sec, e_switch_pkg_joules)` from `from` to `to`.
    fn estimate_transition_cost(
        &self,
        from: &EnergyProfilePoint,
        to: &EnergyProfilePoint,
    ) -> (f64, f64) {
        if from.config == to.config {
            return (0.0, 0.0);
        }
        let codec_changed = from.config.codec != to.config.codec;
        let threads_changed = from.config.threads != to.config.threads;

        // Format transcode cost scales with `migration_work_multiplier` * target encode/scan work;
        // pure thread-count scaling without format transcode pays only lightweight barrier/wake cost (0.35x).
        let factor = if codec_changed && threads_changed {
            self.migration_work_multiplier * 1.15
        } else if codec_changed {
            self.migration_work_multiplier
        } else {
            self.migration_work_multiplier * 0.35
        };

        let base_t = 0.5 * (from.t_sec + to.t_sec);
        let base_e = 0.5 * (from.pkg_joules + to.pkg_joules);
        ((base_t * factor).max(1e-9), (base_e * factor).max(1e-12))
    }

    /// Evaluates scalar policy objective $\Phi(p)$ in consistent policy units across `table`.
    fn policy_scalar_cost(
        policy: EnergyPolicy,
        pt: &EnergyProfilePoint,
        any_sla_feasible: bool,
        max_pkg_j: f64,
    ) -> f64 {
        match policy {
            EnergyPolicy::MaxThroughput => pt.t_sec,
            EnergyPolicy::MinEnergy => pt.pkg_joules,
            EnergyPolicy::MinEdp => pt.edp_joule_sec,
            EnergyPolicy::SlaBounded { max_latency_ms } => {
                if !any_sla_feasible {
                    // When no point can satisfy the SLA, optimize purely for latency recovery.
                    pt.t_sec
                } else if pt.latency_ms <= max_latency_ms {
                    pt.pkg_joules
                } else {
                    // Proportional per-epoch SLA overrun cost (`pkg_joules + max_pkg_j * overrun_ratio`)
                    // ensures transient 1-epoch latency spikes stay below the Ski-Rental barrier
                    // while sustained SLA breaches accumulate regret and migrate smoothly.
                    let overrun_ratio =
                        (pt.latency_ms - max_latency_ms) / max_latency_ms.max(1e-6);
                    pt.pkg_joules + max_pkg_j.max(1e-6) * overrun_ratio
                }
            }
        }
    }

    /// Evaluates transition barrier $\Phi_{\text{switch}}(\text{cur} \to \text{cand})$ in matching policy units.
    fn policy_switch_cost(
        policy: EnergyPolicy,
        cur: &EnergyProfilePoint,
        t_mig: f64,
        e_mig: f64,
        any_sla_feasible: bool,
    ) -> f64 {
        match policy {
            EnergyPolicy::MaxThroughput => t_mig,
            EnergyPolicy::MinEnergy => e_mig,
            // Exact excess EDP paid during migration epoch: `(E_cur + E_mig)(T_cur + T_mig) - E_cur*T_cur`.
            EnergyPolicy::MinEdp => cur.pkg_joules * t_mig + e_mig * cur.t_sec + e_mig * t_mig,
            EnergyPolicy::SlaBounded { .. } => {
                if any_sla_feasible {
                    e_mig
                } else {
                    t_mig
                }
            }
        }
    }

    /// Observes one epoch using the scheduler's stored `EnergyProfilePoint` table.
    pub fn step_epoch(&mut self) -> EnergyEpochDecision {
        let snapshot = self.points.clone();
        self.observe_epoch(&snapshot)
    }

    /// Observes one workload epoch with updated `(CodecVariant, ThreadCount)` measurements
    /// (allowing dynamic workload shifts such as scan-heavy -> selective-filter -> SLA spike),
    /// updates 2-competitive Ski-Rental regrets, and reconfigures iff
    /// $\text{regret}[p^\star] \ge (1 + \gamma)\,\Phi_{\text{switch}}(\text{cur} \to p^\star)$.
    pub fn observe_epoch(&mut self, epoch_points: &[EnergyProfilePoint]) -> EnergyEpochDecision {
        assert_eq!(
            epoch_points.len(),
            self.points.len(),
            "epoch_points length ({}) must match scheduler configuration table ({})",
            epoch_points.len(),
            self.points.len()
        );
        for (dst, src) in self.points.iter_mut().zip(epoch_points.iter()) {
            assert_eq!(
                dst.config, src.config,
                "epoch_points config ordering mismatch: expected {:?}, got {:?}",
                dst.config, src.config
            );
            *dst = *src;
        }
        mark_pareto_frontier(&mut self.points);

        let epoch = self.epochs_observed;
        self.epochs_observed += 1;

        let cur_idx = self
            .points
            .iter()
            .position(|p| p.config == self.current_config)
            .expect("current_config present in points");
        let cur_pt = self.points[cur_idx];
        let prev_cfg = self.current_config;

        let any_sla_feasible = match self.policy {
            EnergyPolicy::SlaBounded { max_latency_ms } => {
                self.points.iter().any(|p| p.latency_ms <= max_latency_ms)
            }
            _ => true,
        };
        let max_pkg_j = self
            .points
            .iter()
            .map(|p| p.pkg_joules)
            .fold(0.0f64, f64::max);

        let cur_cost =
            Self::policy_scalar_cost(self.policy, &cur_pt, any_sla_feasible, max_pkg_j);

        let mut best_crossing: Option<(usize, f64, f64, f64)> = None; // (idx, ratio, regret, thresh)
        let mut peak_regret = 0.0f64;
        let mut peak_thresh = 0.0f64;

        for idx in 0..self.points.len() {
            let cand_pt = &self.points[idx];
            if idx == cur_idx {
                self.accumulated_regret[idx] = 0.0;
                continue;
            }

            let cand_feasible_now = match self.policy {
                EnergyPolicy::SlaBounded { max_latency_ms } if any_sla_feasible => {
                    cand_pt.latency_ms <= max_latency_ms
                }
                _ => true,
            };

            let cand_cost =
                Self::policy_scalar_cost(self.policy, cand_pt, any_sla_feasible, max_pkg_j);
            let instant_saving = cur_cost - cand_cost;
            let updated_regret =
                ((self.accumulated_regret[idx] + instant_saving) * self.decay).max(0.0);
            self.accumulated_regret[idx] = updated_regret;

            if !cand_feasible_now {
                continue;
            }

            let (t_mig, e_mig) = self.estimate_transition_cost(&cur_pt, cand_pt);
            let switch_cost = Self::policy_switch_cost(
                self.policy,
                &cur_pt,
                t_mig,
                e_mig,
                any_sla_feasible,
            );
            let threshold = ((1.0 + self.hysteresis_gamma) * switch_cost).max(1e-15);

            if updated_regret > peak_regret {
                peak_regret = updated_regret;
                peak_thresh = threshold;
            }

            if updated_regret >= threshold {
                let ratio = updated_regret / threshold;
                let take = match best_crossing {
                    None => true,
                    Some((_, best_ratio, best_reg, _)) => {
                        ratio > best_ratio + 1e-12
                            || ((ratio - best_ratio).abs() <= 1e-12 && updated_regret > best_reg)
                    }
                };
                if take {
                    best_crossing = Some((idx, ratio, updated_regret, threshold));
                }
            }
        }

        let (switched, switch_t_sec, switch_pkg_joules, req_thresh) =
            if let Some((win_idx, _, win_reg, win_thresh)) = best_crossing {
                let target_pt = self.points[win_idx];
                let (t_mig, e_mig) = self.estimate_transition_cost(&cur_pt, &target_pt);
                self.current_config = target_pt.config;
                self.accumulated_regret.fill(0.0);
                self.switches_count += 1;
                peak_regret = win_reg;
                (true, t_mig, e_mig, win_thresh)
            } else {
                (false, 0.0, 0.0, peak_thresh)
            };

        let active_pt = self
            .points
            .iter()
            .find(|p| p.config == self.current_config)
            .unwrap();
        let sla_satisfied = match self.policy {
            EnergyPolicy::SlaBounded { max_latency_ms } => active_pt.latency_ms <= max_latency_ms,
            _ => true,
        };

        self.cumulative_t_sec += cur_pt.t_sec + switch_t_sec;
        self.cumulative_pkg_joules += cur_pt.pkg_joules + switch_pkg_joules;

        EnergyEpochDecision {
            epoch,
            policy: self.policy,
            previous_config: prev_cfg,
            active_config: self.current_config,
            switched,
            sla_satisfied,
            exec_t_sec: cur_pt.t_sec,
            exec_pkg_joules: cur_pt.pkg_joules,
            switch_t_sec,
            switch_pkg_joules,
            peak_candidate_regret: peak_regret,
            required_switch_threshold: req_thresh,
        }
    }
}
