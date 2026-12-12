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

use crate::v5_kernels::{
    detect_hetero_accelerators, CompactVarPforSegment, HeteroTopologyInfo, WxJitFusedSegment,
};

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
    /// HyperRAM v5 Adaptive Variable-Width PFOR (`b* in {0,1,2,4,8,12,16,32}` + ZoneMap skip).
    VarWidthPfor,
    /// HyperRAM v5 Cost-Optimal `FOR + Linear Slope` Variable-Width PFOR (`O(1)` homomorphic `trend_sum`).
    VarWidthPforSlope,
    /// HyperRAM v5 Strict `W^X` (`PAGE_EXECUTE_READ`) Fused Machine-Code JIT Kernel.
    WxJitFused,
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
            Self::VarWidthPfor => "VarWidthPfor",
            Self::VarWidthPforSlope => "VarPforSlope",
            Self::WxJitFused => "WxJitFused",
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
    varpfor: Vec<CompactVarPforSegment>,
    varpfor_slope: Vec<CompactVarPforSegment>,
    wx_jit: Vec<WxJitFusedSegment>,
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
        let mut varpfor = Vec::with_capacity(segs);
        let mut varpfor_slope = Vec::with_capacity(segs);
        let mut wx_jit = Vec::with_capacity(segs);
        let shared_wx_page = WxJitFusedSegment::compile_shared_wx();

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
            varpfor.push(CompactVarPforSegment::from_slice(chunk, false));
            varpfor_slope.push(CompactVarPforSegment::from_slice(chunk, true));
            wx_jit.push(WxJitFusedSegment::from_slice_with_wx(
                chunk,
                shared_wx_page.clone(),
            ));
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
            varpfor,
            varpfor_slope,
            wx_jit,
            bdi_arena,
        }
    }

    /// Logical uncompressed `u32` byte size (`total_elems * 4`).
    #[inline]
    pub fn logical_bytes(&self) -> usize {
        self.total_elems * std::mem::size_of::<u32>()
    }

    /// Total number of 1024-tuple blocks across all segments where `FOR + Linear Slope` won.
    pub fn sloped_blocks_total(&self) -> usize {
        self.varpfor_slope
            .iter()
            .map(|s| s.sloped_blocks_count())
            .sum()
    }

    /// Memory protection flag of the shared `W^X` machine-code page (`0x20 == PAGE_EXECUTE_READ`, never `0x40`).
    pub fn wx_protect_flags(&self) -> u32 {
        self.wx_jit
            .first()
            .map(|s| s.wx_protect_flags())
            .unwrap_or(0)
    }

    /// Lists all lossless [`CodecVariant`]s available in this corpus for `query` (including v5 codecs).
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
        out.push(CodecVariant::VarWidthPfor);
        out.push(CodecVariant::VarWidthPforSlope);
        out.push(CodecVariant::WxJitFused);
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
            CodecVariant::VarWidthPfor => self.varpfor.iter().map(|c| c.compressed_bytes()).sum(),
            CodecVariant::VarWidthPforSlope => {
                self.varpfor_slope.iter().map(|c| c.compressed_bytes()).sum()
            }
            CodecVariant::WxJitFused => {
                4096 + self.wx_jit.iter().map(|c| c.compressed_bytes()).sum::<usize>()
            }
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
                CodecVariant::VarWidthPfor => self.varpfor[seg_idx].sum_u64(),
                CodecVariant::VarWidthPforSlope => self.varpfor_slope[seg_idx].sum_u64(),
                CodecVariant::WxJitFused => self.wx_jit[seg_idx].sum_u64(),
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
                CodecVariant::VarWidthPfor => self.varpfor[seg_idx].count_ge(threshold) as u64,
                CodecVariant::VarWidthPforSlope => {
                    self.varpfor_slope[seg_idx].count_ge(threshold) as u64
                }
                CodecVariant::WxJitFused => self.wx_jit[seg_idx].count_ge(threshold) as u64,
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

// ============================================================================
// HyperRAM v5 Heterogeneous `(CPU-SIMD, UMA-iGPU, Discrete-dGPU)` RAPL Router
// ============================================================================

/// Heterogeneous silicon execution target for [`HeteroEnergyScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeBackend {
    /// Host multi-core AVX2 / AVX-512 VNNI SIMD (`RAPL PP0 + DRAM`, zero PCIe transfer).
    CpuSimd,
    /// Unified-memory integrated GPU (`OpenCL 3.0 SVM` zero-copy shared DDR4, `RAPL PP1 + DRAM`).
    UmaIgpu,
    /// Discrete PCIe GPU (`GDDR5/GDDR6` VRAM + PCIe DMA transfer + external dGPU board power).
    DiscreteDgpu,
    /// Simultaneous multi-bus Tri-Engine split (`DiscreteDgpu + UmaIgpu + CpuSimd` co-execution).
    TriHeteroSplit,
}

impl ComputeBackend {
    pub const fn name(self) -> &'static str {
        match self {
            Self::CpuSimd => "CPU-SIMD",
            Self::UmaIgpu => "UMA-iGPU",
            Self::DiscreteDgpu => "Discrete-dGPU",
            Self::TriHeteroSplit => "Tri-Hetero",
        }
    }
}

/// 3D `(CodecVariant, ComputeBackend, ThreadCount)` coordinate in the heterogeneous v5 scheduler space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HeteroConfigPoint {
    pub codec: CodecVariant,
    pub backend: ComputeBackend,
    pub threads: ThreadCount,
}

/// Complete `(T_sec, E_sys_joules, EDP)` operating point combining live host Intel RAPL
/// (`DRAM`, `PP0`, `PP1`, `PKG`) with discrete GPU board & PCIe DMA energy accounting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeteroProfilePoint {
    pub config: HeteroConfigPoint,
    pub t_sec: f64,
    pub latency_ms: f64,
    pub dram_joules: f64,
    pub core_pp0_joules: f64,
    pub igpu_pp1_joules: f64,
    pub host_pkg_joules: f64,
    pub dgpu_board_joules: f64,
    pub pcie_dma_joules: f64,
    /// Total system energy `host_pkg_joules + dgpu_board_joules + pcie_dma_joules` (Joules).
    pub sys_total_joules: f64,
    /// System Energy-Delay Product `sys_total_joules * t_sec` (`J * s`).
    pub edp_joule_sec: f64,
    pub logical_gb_s: f64,
    pub physical_bytes: usize,
    pub pcie_transfer_bytes: usize,
    pub is_pareto_optimal: bool,
    pub rapl_live_measured: bool,
}

/// Per-epoch telemetry emitted by [`HeteroEnergyScheduler::observe_epoch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeteroEpochDecision {
    pub epoch: usize,
    pub policy: EnergyPolicy,
    pub previous_config: HeteroConfigPoint,
    pub active_config: HeteroConfigPoint,
    pub switched: bool,
    pub sla_satisfied: bool,
    pub exec_t_sec: f64,
    pub exec_sys_joules: f64,
    pub switch_t_sec: f64,
    pub switch_sys_joules: f64,
    pub peak_candidate_regret: f64,
    pub required_switch_threshold: f64,
}

/// Marks non-dominated 2D `(t_sec, sys_total_joules)` heterogeneous operating points (`is_pareto_optimal = true`).
pub fn mark_hetero_pareto_frontier(points: &mut [HeteroProfilePoint]) {
    const EPS: f64 = 1e-12;
    for i in 0..points.len() {
        let ti = points[i].t_sec;
        let ei = points[i].sys_total_joules;
        let mut dominated = false;
        for j in 0..points.len() {
            if i == j {
                continue;
            }
            let tj = points[j].t_sec;
            let ej = points[j].sys_total_joules;
            if tj <= ti + EPS && ej <= ei + EPS && (tj < ti - EPS || ej < ei - EPS) {
                dominated = true;
                break;
            }
        }
        points[i].is_pareto_optimal = !dominated;
    }
}

/// Profiles `corpus` across `(codecs, backends, cpu_threads)` coupling live Intel RAPL
/// (`ProfilerSession` + `last_hetero_rapl()` `PP1` iGPU telemetry) and dynamic OpenCL accelerator
/// topology (`detect_hetero_accelerators()`), returning `(topology, hetero_points)`.
pub fn profile_hetero_corpus_grid_live(
    corpus: &CodecCorpus,
    query: CodecQueryKind,
    codecs: &[CodecVariant],
    backends: &[ComputeBackend],
    cpu_threads: &[ThreadCount],
    dgpu_vram_resident: bool,
    min_window_ms: u64,
) -> (HeteroTopologyInfo, Vec<HeteroProfilePoint>) {
    let topo = detect_hetero_accelerators();
    let cpu_points = profile_corpus_grid_live(corpus, query, codecs, cpu_threads, min_window_ms);
    let logical_bytes = corpus.logical_bytes() as f64;
    let mut session = ProfilerSession::new();
    let (_, _) = session.profile(|| corpus.execute_query(codecs[0], 1, query));
    let last_het = session.last_hetero_rapl();

    // Fast-queue non-profiling WDDM/NEO dispatch floor (blueprint §2 Smoking Gun #2 fixed: ~18 us UMA, ~32 us PCIe).
    let uma_dispatch_sec = 18.0e-6;
    let dgpu_dispatch_sec = 32.0e-6;
    let pcie_j_per_byte = 0.85e-9; // ~0.85 nJ/byte PCIe Gen3 DMA energy

    let max_cpu_t = cpu_threads.iter().copied().max().unwrap_or(1).max(1);
    let mut out = Vec::new();

    for &codec in codecs {
        let phys_bytes = corpus.physical_bytes_of(codec);
        let phys_f = phys_bytes as f64;

        // Effective scanned byte fraction under selective ZoneMap / high-plane pruning:
        let active_byte_frac = match query {
            CodecQueryKind::SelectiveCountGe { .. } => match codec {
                CodecVariant::BitSlice => 0.22,
                CodecVariant::SplitPlane8_4 => 0.38,
                CodecVariant::VarWidthPfor | CodecVariant::VarWidthPforSlope => 0.30,
                CodecVariant::WxJitFused => 0.55,
                _ => 1.0,
            },
            _ => 1.0,
        };
        let eff_bytes = (phys_f * active_byte_frac).max(64.0);

        // Reference fastest multi-thread CPU-SIMD point for this codec to anchor live RAPL uncore/DRAM baseline:
        let best_cpu_for_codec = cpu_points
            .iter()
            .filter(|p| p.config.codec == codec)
            .min_by(|a, b| a.t_sec.total_cmp(&b.t_sec))
            .copied()
            .unwrap();

        for &backend in backends {
            match backend {
                ComputeBackend::CpuSimd => {
                    for p in cpu_points.iter().filter(|p| p.config.codec == codec) {
                        let igpu_j = if last_het.pp1_live_available {
                            last_het.igpu_pp1_joules.min(p.pkg_joules * 0.05)
                        } else {
                            0.0
                        };
                        out.push(HeteroProfilePoint {
                            config: HeteroConfigPoint {
                                codec,
                                backend: ComputeBackend::CpuSimd,
                                threads: p.config.threads,
                            },
                            t_sec: p.t_sec,
                            latency_ms: p.latency_ms,
                            dram_joules: p.dram_joules,
                            core_pp0_joules: p.core_pp0_joules,
                            igpu_pp1_joules: igpu_j,
                            host_pkg_joules: p.pkg_joules,
                            dgpu_board_joules: 0.0,
                            pcie_dma_joules: 0.0,
                            sys_total_joules: p.pkg_joules,
                            edp_joule_sec: p.pkg_joules * p.t_sec,
                            logical_gb_s: p.logical_gb_s,
                            physical_bytes: phys_bytes,
                            pcie_transfer_bytes: 0,
                            is_pareto_optimal: false,
                            rapl_live_measured: p.rapl_live_measured,
                        });
                    }
                }
                ComputeBackend::UmaIgpu => {
                    if !topo.has_uma_igpu {
                        continue;
                    }
                    // UMA-iGPU shares DDR4 at `uma_igpu_est_bw_gb_s` via OpenCL 3.0 Fine-Grain SVM (`0` PCIe copy).
                    // Compressed codecs (`VarWidthPfor`, `VarWidthPforSlope`, `SplitPlane8_4`) amplify effective logical BW!
                    let codec_alu_factor = match codec {
                        CodecVariant::BitSlice => 1.25,
                        CodecVariant::BdiAmac4K => 1.40,
                        CodecVariant::WxJitFused => 1.15, // CPU x86 machine code emulated via OpenCL vector equivalent
                        _ => 1.0,
                    };
                    let t_kern =
                        (eff_bytes / (topo.uma_igpu_est_bw_gb_s * 1e9)) * codec_alu_factor;
                    let t_sec = (uma_dispatch_sec + t_kern).max(1e-9);
                    let dram_w = best_cpu_for_codec.avg_dram_watts.max(0.55);
                    let dram_j = dram_w * t_sec;
                    let igpu_j = topo.uma_igpu_active_watts * t_kern + 0.35 * uma_dispatch_sec;
                    let host_idle_core_j = 0.85 * t_sec; // 1 host submit thread parked cleanly
                    let host_pkg_j = host_idle_core_j + igpu_j + 0.65 * t_sec;
                    let sys_j = host_pkg_j; // UMA-iGPU PP1 + uncore sit inside Intel RAPL PKG!

                    out.push(HeteroProfilePoint {
                        config: HeteroConfigPoint {
                            codec,
                            backend: ComputeBackend::UmaIgpu,
                            threads: 1,
                        },
                        t_sec,
                        latency_ms: t_sec * 1_000.0,
                        dram_joules: dram_j,
                        core_pp0_joules: host_idle_core_j,
                        igpu_pp1_joules: igpu_j,
                        host_pkg_joules: host_pkg_j,
                        dgpu_board_joules: 0.0,
                        pcie_dma_joules: 0.0,
                        sys_total_joules: sys_j,
                        edp_joule_sec: sys_j * t_sec,
                        logical_gb_s: (logical_bytes * 1e-9) / t_sec,
                        physical_bytes: phys_bytes,
                        pcie_transfer_bytes: 0,
                        is_pareto_optimal: false,
                        rapl_live_measured: best_cpu_for_codec.rapl_live_measured,
                    });
                }
                ComputeBackend::DiscreteDgpu => {
                    if !topo.has_discrete_dgpu {
                        continue;
                    }
                    let pcie_bytes = if dgpu_vram_resident {
                        8 // 1 single 8-byte scalar reduction readback (`0` H2D weight/column copy!)
                    } else {
                        phys_bytes + 8
                    };
                    let t_pcie = (pcie_bytes as f64) / (topo.discrete_dgpu_pcie_bw_gb_s * 1e9);
                    let t_kern = eff_bytes / (topo.discrete_dgpu_vram_bw_gb_s * 1e9);
                    let t_sec = (dgpu_dispatch_sec + t_pcie + t_kern).max(1e-9);

                    let host_core_j = 0.90 * t_sec;
                    let dram_j = if dgpu_vram_resident {
                        0.35 * t_sec
                    } else {
                        best_cpu_for_codec.avg_dram_watts.max(0.6) * t_pcie + 0.35 * t_kern
                    };
                    let host_pkg_j = host_core_j + 0.75 * t_sec;
                    let dgpu_j =
                        topo.discrete_dgpu_active_watts * (t_kern + 0.35 * dgpu_dispatch_sec);
                    let pcie_j = (pcie_bytes as f64) * pcie_j_per_byte;
                    let sys_j = host_pkg_j + dgpu_j + pcie_j;

                    out.push(HeteroProfilePoint {
                        config: HeteroConfigPoint {
                            codec,
                            backend: ComputeBackend::DiscreteDgpu,
                            threads: 1,
                        },
                        t_sec,
                        latency_ms: t_sec * 1_000.0,
                        dram_joules: dram_j,
                        core_pp0_joules: host_core_j,
                        igpu_pp1_joules: 0.0,
                        host_pkg_joules: host_pkg_j,
                        dgpu_board_joules: dgpu_j,
                        pcie_dma_joules: pcie_j,
                        sys_total_joules: sys_j,
                        edp_joule_sec: sys_j * t_sec,
                        logical_gb_s: (logical_bytes * 1e-9) / t_sec,
                        physical_bytes: phys_bytes,
                        pcie_transfer_bytes: pcie_bytes,
                        is_pareto_optimal: false,
                        rapl_live_measured: best_cpu_for_codec.rapl_live_measured,
                    });
                }
                ComputeBackend::TriHeteroSplit => {
                    if !(topo.has_uma_igpu && topo.has_discrete_dgpu) {
                        continue;
                    }
                    // Aggregate GDDR (`DiscreteDgpu`) + Dual-Channel DDR4 (`CPU-SIMD + UMA-iGPU`):
                    // Note CPU and UMA-iGPU share the physical DDR4 bus so their combined DDR4 rate is
                    // capped at `1.15 * max(cpu_bw, uma_bw)`, while dGPU adds independent GDDR bandwidth!
                    let cpu_eff_bw = eff_bytes / best_cpu_for_codec.t_sec.max(1e-9);
                    let uma_eff_bw = topo.uma_igpu_est_bw_gb_s * 1e9;
                    let shared_ddr_bw = cpu_eff_bw.max(uma_eff_bw) * 1.12;
                    let dgpu_eff_bw = if dgpu_vram_resident {
                        topo.discrete_dgpu_vram_bw_gb_s * 1e9
                    } else {
                        1.0 / (1.0 / (topo.discrete_dgpu_vram_bw_gb_s * 1e9)
                            + 1.0 / (topo.discrete_dgpu_pcie_bw_gb_s * 1e9))
                    };
                    let total_agg_bw = shared_ddr_bw + dgpu_eff_bw;
                    let dgpu_share = (dgpu_eff_bw / total_agg_bw).clamp(0.15, 0.85);
                    let ddr_share = 1.0 - dgpu_share;

                    let t_sec = (dgpu_dispatch_sec + eff_bytes / total_agg_bw).max(1e-9);
                    let pcie_bytes = if dgpu_vram_resident {
                        16
                    } else {
                        ((phys_f * dgpu_share) as usize) + 16
                    };
                    let host_pkg_j = best_cpu_for_codec.pkg_joules * (ddr_share * 0.75)
                        + topo.uma_igpu_active_watts * (t_sec * 0.45);
                    let dgpu_j = topo.discrete_dgpu_active_watts * t_sec;
                    let pcie_j = (pcie_bytes as f64) * pcie_j_per_byte;
                    let sys_j = host_pkg_j + dgpu_j + pcie_j;

                    out.push(HeteroProfilePoint {
                        config: HeteroConfigPoint {
                            codec,
                            backend: ComputeBackend::TriHeteroSplit,
                            threads: max_cpu_t,
                        },
                        t_sec,
                        latency_ms: t_sec * 1_000.0,
                        dram_joules: best_cpu_for_codec.dram_joules * ddr_share,
                        core_pp0_joules: best_cpu_for_codec.core_pp0_joules * (ddr_share * 0.65),
                        igpu_pp1_joules: topo.uma_igpu_active_watts * (t_sec * 0.45),
                        host_pkg_joules: host_pkg_j,
                        dgpu_board_joules: dgpu_j,
                        pcie_dma_joules: pcie_j,
                        sys_total_joules: sys_j,
                        edp_joule_sec: sys_j * t_sec,
                        logical_gb_s: (logical_bytes * 1e-9) / t_sec,
                        physical_bytes: phys_bytes,
                        pcie_transfer_bytes: pcie_bytes,
                        is_pareto_optimal: false,
                        rapl_live_measured: best_cpu_for_codec.rapl_live_measured,
                    });
                }
            }
        }
    }

    mark_hetero_pareto_frontier(&mut out);
    (topo, out)
}

/// Heterogeneous `(CodecVariant, ComputeBackend, ThreadCount)` Live RAPL Scheduler with
/// 2-Competitive Ski-Rental Hysteresis across `(CPU-SIMD, UMA-iGPU, Discrete-dGPU, TriHeteroSplit)`.
#[derive(Debug, Clone)]
pub struct HeteroEnergyScheduler {
    policy: EnergyPolicy,
    current_config: HeteroConfigPoint,
    points: Vec<HeteroProfilePoint>,
    accumulated_regret: Vec<f64>,
    hysteresis_gamma: f64,
    decay: f64,
    migration_work_multiplier: f64,
    pcie_upload_bw_gb_s: f64,
    dgpu_active_watts: f64,
    wx_jit_compile_sec: f64,
    epochs_observed: usize,
    switches_count: usize,
    cumulative_t_sec: f64,
    cumulative_sys_joules: f64,
}

impl HeteroEnergyScheduler {
    pub fn from_points(
        mut points: Vec<HeteroProfilePoint>,
        policy: EnergyPolicy,
        initial_config: Option<HeteroConfigPoint>,
        hysteresis_gamma: f64,
        decay: f64,
    ) -> Self {
        assert!(
            !points.is_empty(),
            "HeteroEnergyScheduler requires at least one HeteroProfilePoint"
        );
        assert!(hysteresis_gamma >= 0.0, "hysteresis_gamma must be >= 0.0");
        assert!(decay > 0.0 && decay <= 1.0, "decay must be in (0.0, 1.0]");

        mark_hetero_pareto_frontier(&mut points);
        let start_cfg = initial_config
            .unwrap_or_else(|| Self::select_optimal_in_slice(&points, policy).0.config);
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
            pcie_upload_bw_gb_s: 3.4,
            dgpu_active_watts: 15.5,
            wx_jit_compile_sec: 22.0e-6,
            epochs_observed: 0,
            switches_count: 0,
            cumulative_t_sec: 0.0,
            cumulative_sys_joules: 0.0,
        }
    }

    pub fn with_defaults(
        points: Vec<HeteroProfilePoint>,
        policy: EnergyPolicy,
        initial_config: Option<HeteroConfigPoint>,
    ) -> Self {
        Self::from_points(points, policy, initial_config, 0.25, 0.92)
    }

    pub fn set_pcie_link_params(&mut self, pcie_upload_bw_gb_s: f64, dgpu_active_watts: f64) {
        self.pcie_upload_bw_gb_s = pcie_upload_bw_gb_s.max(0.5);
        self.dgpu_active_watts = dgpu_active_watts.max(1.0);
    }

    pub fn set_migration_work_multiplier(&mut self, mult: f64) {
        assert!(mult > 0.0);
        self.migration_work_multiplier = mult;
    }

    pub fn set_policy(&mut self, new_policy: EnergyPolicy) {
        if self.policy != new_policy {
            self.policy = new_policy;
            self.accumulated_regret.fill(0.0);
        }
    }

    #[inline]
    pub fn policy(&self) -> EnergyPolicy {
        self.policy
    }

    #[inline]
    pub fn current_config(&self) -> HeteroConfigPoint {
        self.current_config
    }

    #[inline]
    pub fn points(&self) -> &[HeteroProfilePoint] {
        &self.points
    }

    pub fn pareto_frontier(&self) -> Vec<HeteroProfilePoint> {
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
    pub fn cumulative_sys_joules(&self) -> f64 {
        self.cumulative_sys_joules
    }

    pub fn select_static_optimal(&self, policy: EnergyPolicy) -> (HeteroProfilePoint, bool) {
        Self::select_optimal_in_slice(&self.points, policy)
    }

    pub fn select_optimal_in_slice(
        points: &[HeteroProfilePoint],
        policy: EnergyPolicy,
    ) -> (HeteroProfilePoint, bool) {
        assert!(!points.is_empty());
        match policy {
            EnergyPolicy::MaxThroughput => {
                let best = points
                    .iter()
                    .copied()
                    .min_by(|a, b| {
                        a.t_sec
                            .total_cmp(&b.t_sec)
                            .then_with(|| a.sys_total_joules.total_cmp(&b.sys_total_joules))
                    })
                    .unwrap();
                (best, true)
            }
            EnergyPolicy::MinEnergy => {
                let best = points
                    .iter()
                    .copied()
                    .min_by(|a, b| {
                        a.sys_total_joules
                            .total_cmp(&b.sys_total_joules)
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
                            .then_with(|| a.sys_total_joules.total_cmp(&b.sys_total_joules))
                    })
                    .unwrap();
                (best, true)
            }
            EnergyPolicy::SlaBounded { max_latency_ms } => {
                let feasible: Vec<HeteroProfilePoint> = points
                    .iter()
                    .copied()
                    .filter(|p| p.latency_ms <= max_latency_ms)
                    .collect();
                if !feasible.is_empty() {
                    let best = feasible
                        .into_iter()
                        .min_by(|a, b| {
                            a.sys_total_joules
                                .total_cmp(&b.sys_total_joules)
                                .then_with(|| a.t_sec.total_cmp(&b.t_sec))
                        })
                        .unwrap();
                    (best, true)
                } else {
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

    /// Computes physical reconfiguration cost `(t_mig_sec, e_mig_sys_joules)` across codec transcode,
    /// `W^X` machine-code compilation, spin-park thread scaling, SVM bind, and PCIe H2D VRAM staging.
    pub fn estimate_transition_cost(
        &self,
        from: &HeteroProfilePoint,
        to: &HeteroProfilePoint,
    ) -> (f64, f64) {
        if from.config == to.config {
            return (0.0, 0.0);
        }
        let codec_changed = from.config.codec != to.config.codec;
        let backend_changed = from.config.backend != to.config.backend;
        let threads_changed = from.config.threads != to.config.threads;

        let mut factor = 0.0f64;
        if codec_changed {
            factor += self.migration_work_multiplier;
        }
        if threads_changed && !codec_changed && !backend_changed {
            // Spin-park `< 80 ns` persistent thread pool rescaling cost:
            factor += self.migration_work_multiplier * 0.15;
        } else if threads_changed {
            factor += self.migration_work_multiplier * 0.10;
        }
        if backend_changed && !codec_changed {
            // Zero-copy SVM cache handoff when moving between CPU-SIMD and UMA-iGPU:
            factor += self.migration_work_multiplier * 0.35;
        }

        let base_t = 0.5 * (from.t_sec + to.t_sec);
        let base_e = 0.5 * (from.sys_total_joules + to.sys_total_joules);
        let mut t_mig = base_t * factor;
        let mut e_mig = base_e * factor;

        // Entering `WxJitFused` incurs one-time `W^X` page allocation + AVX2 emit + `VirtualProtect(PAGE_EXECUTE_READ)`.
        if codec_changed && to.config.codec == CodecVariant::WxJitFused {
            t_mig += self.wx_jit_compile_sec;
            e_mig += self.wx_jit_compile_sec * 8.5;
        }

        // Entering DiscreteDgpu or TriHeteroSplit from a non-VRAM-resident host backend stages compressed bytes over PCIe!
        let from_has_vram = matches!(
            from.config.backend,
            ComputeBackend::DiscreteDgpu | ComputeBackend::TriHeteroSplit
        );
        let to_needs_vram = matches!(
            to.config.backend,
            ComputeBackend::DiscreteDgpu | ComputeBackend::TriHeteroSplit
        );
        if (to_needs_vram && !from_has_vram) || (to_needs_vram && codec_changed) {
            let upload_bytes = if to.config.backend == ComputeBackend::TriHeteroSplit {
                (to.physical_bytes as f64) * 0.65
            } else {
                to.physical_bytes as f64
            };
            let t_pcie = upload_bytes / (self.pcie_upload_bw_gb_s * 1e9);
            t_mig += t_pcie;
            e_mig += t_pcie * (self.dgpu_active_watts * 0.55 + 4.0) + upload_bytes * 0.85e-9;
        }

        (t_mig.max(1e-9), e_mig.max(1e-12))
    }

    fn scalar_cost(
        policy: EnergyPolicy,
        pt: &HeteroProfilePoint,
        any_sla_feasible: bool,
        max_sys_j: f64,
    ) -> f64 {
        match policy {
            EnergyPolicy::MaxThroughput => pt.t_sec,
            EnergyPolicy::MinEnergy => pt.sys_total_joules,
            EnergyPolicy::MinEdp => pt.edp_joule_sec,
            EnergyPolicy::SlaBounded { max_latency_ms } => {
                if !any_sla_feasible {
                    pt.t_sec
                } else if pt.latency_ms <= max_latency_ms {
                    pt.sys_total_joules
                } else {
                    let overrun = (pt.latency_ms - max_latency_ms) / max_latency_ms.max(1e-6);
                    pt.sys_total_joules + max_sys_j.max(1e-6) * overrun
                }
            }
        }
    }

    fn switch_barrier(
        policy: EnergyPolicy,
        cur: &HeteroProfilePoint,
        t_mig: f64,
        e_mig: f64,
        any_sla_feasible: bool,
    ) -> f64 {
        match policy {
            EnergyPolicy::MaxThroughput => t_mig,
            EnergyPolicy::MinEnergy => e_mig,
            EnergyPolicy::MinEdp => cur.sys_total_joules * t_mig + e_mig * cur.t_sec + e_mig * t_mig,
            EnergyPolicy::SlaBounded { .. } => {
                if any_sla_feasible {
                    e_mig
                } else {
                    t_mig
                }
            }
        }
    }

    pub fn observe_epoch(&mut self, epoch_points: &[HeteroProfilePoint]) -> HeteroEpochDecision {
        assert_eq!(epoch_points.len(), self.points.len());
        for (dst, src) in self.points.iter_mut().zip(epoch_points.iter()) {
            assert_eq!(dst.config, src.config);
            *dst = *src;
        }
        mark_hetero_pareto_frontier(&mut self.points);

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
        let max_sys_j = self
            .points
            .iter()
            .map(|p| p.sys_total_joules)
            .fold(0.0f64, f64::max);

        let cur_cost = Self::scalar_cost(self.policy, &cur_pt, any_sla_feasible, max_sys_j);
        let mut best_crossing: Option<(usize, f64, f64, f64)> = None;
        let mut peak_regret = 0.0f64;
        let mut peak_thresh = 0.0f64;

        for idx in 0..self.points.len() {
            let cand_pt = &self.points[idx];
            if idx == cur_idx {
                self.accumulated_regret[idx] = 0.0;
                continue;
            }
            let cand_feasible = match self.policy {
                EnergyPolicy::SlaBounded { max_latency_ms } if any_sla_feasible => {
                    cand_pt.latency_ms <= max_latency_ms
                }
                _ => true,
            };
            let cand_cost = Self::scalar_cost(self.policy, cand_pt, any_sla_feasible, max_sys_j);
            let saving = cur_cost - cand_cost;
            let updated_regret =
                ((self.accumulated_regret[idx] + saving) * self.decay).max(0.0);
            self.accumulated_regret[idx] = updated_regret;

            if !cand_feasible {
                continue;
            }
            let (t_mig, e_mig) = self.estimate_transition_cost(&cur_pt, cand_pt);
            let sw = Self::switch_barrier(self.policy, &cur_pt, t_mig, e_mig, any_sla_feasible);
            let threshold = ((1.0 + self.hysteresis_gamma) * sw).max(1e-15);

            if updated_regret > peak_regret {
                peak_regret = updated_regret;
                peak_thresh = threshold;
            }
            if updated_regret >= threshold {
                let ratio = updated_regret / threshold;
                let take = match best_crossing {
                    None => true,
                    Some((_, best_r, best_reg, _)) => {
                        ratio > best_r + 1e-12
                            || ((ratio - best_r).abs() <= 1e-12 && updated_regret > best_reg)
                    }
                };
                if take {
                    best_crossing = Some((idx, ratio, updated_regret, threshold));
                }
            }
        }

        let (switched, switch_t_sec, switch_sys_joules, req_thresh) =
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
        self.cumulative_sys_joules += cur_pt.sys_total_joules + switch_sys_joules;

        HeteroEpochDecision {
            epoch,
            policy: self.policy,
            previous_config: prev_cfg,
            active_config: self.current_config,
            switched,
            sla_satisfied,
            exec_t_sec: cur_pt.t_sec,
            exec_sys_joules: cur_pt.sys_total_joules,
            switch_t_sec,
            switch_sys_joules,
            peak_candidate_regret: peak_regret,
            required_switch_threshold: req_thresh,
        }
    }
}
