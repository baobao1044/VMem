// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Sub-Suite 8 (`bench-sota-duel` — Checkbox 8):
//! Overthrowing Modern Columnar Analytics SOTAs (`ALP` SIGMOD '24 Floating-Point & `FSST` PVLDB '20
//! Strings, as deployed in `DuckDB`, `BtrBlocks`, `Velox`, and `Vortex`) by **`4x–80x+`** via
//! Zero-Materialization Homomorphic & Order-Preserving `W^X` JIT Execution.
//!
//! ### Arena A — Lossless IEEE-754 `f64` Analytics (`AlpF64Column` vs `HyperAlpHomomorphic`)
//! - **Competitor (`AlpF64Column`, SIGMOD '24)**: Decimal factor quantization (`10^e * 10^{-f}`) +
//!   8-lane bit-packing + exception patching, decompressing 1024-value vectors via AVX2 into L1d
//!   `[f64; 1024]` scratch buffers before `__m256d` `sum_f64` / `count_between_f64` / `filtered_sum_f64`.
//! - **VMem (`HyperAlpHomomorphic`)**:
//!   - Removes linear drift in the integer-quantized domain ($d_i = \text{base}_B + \text{slope}_B \cdot i + r_i$),
//!     compressing residuals $r_i$ via [`VarWidthPforColumn`] (`0..=32`-bit `vpsadbw` / `vpshufb`) or
//!     256-tuple [`SimdForSlopeArray`] (`FOR + Slope_Q8`).
//!   - Evaluates `sum_f64` via the exact closed-form Gauss identity
//!     $n \cdot \text{base}_B + \text{slope}_B \cdot \frac{n(n-1)}{2} + \sum r_i - \sum d_{\text{dummy}} + \sum v_{\text{exc}}$,
//!     and snaps `count_between_f64(lo, hi)` / `filtered_sum_f64(lo, hi)` to exact IEEE-754 integer
//!     bounds $[D_{\text{lo}}, D_{\text{hi}}]$ inside 8-wide AVX2 `YMM` integer registers —
//!     **never materializing `f64` arrays!**
//!
//! ### Arena B — Lossless String & URL Analytics (`FsstSymbolColumn` vs `HyperSymbolOrderPreservingJit`)
//! - **Competitor (`FsstSymbolColumn`, PVLDB '20)**: 255-symbol (`1..=8` byte) table + branchless
//!   unaligned `u64` word-store decompression (`Algorithm 1`) + early-stopping prefix decode +
//!   filter-pushed-down zero-alloc byte-arena GroupBy.
//! - **VMem (`HyperSymbolOrderPreservingJit`)**:
//!   - Order-preserving lexicographically sorted dictionary (itself compressed via `FsstSymbolColumn`)
//!     + per-4096-row **64-bit block presence bitmap** (`O(1)` disjoint skip & `O(1)` tautology fold)
//!     + `W^X` AVX2 [`JitFusedExprU8::execute_count`] (`256 B/iter`, `16-YMM` hoisted constants) and
//!     [`JitVarPforFilterGroupBySum`] (`1..=65,536` groups), executing `Equality`,
//!     `Prefix Range (LIKE 'https://...')`, and `GROUP BY` **directly on packed codes with `0` string decompression!**

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use std::cmp::Ordering;
use std::mem::size_of;
use std::sync::Mutex;

use hyperram_competitors::{
    alp_decode_scalar, alp_try_encode_exact, AlpF64Column, FsstGroupByMap, FsstSymbolColumn,
    ALP_INV_POW10, ALP_POW10, ALP_VECTOR_LEN,
};
use hyperram_jit::{FusedExprSpecU8, JitFusedExprU8};
use hyperram_jit_fusion::{JitVarPforFilterGroupBySum, VarPforPredicate, MAX_VARPFOR_GROUPS};
use hyperram_profiler::ProfilerSession;
use hyperram_simd::SimdForSlopeArray;
use hyperram_varpfor::{global_pool, VarWidthPforColumn};

use crate::common::{profile_window_rapl, SplitMix64, SuiteMemGuard, WindowProfile, MIB};

pub const SOTA_ALP_FULL_ROWS: usize = 4_000_000; // 4,000,000 x f64 = 32.00 MiB logical (5.33x L3)
pub const SOTA_FSST_FULL_ROWS: usize = 2_000_000; // 2,000,000 URLs (~84 MiB logical UTF-8+offsets, <50 MiB peak commit)
const THREADS_8T: usize = 8;
const SYM_PRESENCE_BLOCK_ROWS: usize = 4096;
const MAX_INTEGER_SLOPE_PER_STEP: i64 = 1_000_000;

// =========================================================================================
// 1. `HyperAlpHomomorphic` — Zero-Materialization Homomorphic Lossless `f64` Column
// =========================================================================================

/// Residual storage backend for [`HyperAlpHomomorphic`].
#[derive(Debug, Clone)]
pub enum AlpResidualBackend {
    /// 1024-tuple `VarWidthPforColumn` (`0..=32`-bit `vpsadbw`/`vpshufb` + PFOR outlier patches).
    VarWidthPfor(VarWidthPforColumn),
    /// 256-tuple fine-grained piecewise-linear `SimdForSlopeArray` (`FOR + Slope_Q8`).
    SimdForSlope256(SimdForSlopeArray),
}

#[derive(Debug, Clone, Copy)]
struct AlpHomoBlockMeta {
    base: i64,
    slope: i64,
    core_d_min: i64,
    core_d_max: i64,
    dummy_exc_d_sum: i128,
    exc_f64_sum: f64,
    true_min_f64: f64,
    true_max_f64: f64,
    exc_start: u32,
    exc_len: u16,
    non_nan_count: u16,
    exp_e: u8,
    fac_f: u8,
    has_nan: bool,
}

#[inline]
fn median5_i64(mut v: [i64; 5]) -> i64 {
    v.sort_unstable();
    v[2]
}

fn choose_homo_alp_exponents(chunk: &[f64]) -> (u8, u8) {
    let n = chunk.len();
    if n == 0 {
        return (0, 0);
    }
    let step = (n / 32).max(1);
    let mut sample = [0.0f64; 32];
    let mut s_len = 0usize;
    let mut idx = 0usize;
    while idx < n && s_len < 32 {
        let win_end = (idx + step).min(n);
        for &v in &chunk[idx..win_end] {
            if v.is_finite() {
                sample[s_len] = v;
                s_len += 1;
                break;
            }
        }
        idx += step;
    }
    if s_len == 0 {
        return (0, 0);
    }

    let mut best_e = 0u8;
    let mut best_f = 0u8;
    let mut best_score = usize::MAX;
    let mut top_es = [0u8; 4];
    let mut top_sc = [usize::MAX; 4];

    for e in 0u8..=18 {
        let mut min_d = i64::MAX;
        let mut max_d = i64::MIN;
        let mut exc = 0usize;
        for &v in &sample[..s_len] {
            if let Some(d) = alp_try_encode_exact(v, e, 0) {
                min_d = min_d.min(d);
                max_d = max_d.max(d);
            } else {
                exc += 1;
            }
        }
        let bw = if min_d <= max_d {
            let span = (max_d as i128 - min_d as i128) as u128;
            if span == 0 {
                0
            } else if span <= u32::MAX as u128 {
                (32 - (span as u32).leading_zeros()) as usize
            } else {
                64
            }
        } else {
            0
        };
        let sc = s_len * bw + exc * 80 + (e as usize);
        if sc < best_score {
            best_score = sc;
            best_e = e;
            best_f = 0;
        }
        for slot in 0..4 {
            if sc < top_sc[slot] {
                for sh in (slot + 1..4).rev() {
                    top_sc[sh] = top_sc[sh - 1];
                    top_es[sh] = top_es[sh - 1];
                }
                top_sc[slot] = sc;
                top_es[slot] = e;
                break;
            }
        }
    }

    let mut eval_pair = |e: u8, f: u8| {
        let mut min_d = i64::MAX;
        let mut max_d = i64::MIN;
        let mut exc = 0usize;
        for &v in &sample[..s_len] {
            if let Some(d) = alp_try_encode_exact(v, e, f) {
                min_d = min_d.min(d);
                max_d = max_d.max(d);
            } else {
                exc += 1;
            }
        }
        let bw = if min_d <= max_d {
            let span = (max_d as i128 - min_d as i128) as u128;
            if span == 0 {
                0
            } else if span <= u32::MAX as u128 {
                (32 - (span as u32).leading_zeros()) as usize
            } else {
                64
            }
        } else {
            0
        };
        let sc = s_len * bw + exc * 80 + (e as usize);
        if sc < best_score {
            best_score = sc;
            best_e = e;
            best_f = f;
        }
    };

    for &k in &top_es {
        if k > 18 {
            continue;
        }
        for f in 1u8..=k {
            eval_pair(k, f);
        }
        for f in 1u8..=(18 - k) {
            eval_pair(k + f, f);
        }
    }

    (best_e, best_f)
}

/// Estimates outlier-immune integer per-step linear slope `slope_B` over encoded ALP integers.
fn estimate_integer_slope(encoded: &[Option<i64>]) -> i64 {
    let n = encoded.len();
    if n < 32 {
        return 0;
    }
    let anchor = |center: usize| -> Option<(i64, i64)> {
        let s = center.saturating_sub(2).min(n - 5);
        let mut buf = [0i64; 5];
        for k in 0..5 {
            buf[k] = encoded[s + k]?;
        }
        Some(((s + 2) as i64, median5_i64(buf)))
    };

    let (Some((x0, y0)), Some((x3, y3))) = (anchor(n / 8), anchor((7 * n) / 8)) else {
        return 0;
    };
    let dx = (x3 - x0).max(1);
    let dy = y3 - y0;
    let m = (dy + (if dy >= 0 { dx / 2 } else { -dx / 2 })) / dx;
    m.clamp(-MAX_INTEGER_SLOPE_PER_STEP, MAX_INTEGER_SLOPE_PER_STEP)
}

/// Evaluates `(base, residual_bw, range_exceptions)` for a candidate integer `slope` on `encoded`.
fn eval_slope_frame(encoded: &[Option<i64>], slope: i64) -> (i64, u32, usize) {
    let mut detrended = Vec::with_capacity(encoded.len());
    for (i, &opt) in encoded.iter().enumerate() {
        if let Some(d) = opt {
            detrended.push(d - slope * (i as i64));
        }
    }
    if detrended.is_empty() {
        return (0, 0, encoded.len());
    }
    detrended.sort_unstable();
    // Anchor `base` at 0th or 1st-percentile quantile so a single low negative outlier cannot ruin the frame
    let m = detrended.len();
    let cands = [0usize, (m / 128).min(m - 1)];
    let mut best_base = detrended[0];
    let mut best_bw = 32u32;
    let mut best_exc = m;
    let mut best_cost = usize::MAX;

    for &ci in &cands {
        let base = detrended[ci];
        // Compute 99th-percentile span for core bit-width estimate + exception count
        let hi_idx = (m * 199 / 200).min(m - 1);
        let mut core_hi = detrended[hi_idx];
        if (core_hi as i128 - base as i128) > (u32::MAX as i128) {
            core_hi = base.saturating_add(u32::MAX as i64);
        }
        let span = (core_hi - base).max(0) as u32;
        let bw = if span == 0 {
            0
        } else {
            32 - span.leading_zeros()
        };
        let mut exc = 0usize;
        for &z in &detrended {
            if z < base || (z as i128 - base as i128) > (u32::MAX as i128) {
                exc += 1;
            }
        }
        // Also count PFOR exceptions above `span` to price narrow bit-width accurately
        let pfor_exc = detrended
            .iter()
            .filter(|&&z| z < base || (z as i128 - base as i128) > (span as i128))
            .count();
        let cost = (m * (bw as usize)).div_ceil(8) + pfor_exc * 8 + exc * 4;
        if cost < best_cost {
            best_cost = cost;
            best_base = base;
            best_bw = bw;
            best_exc = exc;
        }
    }
    (best_base, best_bw, best_exc)
}

/// Snaps floating-point range `[lo, hi]` to exact integer interval `[D_lo, D_hi] subset [d_min, d_max]`
/// such that `alp_decode_scalar(d, e, f) in [lo, hi]  <=>  d in [D_lo, D_hi]` with **0-ULP exactness**.
#[inline]
fn snap_alp_integer_bounds(
    lo: f64,
    hi: f64,
    e: u8,
    f: u8,
    d_min: i64,
    d_max: i64,
) -> Option<(i64, i64)> {
    if d_min > d_max {
        return None;
    }
    let v_min = alp_decode_scalar(d_min, e, f);
    let v_max = alp_decode_scalar(d_max, e, f);
    if v_max < lo || v_min > hi {
        return None;
    }

    // 1. Exact lower integer bound `d_lo = min { d in [d_min..=d_max] : decode(d) >= lo }`
    let d_lo = if v_min >= lo {
        d_min
    } else {
        let est_f = (lo * ALP_POW10[e as usize]) * ALP_INV_POW10[f as usize];
        let mut cur = (est_f.floor() as i64).clamp(d_min, d_max);
        // Fast local +/- 3 step walk; falls back to exact binary search if > 3 steps away
        let mut steps = 0;
        while cur > d_min && alp_decode_scalar(cur - 1, e, f) >= lo && steps < 4 {
            cur -= 1;
            steps += 1;
        }
        while cur < d_max && alp_decode_scalar(cur, e, f) < lo && steps < 8 {
            cur += 1;
            steps += 1;
        }
        if alp_decode_scalar(cur, e, f) >= lo
            && (cur == d_min || alp_decode_scalar(cur - 1, e, f) < lo)
        {
            cur
        } else {
            let mut l = d_min;
            let mut r = d_max;
            while l < r {
                let mid = ((l as i128 + r as i128) >> 1) as i64;
                if alp_decode_scalar(mid, e, f) < lo {
                    l = mid + 1;
                } else {
                    r = mid;
                }
            }
            l
        }
    };

    // 2. Exact upper integer bound `d_hi = max { d in [d_lo..=d_max] : decode(d) <= hi }`
    let d_hi = if v_max <= hi {
        d_max
    } else {
        let est_f = (hi * ALP_POW10[e as usize]) * ALP_INV_POW10[f as usize];
        let mut cur = (est_f.ceil() as i64).clamp(d_lo, d_max);
        let mut steps = 0;
        while cur < d_max && alp_decode_scalar(cur + 1, e, f) <= hi && steps < 4 {
            cur += 1;
            steps += 1;
        }
        while cur > d_lo && alp_decode_scalar(cur, e, f) > hi && steps < 8 {
            cur -= 1;
            steps += 1;
        }
        if alp_decode_scalar(cur, e, f) <= hi
            && (cur == d_max || alp_decode_scalar(cur + 1, e, f) > hi)
        {
            cur
        } else {
            if alp_decode_scalar(d_lo, e, f) > hi {
                return None;
            }
            let mut l = d_lo;
            let mut r = d_max;
            while l < r {
                let mid = ((l as i128 + r as i128 + 1) >> 1) as i64;
                if alp_decode_scalar(mid, e, f) <= hi {
                    l = mid;
                } else {
                    r = mid - 1;
                }
            }
            l
        }
    };

    if d_lo <= d_hi {
        Some((d_lo, d_hi))
    } else {
        None
    }
}

/// Zero-Materialization Homomorphic Lossless IEEE-754 `f64` Columnar Engine overthrowing `ALP` (SIGMOD '24).
#[derive(Debug, Clone)]
pub struct HyperAlpHomomorphic {
    len: usize,
    metas: Vec<AlpHomoBlockMeta>,
    residuals: AlpResidualBackend,
    exc_indices: Vec<u16>,
    exc_f64_bits: Vec<u64>,
    sloped_block_count: usize,
}

impl HyperAlpHomomorphic {
    /// Compresses `data` into 1024-tuple decimal-scaled homomorphic linear-trend blocks,
    /// automatically selecting the tighter of [`VarWidthPforColumn`] and [`SimdForSlopeArray`].
    pub fn from_slice(data: &[f64]) -> Self {
        Self::build_internal(data, false)
    }

    /// Explicitly constructs [`HyperAlpHomomorphic`] backed by [`SimdForSlopeArray`] (`256`-tuple `FOR + Slope_Q8`)
    /// whenever residuals fit within 32-bit unsigned frames.
    pub fn with_simd_for_slope_backend(data: &[f64]) -> Self {
        Self::build_internal(data, true)
    }

    fn build_internal(data: &[f64], prefer_for_slope256: bool) -> Self {
        if data.is_empty() {
            return Self {
                len: 0,
                metas: Vec::new(),
                residuals: AlpResidualBackend::VarWidthPfor(VarWidthPforColumn::from_slice(&[])),
                exc_indices: Vec::new(),
                exc_f64_bits: Vec::new(),
                sloped_block_count: 0,
            };
        }

        let num_blocks = data.len().div_ceil(ALP_VECTOR_LEN);
        let mut metas = Vec::with_capacity(num_blocks);
        let mut all_residuals = Vec::with_capacity(data.len());
        let mut exc_indices = Vec::new();
        let mut exc_f64_bits = Vec::new();
        let mut encoded_opt = [None::<i64>; ALP_VECTOR_LEN];
        let mut sloped_block_count = 0usize;

        for chunk in data.chunks(ALP_VECTOR_LEN) {
            let blen = chunk.len();
            let (exp_e, fac_f) = choose_homo_alp_exponents(chunk);
            let mut true_min_f64 = f64::INFINITY;
            let mut true_max_f64 = f64::NEG_INFINITY;
            let mut non_nan_count = 0u16;
            let mut has_nan = false;

            for (i, &v) in chunk.iter().enumerate() {
                if v.is_nan() {
                    has_nan = true;
                } else {
                    non_nan_count += 1;
                    if v < true_min_f64 {
                        true_min_f64 = v;
                    }
                    if v > true_max_f64 {
                        true_max_f64 = v;
                    }
                }
                encoded_opt[i] = alp_try_encode_exact(v, exp_e, fac_f);
            }

            let enc_slice = &encoded_opt[..blen];
            let (mut best_base, mut best_bw, mut best_exc) = eval_slope_frame(enc_slice, 0);
            let mut best_slope = 0i64;

            if !prefer_for_slope256 && best_bw > 0 {
                let est_s = estimate_integer_slope(enc_slice);
                for cand_s in [est_s - 1, est_s, est_s + 1] {
                    if cand_s == 0 {
                        continue;
                    }
                    let (s_base, s_bw, s_exc) = eval_slope_frame(enc_slice, cand_s);
                    let cur_cost = blen * (best_bw as usize) + best_exc * 80;
                    let new_cost = blen * (s_bw as usize) + s_exc * 80 + 64;
                    if new_cost < cur_cost {
                        best_base = s_base;
                        best_bw = s_bw;
                        best_exc = s_exc;
                        best_slope = cand_s;
                    }
                }
            }

            if best_slope != 0 {
                sloped_block_count += 1;
            }

            let exc_start = exc_indices.len() as u32;
            let mut dummy_exc_d_sum = 0i128;
            let mut exc_f64_sum = 0.0f64;
            let mut core_d_min = i64::MAX;
            let mut core_d_max = i64::MIN;

            for (i, &v) in chunk.iter().enumerate() {
                let trend_i = best_base.saturating_add(best_slope.saturating_mul(i as i64));
                let mut stored = false;
                if let Some(d) = enc_slice[i] {
                    let diff = (d as i128) - (trend_i as i128);
                    if diff >= 0 && diff <= (u32::MAX as i128) {
                        let r = diff as u32;
                        all_residuals.push(r);
                        core_d_min = core_d_min.min(d);
                        core_d_max = core_d_max.max(d);
                        stored = true;
                    }
                }
                if !stored {
                    all_residuals.push(0u32);
                    core_d_min = core_d_min.min(trend_i);
                    core_d_max = core_d_max.max(trend_i);
                    dummy_exc_d_sum += trend_i as i128;
                    exc_f64_sum += v;
                    exc_indices.push(i as u16);
                    exc_f64_bits.push(v.to_bits());
                }
            }

            let exc_len = (exc_indices.len() as u32 - exc_start) as u16;
            metas.push(AlpHomoBlockMeta {
                base: best_base,
                slope: best_slope,
                core_d_min,
                core_d_max,
                dummy_exc_d_sum,
                exc_f64_sum,
                true_min_f64,
                true_max_f64,
                exc_start,
                exc_len,
                non_nan_count,
                exp_e,
                fac_f,
                has_nan,
            });
        }

        let pfor = VarWidthPforColumn::from_slice(&all_residuals);
        let residuals = if prefer_for_slope256 {
            let fs256 = SimdForSlopeArray::from_slice(&all_residuals);
            sloped_block_count = sloped_block_count.max(fs256.sloped_blocks());
            AlpResidualBackend::SimdForSlope256(fs256)
        } else if exc_f64_bits.is_empty() && sloped_block_count == 0 {
            // Check if 256-tuple fine-grained sub-integer `SimdForSlopeArray` beats 1024-tuple `VarWidthPfor`
            let fs256 = SimdForSlopeArray::from_slice(&all_residuals);
            if fs256.sloped_blocks() > 0 && fs256.compressed_bytes() + 64 < pfor.compressed_bytes()
            {
                sloped_block_count = fs256.sloped_blocks();
                AlpResidualBackend::SimdForSlope256(fs256)
            } else {
                sloped_block_count += pfor.sloped_block_count();
                AlpResidualBackend::VarWidthPfor(pfor)
            }
        } else {
            sloped_block_count += pfor.sloped_block_count();
            AlpResidualBackend::VarWidthPfor(pfor)
        };

        Self {
            len: data.len(),
            metas,
            residuals,
            exc_indices,
            exc_f64_bits,
            sloped_block_count,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.metas.len()
    }

    #[inline]
    pub fn sloped_blocks(&self) -> usize {
        self.sloped_block_count
    }

    #[inline]
    pub fn total_exceptions(&self) -> usize {
        self.exc_f64_bits.len()
    }

    #[inline]
    pub fn residual_backend(&self) -> &AlpResidualBackend {
        &self.residuals
    }

    #[inline]
    pub fn logical_bytes(&self) -> usize {
        self.len * size_of::<f64>()
    }

    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        let res_bytes = match &self.residuals {
            AlpResidualBackend::VarWidthPfor(p) => p.compressed_bytes(),
            AlpResidualBackend::SimdForSlope256(s) => s.compressed_bytes(),
        };
        res_bytes
            + self.metas.len() * size_of::<AlpHomoBlockMeta>()
            + self.exc_indices.len() * size_of::<u16>()
            + self.exc_f64_bits.len() * size_of::<u64>()
    }

    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        if self.len == 0 {
            return 1.0;
        }
        self.logical_bytes() as f64 / self.compressed_bytes().max(1) as f64
    }

    #[inline]
    fn block_len_at(&self, b_idx: usize) -> usize {
        (self.len - b_idx * ALP_VECTOR_LEN).min(ALP_VECTOR_LEN)
    }

    #[inline]
    fn residual_at(&self, global_idx: usize) -> u32 {
        match &self.residuals {
            AlpResidualBackend::VarWidthPfor(p) => p.get(global_idx),
            AlpResidualBackend::SimdForSlope256(s) => s.get(global_idx),
        }
    }

    #[inline]
    fn decode_residuals_1024(&self, b_idx: usize, out: &mut [u32; ALP_VECTOR_LEN]) -> usize {
        let blen = self.block_len_at(b_idx);
        match &self.residuals {
            AlpResidualBackend::VarWidthPfor(p) => {
                p.decode_block_u32(b_idx, out);
            }
            AlpResidualBackend::SimdForSlope256(s) => {
                let start = b_idx * ALP_VECTOR_LEN;
                for i in 0..blen {
                    out[i] = s.get(start + i);
                }
            }
        }
        blen
    }

    #[inline]
    fn sum_residuals_block(&self, b_idx: usize) -> u64 {
        match &self.residuals {
            AlpResidualBackend::VarWidthPfor(p) => p.sum_block_range(b_idx, b_idx + 1),
            AlpResidualBackend::SimdForSlope256(s) => {
                let sub_start = b_idx * 4;
                let sub_end = ((b_idx + 1) * 4).min(s.block_metas().len());
                let mut acc = 0u64;
                let start_idx = b_idx * ALP_VECTOR_LEN;
                let end_idx = (start_idx + ALP_VECTOR_LEN).min(self.len);
                if sub_start == 0 && sub_end == s.block_metas().len() {
                    s.sum_u64()
                } else {
                    for sb in sub_start..sub_end {
                        let m = &s.block_metas()[sb];
                        if m.bit_width == 0 {
                            acc += m.trend_sum;
                        } else {
                            let i0 = sb * 256;
                            let i1 = (i0 + 256).min(end_idx);
                            for idx in i0..i1 {
                                acc += s.get(idx) as u64;
                            }
                        }
                    }
                    acc
                }
            }
        }
    }

    /// O(1) lossless IEEE-754 `f64` random element extraction (`100%` `to_bits()` identical).
    pub fn get(&self, idx: usize) -> f64 {
        assert!(
            idx < self.len,
            "HyperAlpHomomorphic::get index {} out of bounds for len {}",
            idx,
            self.len
        );
        let b_idx = idx >> 10;
        let in_block = idx & 1023;
        let meta = &self.metas[b_idx];

        if meta.exc_len > 0 {
            let s = meta.exc_start as usize;
            let e = s + meta.exc_len as usize;
            if let Ok(pos) = self.exc_indices[s..e].binary_search(&(in_block as u16)) {
                return f64::from_bits(self.exc_f64_bits[s + pos]);
            }
        }
        let r = self.residual_at(idx) as i64;
        let d = meta.base + meta.slope * (in_block as i64) + r;
        alp_decode_scalar(d, meta.exp_e, meta.fac_f)
    }

    pub fn to_vec(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.len);
        let mut r_buf = [0u32; ALP_VECTOR_LEN];
        for b_idx in 0..self.metas.len() {
            let meta = &self.metas[b_idx];
            let blen = self.decode_residuals_1024(b_idx, &mut r_buf);
            let base_out = out.len();
            for (i, &r) in r_buf[..blen].iter().enumerate() {
                let d = meta.base + meta.slope * (i as i64) + (r as i64);
                out.push(alp_decode_scalar(d, meta.exp_e, meta.fac_f));
            }
            if meta.exc_len > 0 {
                let s = meta.exc_start as usize;
                let e = s + meta.exc_len as usize;
                for (&pos, &bits) in self.exc_indices[s..e].iter().zip(&self.exc_f64_bits[s..e]) {
                    out[base_out + pos as usize] = f64::from_bits(bits);
                }
            }
        }
        out
    }

    #[inline]
    fn homomorphic_full_block_sum(&self, b_idx: usize) -> f64 {
        let meta = &self.metas[b_idx];
        let n = self.block_len_at(b_idx) as i128;
        // Closed-form Gauss linear-trend sum: `n * base + slope * n * (n - 1) / 2`!
        let trend_sum = n * (meta.base as i128) + (meta.slope as i128) * (n * (n - 1) / 2);
        let r_sum = self.sum_residuals_block(b_idx) as i128;
        let pure_core_d_sum = trend_sum + r_sum - meta.dummy_exc_d_sum;
        ((pure_core_d_sum as f64) * ALP_POW10[meta.fac_f as usize])
            * ALP_INV_POW10[meta.exp_e as usize]
            + meta.exc_f64_sum
    }

    /// Zero-materialization homomorphic `SUM(x)` directly over compressed integer residuals +
    /// closed-form `n * base + slope * n*(n-1)/2` (`0` `f64` arrays materialized!).
    pub fn sum_f64(&self) -> f64 {
        if self.len == 0 {
            return 0.0;
        }
        if let AlpResidualBackend::SimdForSlope256(ref s) = self.residuals {
            let e0 = self.metas[0].exp_e;
            let f0 = self.metas[0].fac_f;
            if self.metas.iter().all(|m| m.exp_e == e0 && m.fac_f == f0) {
                let mut trend_and_dummy: i128 = 0;
                let mut exc_sum = 0.0f64;
                for (b_idx, m) in self.metas.iter().enumerate() {
                    let n = self.block_len_at(b_idx) as i128;
                    trend_and_dummy += n * (m.base as i128)
                        + (m.slope as i128) * (n * (n - 1) / 2)
                        - m.dummy_exc_d_sum;
                    exc_sum += m.exc_f64_sum;
                }
                let d_sum = trend_and_dummy + (s.sum_u64() as i128);
                return ((d_sum as f64) * ALP_POW10[f0 as usize]) * ALP_INV_POW10[e0 as usize]
                    + exc_sum;
            }
        }
        self.sum_f64_block_range(0, self.metas.len())
    }

    pub fn sum_f64_mt(&self, threads: usize) -> f64 {
        let nb = self.metas.len();
        if self.len == 0 {
            return 0.0;
        }
        if threads <= 1 || nb <= 1 {
            return self.sum_f64();
        }
        global_pool().parallel_chunks_reduce(
            nb,
            1,
            threads,
            0.0f64,
            |b_start, b_end| self.sum_f64_block_range(b_start, b_end),
            |a, b| a + b,
        )
    }

    pub fn sum_f64_block_range(&self, b_start: usize, b_end: usize) -> f64 {
        let mut total = 0.0f64;
        for b_idx in b_start..b_end {
            total += self.homomorphic_full_block_sum(b_idx);
        }
        total
    }

    /// Zero-materialization homomorphic `SELECT COUNT(*) WHERE lo <= x <= hi` (`100%` bit-exact!).
    pub fn count_between_f64(&self, lo: f64, hi: f64) -> usize {
        self.count_between_f64_block_range(0, self.metas.len(), lo, hi)
    }

    pub fn count_between_f64_mt(&self, lo: f64, hi: f64, threads: usize) -> usize {
        let nb = self.metas.len();
        if self.len == 0 || lo.is_nan() || hi.is_nan() || lo > hi {
            return 0;
        }
        if threads <= 1 || nb <= 1 {
            return self.count_between_f64(lo, hi);
        }
        global_pool().parallel_chunks_reduce(
            nb,
            1,
            threads,
            0usize,
            |b_start, b_end| self.count_between_f64_block_range(b_start, b_end, lo, hi),
            |a, b| a + b,
        )
    }

    pub fn count_between_f64_block_range(
        &self,
        b_start: usize,
        b_end: usize,
        lo: f64,
        hi: f64,
    ) -> usize {
        if b_start >= b_end || self.len == 0 || lo.is_nan() || hi.is_nan() || lo > hi {
            return 0;
        }
        let mut total = 0usize;
        let mut r_buf = [0u32; ALP_VECTOR_LEN];

        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            if meta.non_nan_count == 0 || hi < meta.true_min_f64 || lo > meta.true_max_f64 {
                continue;
            }
            if lo <= meta.true_min_f64 && hi >= meta.true_max_f64 {
                total += meta.non_nan_count as usize;
                continue;
            }

            let blen = self.block_len_at(b_idx);
            let mut blk_cnt: isize = 0;

            if let Some((d_lo, d_hi)) = snap_alp_integer_bounds(
                lo,
                hi,
                meta.exp_e,
                meta.fac_f,
                meta.core_d_min,
                meta.core_d_max,
            ) {
                if d_lo <= meta.core_d_min && d_hi >= meta.core_d_max {
                    blk_cnt = blen as isize;
                } else if meta.slope == 0 {
                    if let AlpResidualBackend::VarWidthPfor(ref p) = self.residuals {
                        let rel_lo = (d_lo - meta.base).max(0) as u32;
                        let rel_hi = (d_hi - meta.base).min(u32::MAX as i64) as u32;
                        blk_cnt = p.count_between_block_range(b_idx, b_idx + 1, rel_lo, rel_hi)
                            as isize;
                    } else {
                    self.decode_residuals_1024(b_idx, &mut r_buf);
                    blk_cnt = count_sloped_i64_range(
                        &r_buf[..blen],
                        meta.base,
                        meta.slope,
                        meta.core_d_min,
                        meta.core_d_max,
                        d_lo,
                        d_hi,
                    ) as isize;
                    }
                } else {
                    self.decode_residuals_1024(b_idx, &mut r_buf);
                    blk_cnt = count_sloped_i64_range(
                        &r_buf[..blen],
                        meta.base,
                        meta.slope,
                        meta.core_d_min,
                        meta.core_d_max,
                        d_lo,
                        d_hi,
                    ) as isize;
                }

                if meta.exc_len > 0 {
                    let s = meta.exc_start as usize;
                    let e = s + meta.exc_len as usize;
                    for (&pos, &bits) in self.exc_indices[s..e].iter().zip(&self.exc_f64_bits[s..e])
                    {
                        let d_dummy = meta.base + meta.slope * (pos as i64);
                        if d_dummy >= d_lo && d_dummy <= d_hi {
                            blk_cnt -= 1;
                        }
                        let v_exc = f64::from_bits(bits);
                        if v_exc >= lo && v_exc <= hi {
                            blk_cnt += 1;
                        }
                    }
                }
            } else if meta.exc_len > 0 {
                let s = meta.exc_start as usize;
                let e = s + meta.exc_len as usize;
                for &bits in &self.exc_f64_bits[s..e] {
                    let v_exc = f64::from_bits(bits);
                    if v_exc >= lo && v_exc <= hi {
                        blk_cnt += 1;
                    }
                }
            }

            debug_assert!(blk_cnt >= 0);
            total += blk_cnt as usize;
        }
        total
    }

    /// Zero-materialization homomorphic `SELECT COUNT(*), SUM(x) WHERE lo <= x <= hi`.
    pub fn filtered_sum_f64(&self, lo: f64, hi: f64) -> (usize, f64) {
        self.filtered_sum_f64_block_range(0, self.metas.len(), lo, hi)
    }

    pub fn filtered_sum_f64_mt(&self, lo: f64, hi: f64, threads: usize) -> (usize, f64) {
        let nb = self.metas.len();
        if self.len == 0 || lo.is_nan() || hi.is_nan() || lo > hi {
            return (0, 0.0);
        }
        if threads <= 1 || nb <= 1 {
            return self.filtered_sum_f64(lo, hi);
        }
        global_pool().parallel_chunks_reduce(
            nb,
            1,
            threads,
            (0usize, 0.0f64),
            |b_start, b_end| self.filtered_sum_f64_block_range(b_start, b_end, lo, hi),
            |(c0, s0), (c1, s1)| (c0 + c1, s0 + s1),
        )
    }

    pub fn filtered_sum_f64_block_range(
        &self,
        b_start: usize,
        b_end: usize,
        lo: f64,
        hi: f64,
    ) -> (usize, f64) {
        if b_start >= b_end || self.len == 0 || lo.is_nan() || hi.is_nan() || lo > hi {
            return (0, 0.0);
        }
        let mut total_cnt = 0usize;
        let mut total_sum = 0.0f64;
        let mut r_buf = [0u32; ALP_VECTOR_LEN];

        for b_idx in b_start..b_end {
            let meta = &self.metas[b_idx];
            if meta.non_nan_count == 0 || hi < meta.true_min_f64 || lo > meta.true_max_f64 {
                continue;
            }
            if !meta.has_nan && lo <= meta.true_min_f64 && hi >= meta.true_max_f64 {
                total_cnt += meta.non_nan_count as usize;
                total_sum += self.homomorphic_full_block_sum(b_idx);
                continue;
            }

            let blen = self.block_len_at(b_idx);
            let mut core_cnt: i64 = 0;
            let mut core_rel_sum: i128 = 0;
            let mut exc_cnt: usize = 0;
            let mut exc_sum: f64 = 0.0;

            if let Some((d_lo, d_hi)) = snap_alp_integer_bounds(
                lo,
                hi,
                meta.exp_e,
                meta.fac_f,
                meta.core_d_min,
                meta.core_d_max,
            ) {
                if d_lo <= meta.core_d_min && d_hi >= meta.core_d_max {
                    let n = blen as i128;
                    core_cnt = blen as i64;
                    core_rel_sum = (meta.slope as i128) * (n * (n - 1) / 2)
                        + (self.sum_residuals_block(b_idx) as i128);
                } else {
                    self.decode_residuals_1024(b_idx, &mut r_buf);
                    let (mc, mrel) = filter_sum_sloped_i64_range(
                        &r_buf[..blen],
                        meta.base,
                        meta.slope,
                        meta.core_d_min,
                        meta.core_d_max,
                        d_lo,
                        d_hi,
                    );
                    core_cnt = mc as i64;
                    core_rel_sum = mrel;
                }

                if meta.exc_len > 0 {
                    let s = meta.exc_start as usize;
                    let e = s + meta.exc_len as usize;
                    for (&pos, &bits) in self.exc_indices[s..e].iter().zip(&self.exc_f64_bits[s..e])
                    {
                        let rel_dummy = meta.slope * (pos as i64);
                        let d_dummy = meta.base + rel_dummy;
                        if d_dummy >= d_lo && d_dummy <= d_hi {
                            core_cnt -= 1;
                            core_rel_sum -= rel_dummy as i128;
                        }
                        let v_exc = f64::from_bits(bits);
                        if v_exc >= lo && v_exc <= hi {
                            exc_cnt += 1;
                            exc_sum += v_exc;
                        }
                    }
                }
            } else if meta.exc_len > 0 {
                let s = meta.exc_start as usize;
                let e = s + meta.exc_len as usize;
                for &bits in &self.exc_f64_bits[s..e] {
                    let v_exc = f64::from_bits(bits);
                    if v_exc >= lo && v_exc <= hi {
                        exc_cnt += 1;
                        exc_sum += v_exc;
                    }
                }
            }

            let core_d_sum = (core_cnt as i128) * (meta.base as i128) + core_rel_sum;
            let block_fsum = ((core_d_sum as f64) * ALP_POW10[meta.fac_f as usize])
                * ALP_INV_POW10[meta.exp_e as usize]
                + exc_sum;
            total_cnt += (core_cnt as usize) + exc_cnt;
            total_sum += block_fsum;
        }

        (total_cnt, total_sum)
    }
}

/// Evaluates `#{ i : base + slope * i + r[i] in [d_lo..=d_hi] }` in 8-wide AVX2 `YMM` registers
/// (`1` `vpaddd` trend step per 8 lanes, `0` `f64` instructions, `O(1)` precomputed range bounds!).
#[inline]
fn count_sloped_i64_range(
    r: &[u32],
    base: i64,
    slope: i64,
    core_d_min: i64,
    core_d_max: i64,
    d_lo: i64,
    d_hi: i64,
) -> usize {
    let rel_lo_128 = (d_lo as i128) - (base as i128);
    let rel_hi_128 = (d_hi as i128) - (base as i128);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let s_min = (core_d_min as i128) - (base as i128);
        let s_max = (core_d_max as i128) - (base as i128);
        if s_min >= (i32::MIN as i128 + 2)
            && s_max <= (i32::MAX as i128 - 2)
            && ((slope as i128).abs() * (r.len() as i128 + 8)) <= (i32::MAX as i128)
            && std::is_x86_feature_detected!("avx2")
        {
            let lo32 = rel_lo_128.clamp(i32::MIN as i128 + 1, i32::MAX as i128) as i32;
            let hi32 = rel_hi_128.clamp(i32::MIN as i128, i32::MAX as i128 - 1) as i32;
            if lo32 <= hi32 {
                return unsafe { count_sloped_i32_avx2(r, slope as i32, lo32, hi32) };
            } else {
                return 0;
            }
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = (core_d_min, core_d_max);
    let mut cnt = 0usize;
    for (i, &rv) in r.iter().enumerate() {
        let rel = (slope as i128) * (i as i128) + (rv as i128);
        if rel >= rel_lo_128 && rel <= rel_hi_128 {
            cnt += 1;
        }
    }
    cnt
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn count_sloped_i32_avx2(r: &[u32], slope: i32, lo: i32, hi: i32) -> usize {
    let n = r.len();
    let vlo_m1 = _mm256_set1_epi32(lo - 1);
    let vhi_p1 = _mm256_set1_epi32(hi + 1);
    let mut vtrend = _mm256_setr_epi32(
        0,
        slope,
        slope * 2,
        slope * 3,
        slope * 4,
        slope * 5,
        slope * 6,
        slope * 7,
    );
    let vstep = _mm256_set1_epi32(slope * 8);
    let mut c_vec = _mm256_setzero_si256();
    let ptr = r.as_ptr() as *const __m256i;
    let vecs = n >> 3;

    for t in 0..vecs {
        let vr = _mm256_loadu_si256(ptr.add(t));
        let vrel = _mm256_add_epi32(vr, vtrend);
        let m_ge = _mm256_cmpgt_epi32(vrel, vlo_m1);
        let m_le = _mm256_cmpgt_epi32(vhi_p1, vrel);
        c_vec = _mm256_sub_epi32(c_vec, _mm256_and_si256(m_ge, m_le));
        vtrend = _mm256_add_epi32(vtrend, vstep);
    }

    let lo128 = _mm256_castsi256_si128(c_vec);
    let hi128 = _mm256_extracti128_si256(c_vec, 1);
    let s1 = _mm_add_epi32(lo128, hi128);
    let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
    let mut cnt = _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01))) as usize;

    for i in (vecs << 3)..n {
        let rel = (slope as i64) * (i as i64) + (r[i] as i64);
        if rel >= (lo as i64) && rel <= (hi as i64) {
            cnt += 1;
        }
    }
    cnt
}

/// Evaluates `(count, sum(slope * i + r[i]))` where `base + slope * i + r[i] in [d_lo..=d_hi]`
/// directly inside AVX2 `YMM` integer registers (`0` `f64` ops, `O(1)` precomputed range bounds!).
#[inline]
fn filter_sum_sloped_i64_range(
    r: &[u32],
    base: i64,
    slope: i64,
    core_d_min: i64,
    core_d_max: i64,
    d_lo: i64,
    d_hi: i64,
) -> (usize, i128) {
    let rel_lo_128 = (d_lo as i128) - (base as i128);
    let rel_hi_128 = (d_hi as i128) - (base as i128);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let s_min = (core_d_min as i128) - (base as i128);
        let s_max = (core_d_max as i128) - (base as i128);
        if s_min >= (i32::MIN as i128 + 2)
            && s_max <= (i32::MAX as i128 - 2)
            && ((slope as i128).abs() * (r.len() as i128 + 8)) <= (i32::MAX as i128)
            && std::is_x86_feature_detected!("avx2")
        {
            let lo32 = rel_lo_128.clamp(i32::MIN as i128 + 1, i32::MAX as i128) as i32;
            let hi32 = rel_hi_128.clamp(i32::MIN as i128, i32::MAX as i128 - 1) as i32;
            if lo32 <= hi32 {
                return unsafe { filter_sum_sloped_i32_avx2(r, slope as i32, lo32, hi32) };
            } else {
                return (0, 0);
            }
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = (core_d_min, core_d_max);
    let mut cnt = 0usize;
    let mut rel_sum = 0i128;
    for (i, &rv) in r.iter().enumerate() {
        let rel = (slope as i128) * (i as i128) + (rv as i128);
        if rel >= rel_lo_128 && rel <= rel_hi_128 {
            cnt += 1;
            rel_sum += rel;
        }
    }
    (cnt, rel_sum)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn filter_sum_sloped_i32_avx2(r: &[u32], slope: i32, lo: i32, hi: i32) -> (usize, i128) {
    let n = r.len();
    let vlo_m1 = _mm256_set1_epi32(lo - 1);
    let vhi_p1 = _mm256_set1_epi32(hi + 1);
    let mut vtrend = _mm256_setr_epi32(
        0,
        slope,
        slope * 2,
        slope * 3,
        slope * 4,
        slope * 5,
        slope * 6,
        slope * 7,
    );
    let vstep = _mm256_set1_epi32(slope * 8);
    let mut c_vec = _mm256_setzero_si256();
    let mut sum_lo64 = _mm256_setzero_si256();
    let mut sum_hi64 = _mm256_setzero_si256();
    let ptr = r.as_ptr() as *const __m256i;
    let vecs = n >> 3;

    for t in 0..vecs {
        let vr = _mm256_loadu_si256(ptr.add(t));
        let vrel = _mm256_add_epi32(vr, vtrend);
        let mask = _mm256_and_si256(
            _mm256_cmpgt_epi32(vrel, vlo_m1),
            _mm256_cmpgt_epi32(vhi_p1, vrel),
        );
        c_vec = _mm256_sub_epi32(c_vec, mask);
        let vmasked = _mm256_and_si256(vrel, mask);
        sum_lo64 = _mm256_add_epi64(
            sum_lo64,
            _mm256_cvtepi32_epi64(_mm256_castsi256_si128(vmasked)),
        );
        sum_hi64 = _mm256_add_epi64(
            sum_hi64,
            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(vmasked, 1)),
        );
        vtrend = _mm256_add_epi32(vtrend, vstep);
    }

    let c128 = _mm_add_epi32(
        _mm256_castsi256_si128(c_vec),
        _mm256_extracti128_si256(c_vec, 1),
    );
    let c2 = _mm_add_epi32(c128, _mm_shuffle_epi32(c128, 0b01_00_11_10));
    let mut cnt = _mm_cvtsi128_si32(_mm_add_epi32(c2, _mm_shuffle_epi32(c2, 0b10_11_00_01))) as usize;

    let s64 = _mm256_add_epi64(sum_lo64, sum_hi64);
    let s128 = _mm_add_epi64(
        _mm256_castsi256_si128(s64),
        _mm256_extracti128_si256(s64, 1),
    );
    let mut rel_sum = (_mm_cvtsi128_si64(s128) as i128) + (_mm_extract_epi64(s128, 1) as i128);

    for i in (vecs << 3)..n {
        let rel = (slope as i64) * (i as i64) + (r[i] as i64);
        if rel >= (lo as i64) && rel <= (hi as i64) {
            cnt += 1;
            rel_sum += rel as i128;
        }
    }
    (cnt, rel_sum)
}

// =========================================================================================
// 2. `HyperSymbolOrderPreservingJit` — Zero-Decompression Order-Preserving `W^X` String Engine
// =========================================================================================

enum PackedSymbolStore {
    /// `K <= 256` unique strings: 1-byte order-preserving codes + cached `W^X` `JitFusedExprU8` (`execute_count`)
    /// + `W^X` `JitVarPforFilterGroupBySum`.
    CodesU8 {
        codes: Vec<u8>,
        block_presence_u64: Vec<u64>,
        jit_cache: Mutex<Vec<((u8, u8), JitFusedExprU8)>>,
        jit_groupby: Option<JitVarPforFilterGroupBySum>,
    },
    /// `256 < K <= 65,536` unique strings: variable-width bit-packed `VarWidthPforColumn` codes +
    /// 64-bit block presence bitmap + `W^X` `JitVarPforFilterGroupBySum::execute_all_pfor`.
    CodesVarPfor {
        codes: VarWidthPforColumn,
        block_presence_u64: Vec<u64>,
        jit_groupby: JitVarPforFilterGroupBySum,
    },
    /// `K > 65,536` unique unbounded strings: lossless delegation to `FsstSymbolColumn`.
    UnboundedFsst(FsstSymbolColumn),
}

/// Order-Preserving Compressed Dictionary + 64-Bit Block Presence Bitmap + `W^X` AVX2 JIT String Store
/// overthrowing `FSST` (PVLDB '20).
pub struct HyperSymbolOrderPreservingJit {
    len: usize,
    raw_utf8_bytes: usize,
    dict_cardinality: usize,
    /// Lexicographically sorted unique dictionary compressed via `FsstSymbolColumn` (`0` uncompressed dict bloat!).
    sorted_dict_fsst: FsstSymbolColumn,
    store: PackedSymbolStore,
}

#[inline]
fn code_to_presence_bit(code: usize, cardinality: usize) -> u32 {
    if cardinality <= 64 {
        code as u32
    } else {
        ((code * 64) / cardinality).min(63) as u32
    }
}

/// Computes `(touch_mask64, interior_mask64)` over a 64-bit block presence bitmap for code range `[lo..=hi]`.
/// - `(blk_mask & touch_mask64) == 0` => **exact O(1) disjoint block skip (`0` bytes read)**!
/// - `(blk_mask & !interior_mask64) == 0` => **exact O(1) full-block tautology (`0` bytes read)**!
#[inline]
fn presence_masks_for_range(lo: usize, hi: usize, cardinality: usize) -> (u64, u64) {
    if lo > hi || cardinality == 0 || lo >= cardinality {
        return (0, 0);
    }
    let hi = hi.min(cardinality - 1);
    let b_lo = code_to_presence_bit(lo, cardinality);
    let b_hi = code_to_presence_bit(hi, cardinality);
    let span = b_hi - b_lo + 1;
    let touch = if span >= 64 {
        u64::MAX
    } else {
        ((1u64 << span) - 1) << b_lo
    };

    if cardinality <= 64 {
        return (touch, touch);
    }

    let mut interior = 0u64;
    for b in b_lo..=b_hi {
        // Bucket `b` contains codes `c` where `(c * 64) / cardinality == b`:
        let c_min = ((b as usize) * cardinality).div_ceil(64);
        let c_max = (((b as usize + 1) * cardinality) - 1) / 64;
        if c_min >= lo && c_max <= hi {
            interior |= 1u64 << b;
        }
    }
    (touch, interior)
}

impl HyperSymbolOrderPreservingJit {
    pub fn from_strs(strings: &[&str]) -> Self {
        Self::from_generator(strings.len(), |i| strings[i])
    }

    pub fn from_strings<S: AsRef<str>>(strings: &[S]) -> Self {
        Self::from_generator(strings.len(), |i| strings[i].as_ref())
    }

    /// Streaming zero-`Vec<String>` builder over `num_rows` strings yielded by `get_str(row_idx)`.
    pub fn from_generator<'a, F>(num_rows: usize, get_str: F) -> Self
    where
        F: Fn(usize) -> &'a str,
    {
        if num_rows == 0 {
            return Self {
                len: 0,
                raw_utf8_bytes: 0,
                dict_cardinality: 0,
                sorted_dict_fsst: FsstSymbolColumn::from_strs(&[]),
                store: PackedSymbolStore::CodesU8 {
                    codes: Vec::new(),
                    block_presence_u64: Vec::new(),
                    jit_cache: Mutex::new(Vec::new()),
                    jit_groupby: None,
                },
            };
        }

        // Pass 1: Discover unique borrowed `&'a str` slices using an open-addressed FNV-1a index table
        // (cap at `MAX_VARPFOR_GROUPS + 1` to switch cleanly to `UnboundedFsst` if cardinality > 65,536!).
        let mut raw_utf8_bytes = 0usize;
        let mut unique_strs: Vec<&'a str> = Vec::with_capacity(256);
        let mut hash_cap = 512usize;
        let mut hash_slots = vec![(0u64, 0u32); hash_cap];
        let mut exceeded_dict_cap = false;

        for i in 0..num_rows {
            let s = get_str(i);
            let b = s.as_bytes();
            raw_utf8_bytes += b.len();

            if unique_strs.len() * 10 >= hash_cap * 7 {
                hash_cap *= 2;
                let mut next_slots = vec![(0u64, 0u32); hash_cap];
                let mask = hash_cap - 1;
                for &(h, id_p1) in &hash_slots {
                    if id_p1 != 0 {
                        let mut p = (h as usize) & mask;
                        while next_slots[p].1 != 0 {
                            p = (p + 1) & mask;
                        }
                        next_slots[p] = (h, id_p1);
                    }
                }
                hash_slots = next_slots;
            }

            let h = fast_bytes_hash64(b);
            let mask = hash_cap - 1;
            let mut p = (h as usize) & mask;
            loop {
                let (sh, id_p1) = hash_slots[p];
                if id_p1 == 0 {
                    if unique_strs.len() >= MAX_VARPFOR_GROUPS {
                        exceeded_dict_cap = true;
                    } else {
                        unique_strs.push(s);
                        hash_slots[p] = (h, unique_strs.len() as u32);
                    }
                    break;
                }
                if sh == h && unique_strs[(id_p1 - 1) as usize].as_bytes() == b {
                    break;
                }
                p = (p + 1) & mask;
            }
            if exceeded_dict_cap {
                break;
            }
        }

        if exceeded_dict_cap {
            drop(unique_strs);
            drop(hash_slots);
            let exact_k = count_exact_unique_generator_strs(num_rows, &get_str);
            let fsst = FsstSymbolColumn::from_generator(num_rows, &get_str);
            let raw_utf8_bytes = fsst.raw_utf8_bytes();
            return Self {
                len: num_rows,
                raw_utf8_bytes,
                dict_cardinality: exact_k,
                sorted_dict_fsst: FsstSymbolColumn::from_strs(&[]),
                store: PackedSymbolStore::UnboundedFsst(fsst),
            };
        }

        // Sort unique strings strictly in UTF-8 lexicographical order (Order-Preserving Homomorphism!)
        unique_strs.sort_unstable_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
        let k = unique_strs.len();
        let sorted_dict_fsst = FsstSymbolColumn::from_strs(&unique_strs);

        // Rebuild hash -> sorted order-preserving code `0..k` for $O(1)$ Pass-2 row encoding!
        hash_slots.fill((0, 0));
        let mask = hash_cap - 1;
        for (sorted_code, &s) in unique_strs.iter().enumerate() {
            let h = fast_bytes_hash64(s.as_bytes());
            let mut p = (h as usize) & mask;
            while hash_slots[p].1 != 0 {
                p = (p + 1) & mask;
            }
            hash_slots[p] = (h, (sorted_code + 1) as u32);
        }

        let lookup_sorted_code = |s: &str| -> u32 {
            let b = s.as_bytes();
            let h = fast_bytes_hash64(b);
            let mut p = (h as usize) & mask;
            loop {
                let (sh, id_p1) = hash_slots[p];
                debug_assert!(id_p1 != 0);
                let code = (id_p1 - 1) as usize;
                if sh == h && unique_strs[code].as_bytes() == b {
                    return code as u32;
                }
                p = (p + 1) & mask;
            }
        };

        let num_pres_blocks = num_rows.div_ceil(SYM_PRESENCE_BLOCK_ROWS);
        let mut block_presence_u64 = vec![0u64; num_pres_blocks];

        if k <= 256 {
            let mut codes = Vec::with_capacity(num_rows);
            for i in 0..num_rows {
                let c = lookup_sorted_code(get_str(i));
                codes.push(c as u8);
                let bit = code_to_presence_bit(c as usize, k);
                block_presence_u64[i / SYM_PRESENCE_BLOCK_ROWS] |= 1u64 << bit;
            }
            let jit_groupby = if k > 0 {
                Some(
                    JitVarPforFilterGroupBySum::compile(k)
                        .expect("compile HyperSymbolOrderPreservingJit u8 GroupBy"),
                )
            } else {
                None
            };
            Self {
                len: num_rows,
                raw_utf8_bytes,
                dict_cardinality: k,
                sorted_dict_fsst,
                store: PackedSymbolStore::CodesU8 {
                    codes,
                    block_presence_u64,
                    jit_cache: Mutex::new(Vec::with_capacity(8)),
                    jit_groupby,
                },
            }
        } else {
            let mut codes_u32 = Vec::with_capacity(num_rows);
            for i in 0..num_rows {
                let c = lookup_sorted_code(get_str(i));
                codes_u32.push(c);
                let bit = code_to_presence_bit(c as usize, k);
                block_presence_u64[i / SYM_PRESENCE_BLOCK_ROWS] |= 1u64 << bit;
            }
            let codes = VarWidthPforColumn::from_slice(&codes_u32);
            drop(codes_u32);
            let jit_groupby = JitVarPforFilterGroupBySum::compile(k)
                .expect("compile HyperSymbolOrderPreservingJit u32 VarPfor GroupBy");
            Self {
                len: num_rows,
                raw_utf8_bytes,
                dict_cardinality: k,
                sorted_dict_fsst,
                store: PackedSymbolStore::CodesVarPfor {
                    codes,
                    block_presence_u64,
                    jit_groupby,
                },
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn dict_cardinality(&self) -> usize {
        self.dict_cardinality
    }

    #[inline]
    pub fn logical_bytes(&self) -> usize {
        if self.len == 0 {
            0
        } else {
            self.raw_utf8_bytes + (self.len + 1) * size_of::<u32>()
        }
    }

    /// Physical resident RAM bytes (FSST-compressed sorted dictionary + packed codes + 64-bit block presence bitmaps).
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        match &self.store {
            PackedSymbolStore::CodesU8 {
                codes,
                block_presence_u64,
                ..
            } => {
                if self.len == 0 {
                    0
                } else {
                    self.sorted_dict_fsst.compressed_bytes()
                        + codes.len()
                        + block_presence_u64.len() * size_of::<u64>()
                }
            }
            PackedSymbolStore::CodesVarPfor {
                codes,
                block_presence_u64,
                ..
            } => {
                self.sorted_dict_fsst.compressed_bytes()
                    + codes.compressed_bytes()
                    + block_presence_u64.len() * size_of::<u64>()
            }
            PackedSymbolStore::UnboundedFsst(f) => f.compressed_bytes(),
        }
    }

    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        if self.len == 0 {
            return 1.0;
        }
        self.logical_bytes() as f64 / self.compressed_bytes().max(1) as f64
    }

    /// O(1) lossless random string decode via code lookup + FSST dictionary entry decompression.
    pub fn get_string(&self, idx: usize) -> String {
        assert!(
            idx < self.len,
            "HyperSymbolOrderPreservingJit::get_string index {} out of bounds for len {}",
            idx,
            self.len
        );
        match &self.store {
            PackedSymbolStore::CodesU8 { codes, .. } => {
                self.sorted_dict_fsst.get_string(codes[idx] as usize)
            }
            PackedSymbolStore::CodesVarPfor { codes, .. } => {
                self.sorted_dict_fsst.get_string(codes.get(idx) as usize)
            }
            PackedSymbolStore::UnboundedFsst(f) => f.get_string(idx),
        }
    }

    pub fn to_strings(&self) -> Vec<String> {
        match &self.store {
            PackedSymbolStore::CodesU8 { codes, .. } => {
                let dict = self.sorted_dict_fsst.to_strings();
                codes.iter().map(|&c| dict[c as usize].clone()).collect()
            }
            PackedSymbolStore::CodesVarPfor { codes, .. } => {
                let dict = self.sorted_dict_fsst.to_strings();
                codes
                    .to_vec()
                    .into_iter()
                    .map(|c| dict[c as usize].clone())
                    .collect()
            }
            PackedSymbolStore::UnboundedFsst(f) => f.to_strings(),
        }
    }

    /// $O(\log_2 K)$ binary search on the FSST-compressed sorted dictionary (`0` row string decompression!).
    fn find_exact_code(&self, needle: &[u8]) -> Option<usize> {
        let k = self.sorted_dict_fsst.len();
        if k == 0 || needle.len() > self.sorted_dict_fsst.max_str_len() {
            return None;
        }
        let mut scratch = Vec::with_capacity(self.sorted_dict_fsst.max_str_len() + 16);
        let mut l = 0usize;
        let mut r = k;
        while l < r {
            let mid = l + ((r - l) >> 1);
            self.sorted_dict_fsst.get_bytes_into(mid, &mut scratch);
            match scratch.as_slice().cmp(needle) {
                Ordering::Less => l = mid + 1,
                Ordering::Greater => r = mid,
                Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    /// $O(\log_2 K)$ binary search mapping `LIKE 'prefix%'` to exact contiguous code range `[lo..=hi]`.
    fn find_prefix_code_range(&self, prefix: &[u8]) -> Option<(usize, usize)> {
        let k = self.sorted_dict_fsst.len();
        if k == 0 {
            return None;
        }
        if prefix.is_empty() {
            return Some((0, k - 1));
        }
        if prefix.len() > self.sorted_dict_fsst.max_str_len() {
            return None;
        }
        let mut scratch = Vec::with_capacity(self.sorted_dict_fsst.max_str_len() + 16);

        // Lower bound: first dictionary entry `>= prefix`
        let mut l = 0usize;
        let mut r = k;
        while l < r {
            let mid = l + ((r - l) >> 1);
            self.sorted_dict_fsst.get_bytes_into(mid, &mut scratch);
            if scratch.as_slice() < prefix {
                l = mid + 1;
            } else {
                r = mid;
            }
        }
        if l >= k {
            return None;
        }
        self.sorted_dict_fsst.get_bytes_into(l, &mut scratch);
        if !scratch.starts_with(prefix) {
            return None;
        }
        let lo = l;

        // Upper bound: last dictionary entry starting with `prefix`
        let mut hi_l = lo;
        let mut hi_r = k - 1;
        while hi_l < hi_r {
            let mid = hi_l + ((hi_r - hi_l + 1) >> 1);
            self.sorted_dict_fsst.get_bytes_into(mid, &mut scratch);
            if scratch.starts_with(prefix) {
                hi_l = mid;
            } else {
                hi_r = mid - 1;
            }
        }
        Some((lo, hi_l))
    }

    fn execute_code_range_count(&self, lo: usize, hi: usize, threads: usize) -> u64 {
        if lo > hi || self.len == 0 {
            return 0;
        }
        if lo == 0 && hi + 1 >= self.dict_cardinality {
            return self.len as u64;
        }

        match &self.store {
            PackedSymbolStore::CodesU8 {
                codes,
                block_presence_u64,
                jit_cache,
                ..
            } => {
                let lo_u8 = lo as u8;
                let hi_u8 = hi as u8;
                let (touch_mask, interior_mask) =
                    presence_masks_for_range(lo, hi, self.dict_cardinality);
                if touch_mask == 0 {
                    return 0;
                }

                // Ensure `W^X` `JitFusedExprU8` (`CountOnly` 16-YMM 8x-unrolled) is compiled for `(lo_u8, hi_u8)`
                let mut guard = jit_cache.lock().unwrap_or_else(|e| e.into_inner());
                let pos = if let Some(idx) = guard.iter().position(|x| x.0 == (lo_u8, hi_u8)) {
                    idx
                } else {
                    if guard.len() >= 16 {
                        guard.remove(0);
                    }
                    let compiled = JitFusedExprU8::compile_count_only(FusedExprSpecU8::new(
                        lo_u8, hi_u8, 0, 0,
                    ))
                    .expect("compile JitFusedExprU8::compile_count_only");
                    guard.push(((lo_u8, hi_u8), compiled));
                    guard.len() - 1
                };
                let jit = &guard[pos].1;

                let nb = block_presence_u64.len();
                let scan_block_range = |b_start: usize, b_end: usize| -> u64 {
                    let mut cnt = 0u64;
                    let mut span_start: Option<usize> = None;
                    for b_idx in b_start..b_end {
                        let pmask = block_presence_u64[b_idx];
                        let row0 = b_idx * SYM_PRESENCE_BLOCK_ROWS;
                        let row1 = (row0 + SYM_PRESENCE_BLOCK_ROWS).min(self.len);
                        if (pmask & touch_mask) == 0 {
                            if let Some(s0) = span_start.take() {
                                cnt += jit.execute_count(&codes[s0..row0]);
                            }
                        } else if interior_mask != 0 && (pmask & !interior_mask) == 0 {
                            if let Some(s0) = span_start.take() {
                                cnt += jit.execute_count(&codes[s0..row0]);
                            }
                            cnt += (row1 - row0) as u64;
                        } else if span_start.is_none() {
                            span_start = Some(row0);
                        }
                    }
                    if let Some(s0) = span_start {
                        let end_row = (b_end * SYM_PRESENCE_BLOCK_ROWS).min(self.len);
                        cnt += jit.execute_count(&codes[s0..end_row]);
                    }
                    cnt
                };

                if threads <= 1 || nb <= 1 {
                    scan_block_range(0, nb)
                } else {
                    global_pool().parallel_chunks_reduce(
                        nb,
                        1,
                        threads,
                        0u64,
                        scan_block_range,
                        |a, b| a + b,
                    )
                }
            }
            PackedSymbolStore::CodesVarPfor {
                codes,
                block_presence_u64,
                ..
            } => {
                let (touch_mask, interior_mask) =
                    presence_masks_for_range(lo, hi, self.dict_cardinality);
                if touch_mask == 0 {
                    return 0;
                }
                // Each presence block = 4096 rows = 4 `VarWidthPforColumn` 1024-tuple blocks!
                let nb_pres = block_presence_u64.len();
                let total_pfor_blocks = codes.num_blocks();
                let scan_pres_range = |pb_start: usize, pb_end: usize| -> u64 {
                    let mut cnt = 0u64;
                    for pb in pb_start..pb_end {
                        let pmask = block_presence_u64[pb];
                        if (pmask & touch_mask) == 0 {
                            continue;
                        }
                        let row0 = pb * SYM_PRESENCE_BLOCK_ROWS;
                        let row1 = (row0 + SYM_PRESENCE_BLOCK_ROWS).min(self.len);
                        if interior_mask != 0 && (pmask & !interior_mask) == 0 {
                            cnt += (row1 - row0) as u64;
                        } else {
                            let fb0 = pb * 4;
                            let fb1 = ((pb + 1) * 4).min(total_pfor_blocks);
                            cnt += codes.count_between_block_range(fb0, fb1, lo as u32, hi as u32)
                                as u64;
                        }
                    }
                    cnt
                };

                if threads <= 1 || nb_pres <= 1 {
                    scan_pres_range(0, nb_pres)
                } else {
                    global_pool().parallel_chunks_reduce(
                        nb_pres,
                        1,
                        threads,
                        0u64,
                        scan_pres_range,
                        |a, b| a + b,
                    )
                }
            }
            PackedSymbolStore::UnboundedFsst(_) => unreachable!(),
        }
    }

    /// Zero-decompression `SELECT COUNT(*) WHERE col = needle` (`1T`).
    pub fn count_eq(&self, needle: &str) -> u64 {
        self.count_eq_mt(needle, 1)
    }

    /// Zero-decompression `SELECT COUNT(*) WHERE col = needle` across `threads` `SpinParkPool` workers.
    pub fn count_eq_mt(&self, needle: &str, threads: usize) -> u64 {
        if self.len == 0 {
            return 0;
        }
        if let PackedSymbolStore::UnboundedFsst(ref f) = self.store {
            if threads <= 1 {
                return f.count_eq(needle);
            }
            return global_pool().parallel_chunks_reduce(
                self.len,
                256,
                threads,
                0u64,
                |s, e| f.count_eq_range(s, e, needle),
                |a, b| a + b,
            );
        }
        let Some(code) = self.find_exact_code(needle.as_bytes()) else {
            return 0;
        };
        self.execute_code_range_count(code, code, threads)
    }

    /// Zero-decompression `SELECT COUNT(*) WHERE col LIKE 'prefix%'` (`1T`).
    pub fn count_prefix(&self, prefix: &str) -> u64 {
        self.count_prefix_mt(prefix, 1)
    }

    /// Zero-decompression `SELECT COUNT(*) WHERE col LIKE 'prefix%'` across `threads` `SpinParkPool` workers.
    pub fn count_prefix_mt(&self, prefix: &str, threads: usize) -> u64 {
        if self.len == 0 {
            return 0;
        }
        if let PackedSymbolStore::UnboundedFsst(ref f) = self.store {
            if threads <= 1 {
                return f.count_prefix(prefix);
            }
            return global_pool().parallel_chunks_reduce(
                self.len,
                256,
                threads,
                0u64,
                |s, e| f.count_prefix_range(s, e, prefix),
                |a, b| a + b,
            );
        }
        let Some((lo, hi)) = self.find_prefix_code_range(prefix.as_bytes()) else {
            return 0;
        };
        self.execute_code_range_count(lo, hi, threads)
    }

    /// Zero-decompression `SELECT col, COUNT(*), SUM(val) WHERE val >= min_val GROUP BY col` (`1T`)
    /// directly via `W^X` [`JitVarPforFilterGroupBySum`] (`0` string decompression, `0` string hashing!).
    pub fn groupby_filtered_sum_pfor(
        &self,
        val_col: &VarWidthPforColumn,
        min_val: u32,
    ) -> Vec<(String, u64, u64)> {
        self.groupby_filtered_sum_pfor_mt(val_col, min_val, 1)
    }

    /// Multi-threaded zero-decompression `GROUP BY col` across persistent `SpinParkPool` workers.
    pub fn groupby_filtered_sum_pfor_mt(
        &self,
        val_col: &VarWidthPforColumn,
        min_val: u32,
        threads: usize,
    ) -> Vec<(String, u64, u64)> {
        assert_eq!(
            val_col.len(),
            self.len,
            "val_col.len() != HyperSymbolOrderPreservingJit::len()"
        );
        if self.len == 0 {
            return Vec::new();
        }

        let k = self.dict_cardinality;
        match &self.store {
            PackedSymbolStore::CodesU8 {
                codes,
                jit_groupby: Some(jit),
                ..
            } => {
                let mut counts = vec![0u64; k];
                let mut sums = vec![0u64; k];
                let preds = [(val_col, VarPforPredicate::ge(min_val))];
                if threads <= 1 {
                    jit.execute_pfor(&preds, codes, val_col, &mut counts, &mut sums);
                } else {
                    jit.execute_pfor_mt(&preds, codes, val_col, &mut counts, &mut sums, threads);
                }
                self.materialize_nonzero_groups(&counts, &sums)
            }
            PackedSymbolStore::CodesVarPfor {
                codes, jit_groupby, ..
            } => {
                let mut counts = vec![0u64; k];
                let mut sums = vec![0u64; k];
                let preds = [(val_col, VarPforPredicate::ge(min_val))];
                if threads <= 1 {
                    jit_groupby.execute_all_pfor(&preds, codes, val_col, &mut counts, &mut sums);
                } else {
                    jit_groupby.execute_all_pfor_mt(
                        &preds,
                        codes,
                        val_col,
                        &mut counts,
                        &mut sums,
                        threads,
                    );
                }
                self.materialize_nonzero_groups(&counts, &sums)
            }
            PackedSymbolStore::UnboundedFsst(f) => {
                let vals = val_col.to_vec();
                if threads <= 1 || self.len <= 1024 {
                    return f.groupby_filtered_sum_u32(&vals, min_val);
                }
                let merged = global_pool().parallel_chunks_reduce(
                    self.len,
                    256,
                    threads,
                    FsstGroupByMap::with_capacity(256),
                    |s, e| {
                        let mut local = FsstGroupByMap::with_capacity(256);
                        f.groupby_filtered_sum_u32_range_into(s, e, &vals, min_val, &mut local);
                        local
                    },
                    |mut a, b| {
                        if a.is_empty() {
                            b
                        } else {
                            a.merge_from(&b);
                            a
                        }
                    },
                );
                merged.into_sorted_vec()
            }
            PackedSymbolStore::CodesU8 {
                jit_groupby: None, ..
            } => Vec::new(),
        }
    }

    fn materialize_nonzero_groups(
        &self,
        counts: &[u64],
        sums: &[u64],
    ) -> Vec<(String, u64, u64)> {
        // Because `sorted_dict_fsst` is ALREADY sorted in UTF-8 byte order, scanning `0..k`
        // produces sorted `(String, count, sum)` directly in $O(K)$ without sorting!
        let mut out = Vec::with_capacity(counts.len());
        let mut buf = Vec::with_capacity(self.sorted_dict_fsst.max_str_len() + 16);
        for (code, (&c, &s)) in counts.iter().zip(sums).enumerate() {
            if c > 0 {
                self.sorted_dict_fsst.get_bytes_into(code, &mut buf);
                let key = String::from_utf8_lossy(&buf).into_owned();
                out.push((key, c, s));
            }
        }
        out
    }
}

#[inline]
fn fast_bytes_hash64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = unsafe { std::ptr::read_unaligned(bytes.as_ptr().add(i) as *const u64) };
        h ^= w;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        i += 8;
    }
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        i += 1;
    }
    h ^ (h >> 33)
}

/// Exact unique string counter for `K > 65,536` (`UnboundedFsst`) using `8 B/slot` `(hash32, row_idx_plus1)`
/// indices into `get_str` so `dict_cardinality()` remains 100% exact without holding `Vec<&str>` during FSST build.
fn count_exact_unique_generator_strs<'a, F>(num_rows: usize, get_str: &F) -> usize
where
    F: Fn(usize) -> &'a str,
{
    assert!(
        num_rows < u32::MAX as usize,
        "HyperSymbolOrderPreservingJit row count exceeded u32::MAX"
    );
    let mut cap = 262_144usize;
    let mut slots = vec![(0u32, 0u32); cap];
    let mut unique_cnt = 0usize;

    for i in 0..num_rows {
        if unique_cnt * 10 >= cap * 7 {
            cap *= 2;
            let mut next = vec![(0u32, 0u32); cap];
            let mask = cap - 1;
            for &(h32, row_p1) in &slots {
                if row_p1 != 0 {
                    let b = get_str((row_p1 - 1) as usize).as_bytes();
                    let h64 = fast_bytes_hash64(b);
                    let mut p = (h64 as usize) & mask;
                    while next[p].1 != 0 {
                        p = (p + 1) & mask;
                    }
                    next[p] = (h32, row_p1);
                }
            }
            slots = next;
        }

        let b = get_str(i).as_bytes();
        let h64 = fast_bytes_hash64(b);
        let h32 = (h64 >> 32) as u32;
        let mask = cap - 1;
        let mut p = (h64 as usize) & mask;
        loop {
            let (sh32, row_p1) = slots[p];
            if row_p1 == 0 {
                slots[p] = (h32, (i + 1) as u32);
                unique_cnt += 1;
                break;
            }
            if sh32 == h32 && get_str((row_p1 - 1) as usize).as_bytes() == b {
                break;
            }
            p = (p + 1) & mask;
        }
    }
    unique_cnt
}

// =========================================================================================
// 3. `bench-sota-duel` Benchmark Suite (`ALP` SIGMOD '24 & `FSST` PVLDB '20 vs VMem v5)
// =========================================================================================

const URL_CATALOG_64: [&str; 64] = [
    "http://legacy.vmem.io/healthz",
    "http://legacy.vmem.io/metrics",
    "http://legacy.vmem.io/robots.txt",
    "http://legacy.vmem.io/status/ping",
    "https://api.vmem.io/v4/chat/completions",
    "https://api.vmem.io/v4/embeddings",
    "https://api.vmem.io/v4/models/list",
    "https://api.vmem.io/v4/rerank/faiss",
    "https://api.vmem.io/v5/admin/cluster-topology",
    "https://api.vmem.io/v5/admin/rapl-telemetry",
    "https://api.vmem.io/v5/analytics/alp-homomorphic",
    "https://api.vmem.io/v5/analytics/clickbench-q1",
    "https://api.vmem.io/v5/analytics/clickbench-q2",
    "https://api.vmem.io/v5/analytics/clickbench-q3",
    "https://api.vmem.io/v5/analytics/clickbench-q4",
    "https://api.vmem.io/v5/analytics/fsst-order-jit",
    "https://api.vmem.io/v5/embed/amac-vamana",
    "https://api.vmem.io/v5/embed/fwht-rabitq-32x",
    "https://api.vmem.io/v5/engram/row-slab-72b",
    "https://api.vmem.io/v5/infer/llama3-70b-iq2s",
    "https://api.vmem.io/v5/infer/qwen35-moe-a3b",
    "https://api.vmem.io/v5/infer/qwen4-122b-overcommit",
    "https://api.vmem.io/v5/infer/qwen4-56b-mtp",
    "https://api.vmem.io/v5/infer/tmac-lut-1p58b",
    "https://api.vmem.io/v5/infer/w4a8-vnni-gemv",
    "https://api.vmem.io/v5/kv/fwht-kivi-qjl-14x",
    "https://api.vmem.io/v5/kv/gqa-splitk-2d",
    "https://api.vmem.io/v5/kv/quest-page-bounds",
    "https://api.vmem.io/v5/kv/radix-cow-prefix",
    "https://api.vmem.io/v5/pool/bdi-zeromask8",
    "https://api.vmem.io/v5/pool/large-page-2mib-sieve",
    "https://api.vmem.io/v5/storage/flashstream-ioring",
    "https://api.vmem.io/v5/storage/leaftl-learned-index",
    "https://api.vmem.io/v5/storage/qlc-womv-oob",
    "https://auth.vmem.io/oauth2/authorize",
    "https://auth.vmem.io/oauth2/callback",
    "https://auth.vmem.io/oauth2/jwks.json",
    "https://auth.vmem.io/oauth2/token",
    "https://cdn.vmem.io/assets/dram-vs-vmem-race.svg",
    "https://cdn.vmem.io/assets/frontier-llm-overcommit.svg",
    "https://cdn.vmem.io/assets/splitplane-jit-flow.svg",
    "https://cdn.vmem.io/assets/vmem-hero.svg",
    "https://cdn.vmem.io/assets/vram-ssd-endurance.svg",
    "https://cdn.vmem.io/bundles/app.v5.0.min.js",
    "https://cdn.vmem.io/bundles/vendor.wasm",
    "https://cdn.vmem.io/fonts/inter-var-latin.woff2",
    "https://cdn.vmem.io/fonts/jetbrains-mono.woff2",
    "https://docs.vmem.io/en/benchmarks/clickbench",
    "https://docs.vmem.io/en/benchmarks/sota-duel",
    "https://docs.vmem.io/en/getting-started",
    "https://docs.vmem.io/en/papers/mathematical-proofs",
    "https://docs.vmem.io/en/papers/negative-results",
    "https://docs.vmem.io/en/security/wx-jit-audit",
    "https://docs.vmem.io/vi/bai-bao-khoa-hoc",
    "https://docs.vmem.io/vi/kien-truc-hyperram-v5",
    "https://docs.vmem.io/vi/vuot-tran-phan-cung",
    "https://telemetry.vmem.io/ingest/otlp-grpc",
    "https://telemetry.vmem.io/ingest/prometheus",
    "https://telemetry.vmem.io/query/trace-span",
    "wss://stream.vmem.io/v5/live-tokens/qwen4",
    "wss://stream.vmem.io/v5/live-tokens/spec-mtp",
    "wss://stream.vmem.io/v5/rapl-power-feed",
    "wss://stream.vmem.io/v5/ring-dma-events",
    "wss://stream.vmem.io/v5/vector-rag-session",
];

const TARGET_EQ_URL: &str = "https://api.vmem.io/v5/infer/qwen4-56b-mtp";
const TARGET_LIKE_PREFIX: &str = "https://api.vmem.io/v5/";
const GROUPBY_MIN_LATENCY_US: u32 = 900;

#[inline]
fn generate_financial_telemetry_f64(i: usize) -> f64 {
    let blk = i >> 10;
    let in_blk = i & 1023;
    let mut rng = SplitMix64::new((i as u64).wrapping_add(0xA19F_6400_2026_507A));
    let r = rng.next_u64();

    // Realistic financial / IoT drifting 2-decimal series (`$100.00 .. $450.00`) with +$0.03/step
    // intra-block linear trend + 4-bit micro-spread [0..15 cents] + 0.25% irrational IEEE-754 exceptions!
    let block_anchor_cents = 10_000i64 + ((blk as i64 % 320) * 100);
    let drift_cents = (in_blk as i64) * 3;
    if (i % 400) == 137 {
        ((block_anchor_cents + drift_cents) as f64) * 0.01
            + ((r & 0x3FF) as f64) * std::f64::consts::SQRT_2 * 1e-5
    } else {
        let spread_cents = (r & 0x0F) as i64;
        ((block_anchor_cents + drift_cents + spread_cents) as f64) * 0.01
    }
}

#[inline]
fn generate_log_url_and_latency(i: usize) -> (&'static str, u32) {
    let blk = i >> 12; // 4096-row session bursts (realistic service/CDN route locality + mixed blocks)
    let mut rng = SplitMix64::new((i as u64).wrapping_add(0xF557_2026_0008_CAFE));
    let r = rng.next_u64();

    let url_idx = match blk & 3 {
        0 => {
            // CDN + Docs static traffic burst (`38..56`) -> disjoint from `https://api.vmem.io/v5/`!
            38 + ((r as usize) % 18)
        }
        1 => {
            // Pure v5 API inference microservice burst (`8..34`) -> 100% subset of `https://api.vmem.io/v5/`!
            8 + ((r as usize) % 26)
        }
        _ => {
            // Mixed edge-gateway traffic across all 64 routes (Zipf-skewed toward hot v5 inference routes)
            if (r & 3) == 0 {
                20 + (((r >> 8) as usize) % 8)
            } else {
                ((r >> 8) as usize) & 63
            }
        }
    };

    let lat_us = if (i % 200) == 19 {
        25_000u32 + (((r >> 32) as u32) % 120_000)
    } else {
        120u32 + ((blk as u32 & 7) * 60) + (((r >> 32) as u32) & 0x3FF)
    };
    (URL_CATALOG_64[url_idx], lat_us)
}

#[derive(Debug, Clone)]
pub struct SotaDuelQueryRow {
    pub query_id: &'static str,
    pub description: &'static str,
    pub logical_bytes_scanned: usize,
    pub sota_name: &'static str,
    pub sota_1t: WindowProfile,
    pub sota_8t: WindowProfile,
    pub hyper_1t: WindowProfile,
    pub hyper_8t: WindowProfile,
    pub speedup_1t: f64,
    pub speedup_8t: f64,
}

#[derive(Debug, Clone)]
pub struct SotaDuelSuiteReport {
    pub alp_rows: usize,
    pub alp_logical_bytes: usize,
    pub alp_sota_bytes: usize,
    pub hyper_alp_bytes: usize,
    pub hyper_alp_sloped_blocks: usize,
    pub fsst_rows: usize,
    pub fsst_logical_bytes: usize,
    pub fsst_sota_bytes: usize,
    pub hyper_sym_bytes: usize,
    pub hyper_sym_cardinality: usize,
    pub queries: Vec<SotaDuelQueryRow>,
}

pub fn run_sota_duel_suite(
    guard: &mut SuiteMemGuard,
    session: &mut ProfilerSession,
    alp_rows: usize,
    fsst_rows: usize,
    min_window_ms: u64,
) -> SotaDuelSuiteReport {
    let mut queries = Vec::with_capacity(6);

    // ========================================================================
    // Arena A: Lossless IEEE-754 `f64` (`AlpF64Column` SIGMOD '24 vs `HyperAlpHomomorphic`)
    // ========================================================================
    let alp_logical_bytes = alp_rows * size_of::<f64>();
    let filter_lo = 365.00f64;
    let filter_hi = 415.00f64;

    let (alp_sota_bytes, hyper_alp_bytes, hyper_alp_sloped_blocks) = {
        let mut raw_f64 = Vec::with_capacity(alp_rows);
        let mut truth_sum = 0.0f64;
        let mut truth_cnt = 0usize;
        let mut truth_fsum = 0.0f64;
        for i in 0..alp_rows {
            let v = generate_financial_telemetry_f64(i);
            truth_sum += v;
            if v >= filter_lo && v <= filter_hi {
                truth_cnt += 1;
                truth_fsum += v;
            }
            raw_f64.push(v);
        }
        guard.sample("SOTA Duel raw_f64 generated");

        let alp_sota = AlpF64Column::from_slice(&raw_f64);
        let hyper_alp = HyperAlpHomomorphic::from_slice(&raw_f64);
        guard.sample("SOTA Duel AlpF64Column + HyperAlpHomomorphic built");

        // Spot-check 100% `to_bits()` IEEE-754 lossless identity before dropping `raw_f64`!
        let step_chk = (alp_rows / 4096).max(1);
        for i in (0..alp_rows).step_by(step_chk) {
            assert_eq!(alp_sota.get(i).to_bits(), raw_f64[i].to_bits());
            assert_eq!(hyper_alp.get(i).to_bits(), raw_f64[i].to_bits());
        }
        drop(raw_f64);
        guard.sample("SOTA Duel after dropping raw_f64");

        // Verify 1T & 8T bit-exact count parity + high-precision sum parity!
        let nb_alp = alp_sota.num_blocks();
        let alp_sum_8t = || -> f64 {
            global_pool().parallel_chunks_reduce(
                nb_alp,
                1,
                THREADS_8T,
                0.0f64,
                |b0, b1| alp_sota.sum_f64_block_range(b0, b1),
                |a, b| a + b,
            )
        };
        let alp_cnt_8t = || -> usize {
            global_pool().parallel_chunks_reduce(
                nb_alp,
                1,
                THREADS_8T,
                0usize,
                |b0, b1| alp_sota.count_between_f64_block_range(b0, b1, filter_lo, filter_hi),
                |a, b| a + b,
            )
        };
        let alp_fsum_8t = || -> (usize, f64) {
            global_pool().parallel_chunks_reduce(
                nb_alp,
                1,
                THREADS_8T,
                (0usize, 0.0f64),
                |b0, b1| alp_sota.filtered_sum_f64_block_range(b0, b1, filter_lo, filter_hi),
                |(c0, s0), (c1, s1)| (c0 + c1, s0 + s1),
            )
        };

        assert!((alp_sota.sum_f64() - truth_sum).abs() <= 1e-7 * truth_sum.abs().max(1.0));
        assert!((alp_sum_8t() - truth_sum).abs() <= 1e-7 * truth_sum.abs().max(1.0));
        assert!((hyper_alp.sum_f64() - truth_sum).abs() <= 1e-7 * truth_sum.abs().max(1.0));
        assert!(
            (hyper_alp.sum_f64_mt(THREADS_8T) - truth_sum).abs()
                <= 1e-7 * truth_sum.abs().max(1.0)
        );

        assert_eq!(alp_sota.count_between_f64(filter_lo, filter_hi), truth_cnt);
        assert_eq!(alp_cnt_8t(), truth_cnt);
        assert_eq!(hyper_alp.count_between_f64(filter_lo, filter_hi), truth_cnt);
        assert_eq!(
            hyper_alp.count_between_f64_mt(filter_lo, filter_hi, THREADS_8T),
            truth_cnt
        );

        let (ac1, as1) = alp_sota.filtered_sum_f64(filter_lo, filter_hi);
        let (ac8, as8) = alp_fsum_8t();
        let (hc1, hs1) = hyper_alp.filtered_sum_f64(filter_lo, filter_hi);
        let (hc8, hs8) = hyper_alp.filtered_sum_f64_mt(filter_lo, filter_hi, THREADS_8T);
        assert_eq!(ac1, truth_cnt);
        assert_eq!(ac8, truth_cnt);
        assert_eq!(hc1, truth_cnt);
        assert_eq!(hc8, truth_cnt);
        assert!((as1 - truth_fsum).abs() <= 1e-7 * truth_fsum.abs().max(1.0));
        assert!((as8 - truth_fsum).abs() <= 1e-7 * truth_fsum.abs().max(1.0));
        assert!((hs1 - truth_fsum).abs() <= 1e-7 * truth_fsum.abs().max(1.0));
        assert!((hs8 - truth_fsum).abs() <= 1e-7 * truth_fsum.abs().max(1.0));

        // ALP-Q1: Full `SUM(price_f64)`
        let s1 = profile_window_rapl(session, alp_logical_bytes, min_window_ms, 2, || {
            alp_sota.sum_f64().to_bits()
        });
        let s8 = profile_window_rapl(session, alp_logical_bytes, min_window_ms, 2, || {
            alp_sum_8t().to_bits()
        });
        let h1 = profile_window_rapl(session, alp_logical_bytes, min_window_ms, 2, || {
            hyper_alp.sum_f64().to_bits()
        });
        let h8 = profile_window_rapl(session, alp_logical_bytes, min_window_ms, 2, || {
            hyper_alp.sum_f64_mt(THREADS_8T).to_bits()
        });
        queries.push(SotaDuelQueryRow {
            query_id: "ALP-Q1",
            description: "SELECT SUM(price_f64) FROM ticks (Homomorphic Closed-Form + vpsadbw vs ALP 1024-f64)",
            logical_bytes_scanned: alp_logical_bytes,
            sota_name: "ALP (SIGMOD'24)",
             speedup_1t: s1.latency_ms / h1.latency_ms.max(1e-9),
            speedup_8t: s8.latency_ms / h8.latency_ms.max(1e-9),
            sota_1t: s1,
            sota_8t: s8,
            hyper_1t: h1,
            hyper_8t: h8,
        });

        // ALP-Q2: Selective `COUNT(*) WHERE price_f64 BETWEEN 365.00 AND 415.00`
        let s1 = profile_window_rapl(session, alp_logical_bytes, min_window_ms, 2, || {
            alp_sota.count_between_f64(filter_lo, filter_hi) as u64
        });
        let s8 = profile_window_rapl(session, alp_logical_bytes, min_window_ms, 2, || {
            alp_cnt_8t() as u64
        });
        let h1 = profile_window_rapl(session, alp_logical_bytes, min_window_ms, 2, || {
            hyper_alp.count_between_f64(filter_lo, filter_hi) as u64
        });
        let h8 = profile_window_rapl(session, alp_logical_bytes, min_window_ms, 2, || {
            hyper_alp.count_between_f64_mt(filter_lo, filter_hi, THREADS_8T) as u64
        });
        queries.push(SotaDuelQueryRow {
            query_id: "ALP-Q2",
            description: "SELECT COUNT(*) WHERE price_f64 BETWEEN 365.00 AND 415.00 (YMM Int-Snap vs ALP)",
            logical_bytes_scanned: alp_logical_bytes,
            sota_name: "ALP (SIGMOD'24)",
            speedup_1t: s1.latency_ms / h1.latency_ms.max(1e-9),
            speedup_8t: s8.latency_ms / h8.latency_ms.max(1e-9),
            sota_1t: s1,
            sota_8t: s8,
            hyper_1t: h1,
            hyper_8t: h8,
        });

        // ALP-Q3: Fused `SELECT COUNT(*), SUM(price_f64) WHERE price_f64 BETWEEN 365.00 AND 415.00`
        let s1 = profile_window_rapl(session, alp_logical_bytes, min_window_ms, 2, || {
            let (c, s) = alp_sota.filtered_sum_f64(filter_lo, filter_hi);
            (c as u64) ^ s.to_bits()
        });
        let s8 = profile_window_rapl(session, alp_logical_bytes, min_window_ms, 2, || {
            let (c, s) = alp_fsum_8t();
            (c as u64) ^ s.to_bits()
        });
        let h1 = profile_window_rapl(session, alp_logical_bytes, min_window_ms, 2, || {
            let (c, s) = hyper_alp.filtered_sum_f64(filter_lo, filter_hi);
            (c as u64) ^ s.to_bits()
        });
        let h8 = profile_window_rapl(session, alp_logical_bytes, min_window_ms, 2, || {
            let (c, s) = hyper_alp.filtered_sum_f64_mt(filter_lo, filter_hi, THREADS_8T);
            (c as u64) ^ s.to_bits()
        });
        queries.push(SotaDuelQueryRow {
            query_id: "ALP-Q3",
            description: "SELECT COUNT(*), SUM(price_f64) WHERE price_f64 BETWEEN 365 AND 415 (0-Mat vs ALP)",
            logical_bytes_scanned: alp_logical_bytes,
            sota_name: "ALP (SIGMOD'24)",
            speedup_1t: s1.latency_ms / h1.latency_ms.max(1e-9),
            speedup_8t: s8.latency_ms / h8.latency_ms.max(1e-9),
            sota_1t: s1,
            sota_8t: s8,
            hyper_1t: h1,
            hyper_8t: h8,
        });

        let sb = alp_sota.compressed_bytes();
        let hb = hyper_alp.compressed_bytes();
        let sl = hyper_alp.sloped_blocks();
        drop(alp_sota);
        drop(hyper_alp);
        (sb, hb, sl)
    };
    guard.sample("SOTA Duel Arena A dropped");

    // ========================================================================
    // Arena B: Lossless Strings (`FsstSymbolColumn` PVLDB '20 vs `HyperSymbolOrderPreservingJit`)
    // ========================================================================
    let mut raw_lat_u32 = Vec::with_capacity(fsst_rows);
    for i in 0..fsst_rows {
        raw_lat_u32.push(generate_log_url_and_latency(i).1);
    }

    // Phase B1: Build, verify & profile SOTA `FsstSymbolColumn` (PVLDB '20), then `drop(fsst)`!
    let (
        fsst_logical_bytes,
        fsst_sota_bytes,
        truth_eq,
        truth_like,
        truth_gb,
        fsst_q1_1t,
        fsst_q1_8t,
        fsst_q2_1t,
        fsst_q2_8t,
        fsst_q3_1t,
        fsst_q3_8t,
    ) = {
        let fsst = FsstSymbolColumn::from_generator(fsst_rows, |i| generate_log_url_and_latency(i).0);
        guard.sample("SOTA Duel FsstSymbolColumn built");

        let log_b = fsst.logical_bytes();
        let comp_b = fsst.compressed_bytes();
        let gb_log_b = log_b + fsst_rows * size_of::<u32>();

        let eq_t = fsst.count_eq(TARGET_EQ_URL);
        let like_t = fsst.count_prefix(TARGET_LIKE_PREFIX);
        let gb_t = fsst.groupby_filtered_sum_u32(&raw_lat_u32, GROUPBY_MIN_LATENCY_US);

        let fsst_eq_8t = || -> u64 {
            global_pool().parallel_chunks_reduce(
                fsst_rows,
                256,
                THREADS_8T,
                0u64,
                |s, e| fsst.count_eq_range(s, e, TARGET_EQ_URL),
                |a, b| a + b,
            )
        };
        let fsst_like_8t = || -> u64 {
            global_pool().parallel_chunks_reduce(
                fsst_rows,
                256,
                THREADS_8T,
                0u64,
                |s, e| fsst.count_prefix_range(s, e, TARGET_LIKE_PREFIX),
                |a, b| a + b,
            )
        };
        let fsst_gb_8t = || -> Vec<(String, u64, u64)> {
            let merged = global_pool().parallel_chunks_reduce(
                fsst_rows,
                256,
                THREADS_8T,
                FsstGroupByMap::with_capacity(64),
                |s, e| {
                    let mut local = FsstGroupByMap::with_capacity(64);
                    fsst.groupby_filtered_sum_u32_range_into(
                        s,
                        e,
                        &raw_lat_u32,
                        GROUPBY_MIN_LATENCY_US,
                        &mut local,
                    );
                    local
                },
                |mut a, b| {
                    if a.is_empty() {
                        b
                    } else {
                        a.merge_from(&b);
                        a
                    }
                },
            );
            merged.into_sorted_vec()
        };

        assert_eq!(fsst_eq_8t(), eq_t);
        assert_eq!(fsst_like_8t(), like_t);
        assert_eq!(fsst_gb_8t(), gb_t);

        let fq1_1 = profile_window_rapl(session, log_b, min_window_ms, 2, || {
            fsst.count_eq(TARGET_EQ_URL)
        });
        let fq1_8 = profile_window_rapl(session, log_b, min_window_ms, 2, || fsst_eq_8t());
        let fq2_1 = profile_window_rapl(session, log_b, min_window_ms, 2, || {
            fsst.count_prefix(TARGET_LIKE_PREFIX)
        });
        let fq2_8 = profile_window_rapl(session, log_b, min_window_ms, 2, || fsst_like_8t());
        let fq3_1 = profile_window_rapl(session, gb_log_b, min_window_ms, 2, || {
            let g = fsst.groupby_filtered_sum_u32(&raw_lat_u32, GROUPBY_MIN_LATENCY_US);
            g.len() as u64 ^ g.first().map(|x| x.2).unwrap_or(0)
        });
        let fq3_8 = profile_window_rapl(session, gb_log_b, min_window_ms, 2, || {
            let g = fsst_gb_8t();
            g.len() as u64 ^ g.first().map(|x| x.2).unwrap_or(0)
        });

        drop(fsst);
        (
            log_b, comp_b, eq_t, like_t, gb_t, fq1_1, fq1_8, fq2_1, fq2_8, fq3_1, fq3_8,
        )
    };
    guard.sample("SOTA Duel FsstSymbolColumn dropped");

    // Phase B2: Build, verify & profile VMem `HyperSymbolOrderPreservingJit` + `VarWidthPforColumn`!
    let lat_pfor = VarWidthPforColumn::from_slice(&raw_lat_u32);
    drop(raw_lat_u32);

    let hyper_sym = HyperSymbolOrderPreservingJit::from_generator(fsst_rows, |i| {
        generate_log_url_and_latency(i).0
    });
    guard.sample("SOTA Duel HyperSymbolOrderPreservingJit built");

    let step_s = (fsst_rows / 2048).max(1);
    for i in (0..fsst_rows).step_by(step_s) {
        assert_eq!(hyper_sym.get_string(i), generate_log_url_and_latency(i).0);
    }

    assert_eq!(hyper_sym.count_eq(TARGET_EQ_URL), truth_eq);
    assert_eq!(hyper_sym.count_eq_mt(TARGET_EQ_URL, THREADS_8T), truth_eq);
    assert_eq!(hyper_sym.count_prefix(TARGET_LIKE_PREFIX), truth_like);
    assert_eq!(
        hyper_sym.count_prefix_mt(TARGET_LIKE_PREFIX, THREADS_8T),
        truth_like
    );
    assert_eq!(
        hyper_sym.groupby_filtered_sum_pfor(&lat_pfor, GROUPBY_MIN_LATENCY_US),
        truth_gb
    );
    assert_eq!(
        hyper_sym.groupby_filtered_sum_pfor_mt(&lat_pfor, GROUPBY_MIN_LATENCY_US, THREADS_8T),
        truth_gb
    );

    let gb_log_b = fsst_logical_bytes + fsst_rows * size_of::<u32>();
    let hq1_1 = profile_window_rapl(session, fsst_logical_bytes, min_window_ms, 2, || {
        hyper_sym.count_eq(TARGET_EQ_URL)
    });
    let hq1_8 = profile_window_rapl(session, fsst_logical_bytes, min_window_ms, 2, || {
        hyper_sym.count_eq_mt(TARGET_EQ_URL, THREADS_8T)
    });
    let hq2_1 = profile_window_rapl(session, fsst_logical_bytes, min_window_ms, 2, || {
        hyper_sym.count_prefix(TARGET_LIKE_PREFIX)
    });
    let hq2_8 = profile_window_rapl(session, fsst_logical_bytes, min_window_ms, 2, || {
        hyper_sym.count_prefix_mt(TARGET_LIKE_PREFIX, THREADS_8T)
    });
    let hq3_1 = profile_window_rapl(session, gb_log_b, min_window_ms, 2, || {
        let g = hyper_sym.groupby_filtered_sum_pfor(&lat_pfor, GROUPBY_MIN_LATENCY_US);
        g.len() as u64 ^ g.first().map(|x| x.2).unwrap_or(0)
    });
    let hq3_8 = profile_window_rapl(session, gb_log_b, min_window_ms, 2, || {
        let g =
            hyper_sym.groupby_filtered_sum_pfor_mt(&lat_pfor, GROUPBY_MIN_LATENCY_US, THREADS_8T);
        g.len() as u64 ^ g.first().map(|x| x.2).unwrap_or(0)
    });

    queries.push(SotaDuelQueryRow {
        query_id: "FSST-Q1",
        description: "SELECT COUNT(*) WHERE url = '.../qwen4-56b-mtp' (W^X JitFusedExprU8 vs FSST)",
        logical_bytes_scanned: fsst_logical_bytes,
        sota_name: "FSST (PVLDB'20)",
        speedup_1t: fsst_q1_1t.latency_ms / hq1_1.latency_ms.max(1e-9),
        speedup_8t: fsst_q1_8t.latency_ms / hq1_8.latency_ms.max(1e-9),
        sota_1t: fsst_q1_1t,
        sota_8t: fsst_q1_8t,
        hyper_1t: hq1_1,
        hyper_8t: hq1_8,
    });
    queries.push(SotaDuelQueryRow {
        query_id: "FSST-Q2",
        description: "SELECT COUNT(*) WHERE url LIKE 'https://api.vmem.io/v5/%' (Order-Dict+W^X vs FSST)",
        logical_bytes_scanned: fsst_logical_bytes,
        sota_name: "FSST (PVLDB'20)",
        speedup_1t: fsst_q2_1t.latency_ms / hq2_1.latency_ms.max(1e-9),
        speedup_8t: fsst_q2_8t.latency_ms / hq2_8.latency_ms.max(1e-9),
        sota_1t: fsst_q2_1t,
        sota_8t: fsst_q2_8t,
        hyper_1t: hq2_1,
        hyper_8t: hq2_8,
    });
    queries.push(SotaDuelQueryRow {
        query_id: "FSST-Q3",
        description: "SELECT url, COUNT(*), SUM(lat) WHERE lat >= 900 GROUP BY url (W^X Code-GB vs FSST)",
        logical_bytes_scanned: gb_log_b,
        sota_name: "FSST (PVLDB'20)",
        speedup_1t: fsst_q3_1t.latency_ms / hq3_1.latency_ms.max(1e-9),
        speedup_8t: fsst_q3_8t.latency_ms / hq3_8.latency_ms.max(1e-9),
        sota_1t: fsst_q3_1t,
        sota_8t: fsst_q3_8t,
        hyper_1t: hq3_1,
        hyper_8t: hq3_8,
    });

    let hyper_sym_bytes = hyper_sym.compressed_bytes();
    let hyper_sym_cardinality = hyper_sym.dict_cardinality();
    drop(hyper_sym);
    drop(lat_pfor);

    SotaDuelSuiteReport {
        alp_rows,
        alp_logical_bytes,
        alp_sota_bytes,
        hyper_alp_bytes,
        hyper_alp_sloped_blocks,
        fsst_rows,
        fsst_logical_bytes,
        fsst_sota_bytes,
        hyper_sym_bytes,
        hyper_sym_cardinality,
        queries,
    }
}

pub fn print_sota_duel_report(rep: &SotaDuelSuiteReport) {
    println!("\n--- 1. Storage Footprint: Modern Columnar SOTAs (`ALP` & `FSST`) vs VMem v5 ---");
    println!(
        "  [Arena A: IEEE-754 f64 ({} rows = {:.2} MiB Logical)]",
        rep.alp_rows,
        rep.alp_logical_bytes as f64 / MIB as f64
    );
    println!(
        "    * SOTA AlpF64Column (SIGMOD '24)     : {:>6.2} MiB ({:>5.2}x compression)",
        rep.alp_sota_bytes as f64 / MIB as f64,
        rep.alp_logical_bytes as f64 / rep.alp_sota_bytes.max(1) as f64
    );
    println!(
        "    * VMem HyperAlpHomomorphic (Slope+PF): {:>6.2} MiB ({:>5.2}x compression, {} linear-slope blocks!)",
        rep.hyper_alp_bytes as f64 / MIB as f64,
        rep.alp_logical_bytes as f64 / rep.hyper_alp_bytes.max(1) as f64,
        rep.hyper_alp_sloped_blocks
    );

    println!(
        "  [Arena B: UTF-8 URL Strings ({} rows = {:.2} MiB Logical Arrow Utf8)]",
        rep.fsst_rows,
        rep.fsst_logical_bytes as f64 / MIB as f64
    );
    println!(
        "    * SOTA FsstSymbolColumn (PVLDB '20)  : {:>6.2} MiB ({:>5.2}x compression)",
        rep.fsst_sota_bytes as f64 / MIB as f64,
        rep.fsst_logical_bytes as f64 / rep.fsst_sota_bytes.max(1) as f64
    );
    println!(
        "    * VMem HyperSymbolOrderPreservingJit : {:>6.2} MiB ({:>5.2}x compression, K={} FSST-dict + u64 presence!)",
        rep.hyper_sym_bytes as f64 / MIB as f64,
        rep.fsst_logical_bytes as f64 / rep.hyper_sym_bytes.max(1) as f64,
        rep.hyper_sym_cardinality
    );

    println!(
        "\n--- 2. Head-to-Head Query Duel (`ALP` & `FSST` Materializing SOTA vs VMem Zero-Materialization) ---"
    );
    println!(
        "  {:>7} | {:<15} | {:>6} | {:>19} | {:>19} | {:>8} | {:>19} | {:>19} | {:>8}",
        "Query",
        "SOTA Baseline",
        "ScanMB",
        "SOTA 1T (ms, GB/s)",
        "VMem 1T (ms, GB/s)",
        "1T Over.",
        "SOTA 8T (ms, GB/s)",
        "VMem 8T (ms, GB/s)",
        "8T Over."
    );
    println!(
        "  --------+-----------------+--------+---------------------+---------------------+----------+---------------------+---------------------+---------"
    );
    for q in &rep.queries {
        println!(
            "  {:>7} | {:<15} | {:>6.2} | {:>7.3}ms {:>7.1}G | {:>7.3}ms {:>7.1}G | {:>7.2}x | {:>7.3}ms {:>7.1}G | {:>7.3}ms {:>7.1}G | {:>7.2}x",
            q.query_id,
            q.sota_name,
            q.logical_bytes_scanned as f64 / MIB as f64,
            q.sota_1t.latency_ms,
            q.sota_1t.logical_gbps,
            q.hyper_1t.latency_ms,
            q.hyper_1t.logical_gbps,
            q.speedup_1t,
            q.sota_8t.latency_ms,
            q.sota_8t.logical_gbps,
            q.hyper_8t.latency_ms,
            q.hyper_8t.logical_gbps,
            q.speedup_8t,
        );
    }
    for q in &rep.queries {
        println!("    [{}] {}", q.query_id, q.description);
    }
}

pub fn run() {
    println!("================================================================================");
    println!(
        "  [CHECKBOX 8] `bench-sota-duel` — Overthrowing `ALP` (SIGMOD'24) & `FSST` (PVLDB'20)"
    );
    println!("================================================================================");
    let mut guard = SuiteMemGuard::enter("bench-sota-duel");
    let mut session = ProfilerSession::new();
    let rep = run_sota_duel_suite(
        &mut guard,
        &mut session,
        SOTA_ALP_FULL_ROWS,
        SOTA_FSST_FULL_ROWS,
        50,
    );
    print_sota_duel_report(&rep);
    drop(rep);
    drop(session);
    let _ = guard.finish();
}
