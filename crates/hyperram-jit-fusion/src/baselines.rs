// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Fair Competitors & Reference Baselines for Fused JIT Operator Evaluation:
//! 1. [`UnfusedMaterializingBaseline`]: Two-pass vectorized selection-vector engine
//!    (Pass 1: AVX2 filter -> `Vec<u32>` selection indices; Pass 2: indexed GroupBy/Sum or Dot).
//! 2. [`InterpretedFusedBaseline`]: Single-pass interpreted bytecode expression & aggregation engine
//!    operating over 1024-tuple L1 vector batches (no `Vec<u32>` heap allocation, paying runtime
//!    operator/bytecode dispatch & L1 mask buffer traffic instead of baked machine-code fusion).
//! 3. Pure scalar ground-truth functions [`scalar_filter_groupby_sum`],
//!    [`scalar_filter_groupby_sum_u32`], and [`scalar_filter_dot_i8`].

use core::arch::x86_64::*;

use crate::dot_jit::FusedDotResult;
use crate::groupby_jit::MAX_GROUPS;

// ============================================================================
// 1. UnfusedMaterializingBaseline (Pass 1 AVX2 -> Vec<u32> -> Pass 2 Gather)
// ============================================================================

/// Fair two-pass selection-vector baseline (Pass 1 AVX2 `vpmovmskb` + `tzcnt` materializes
/// `Vec<u32>` selection indices; Pass 2 aggregates over `&[u32]` indices).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnfusedMaterializingBaseline {
    pub lo: u8,
    pub hi: u8,
}

impl UnfusedMaterializingBaseline {
    #[inline]
    pub const fn new(lo: u8, hi: u8) -> Self {
        Self { lo, hi }
    }

    /// Pass 1: Materializes matching row indices (`lo <= filter_u8[i] <= hi`) into a `Vec<u32>`.
    pub fn materialize_selection_indices(&self, filter_u8: &[u8]) -> Vec<u32> {
        if filter_u8.is_empty() || self.lo > self.hi {
            return Vec::new();
        }
        let mut sel = Vec::with_capacity(filter_u8.len() / 4 + 32);
        if std::is_x86_feature_detected!("avx2") {
            unsafe { self.materialize_avx2(filter_u8, &mut sel) };
        } else {
            for (i, &f) in filter_u8.iter().enumerate() {
                if f >= self.lo && f <= self.hi {
                    sel.push(i as u32);
                }
            }
        }
        sel
    }

    #[target_feature(enable = "avx2")]
    unsafe fn materialize_avx2(&self, filter_u8: &[u8], out: &mut Vec<u32>) {
        let n = filter_u8.len();
        let ptr = filter_u8.as_ptr();
        let v_lo = _mm256_set1_epi8(self.lo as i8);
        let v_span = _mm256_set1_epi8((self.hi - self.lo) as i8);
        let mut i = 0usize;

        while i + 32 <= n {
            let vf = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let shifted = _mm256_sub_epi8(vf, v_lo);
            let cmp = _mm256_cmpeq_epi8(_mm256_max_epu8(shifted, v_span), v_span);
            let mut mask = _mm256_movemask_epi8(cmp) as u32;
            let base = i as u32;
            while mask != 0 {
                let lane = mask.trailing_zeros();
                out.push(base + lane);
                mask &= mask - 1;
            }
            i += 32;
        }

        while i < n {
            let f = *ptr.add(i);
            if f >= self.lo && f <= self.hi {
                out.push(i as u32);
            }
            i += 1;
        }
    }

    /// Two-pass `Filter -> Vec<u32> -> GroupBy(counts, sums)` over `val_u16`.
    pub fn execute_groupby_sum(
        &self,
        filter_u8: &[u8],
        group_key_u8: &[u8],
        val_u16: &[u16],
        counts: &mut [u64; MAX_GROUPS],
        sums: &mut [u64; MAX_GROUPS],
    ) -> usize {
        assert_eq!(group_key_u8.len(), filter_u8.len());
        assert_eq!(val_u16.len(), filter_u8.len());
        let sel = self.materialize_selection_indices(filter_u8);
        for &idx in &sel {
            let i = idx as usize;
            let g = (group_key_u8[i] & 63) as usize;
            counts[g] += 1;
            sums[g] += val_u16[i] as u64;
        }
        sel.len()
    }

    /// Two-pass `Filter -> Vec<u32> -> GroupBy(counts, sums)` over `val_u32`.
    pub fn execute_groupby_sum_u32(
        &self,
        filter_u8: &[u8],
        group_key_u8: &[u8],
        val_u32: &[u32],
        counts: &mut [u64; MAX_GROUPS],
        sums: &mut [u64; MAX_GROUPS],
    ) -> usize {
        assert_eq!(group_key_u8.len(), filter_u8.len());
        assert_eq!(val_u32.len(), filter_u8.len());
        let sel = self.materialize_selection_indices(filter_u8);
        for &idx in &sel {
            let i = idx as usize;
            let g = (group_key_u8[i] & 63) as usize;
            counts[g] += 1;
            sums[g] += val_u32[i] as u64;
        }
        sel.len()
    }

    /// Two-pass `Filter -> Vec<u32> -> Dot(x_u8 * w_i8)`.
    pub fn execute_dot_i8(
        &self,
        filter_u8: &[u8],
        x_u8: &[u8],
        w_i8: &[i8],
    ) -> FusedDotResult {
        assert_eq!(x_u8.len(), filter_u8.len());
        assert_eq!(w_i8.len(), filter_u8.len());
        let sel = self.materialize_selection_indices(filter_u8);
        let mut dot = 0i64;
        for &idx in &sel {
            let i = idx as usize;
            dot += (x_u8[i] as i64) * (w_i8[i] as i64);
        }
        FusedDotResult {
            count: sel.len() as u64,
            dot,
        }
    }
}

// ============================================================================
// 2. InterpretedFusedBaseline (1024-Tuple Vectorized Bytecode Interpreter)
// ============================================================================

/// Dynamic filter bytecode instruction evaluated by [`InterpretedFusedBaseline`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterBytecodeOp {
    AlwaysFalse,
    GeU8(u8),
    LeU8(u8),
    EqU8(u8),
}

const INTERP_VEC_SIZE: usize = 1024;

/// Vectorized 1024-tuple L1-batched bytecode interpreter baseline (no heap `Vec<u32>` allocation,
/// but pays per-op bytecode dispatch and intermediate `[u8; 1024]` L1 mask materialization).
#[derive(Clone, Debug)]
pub struct InterpretedFusedBaseline {
    ops: Vec<FilterBytecodeOp>,
}

impl InterpretedFusedBaseline {
    /// Builds an interpreted predicate pipeline for `lo <= filter_u8 <= hi`.
    pub fn from_range(lo: u8, hi: u8) -> Self {
        if lo > hi {
            return Self {
                ops: vec![FilterBytecodeOp::AlwaysFalse],
            };
        }
        let mut ops = Vec::new();
        if lo == hi {
            ops.push(FilterBytecodeOp::EqU8(lo));
        } else {
            if lo > 0 {
                ops.push(FilterBytecodeOp::GeU8(lo));
            }
            if hi < 255 {
                ops.push(FilterBytecodeOp::LeU8(hi));
            }
        }
        Self { ops }
    }

    pub fn from_ops(ops: Vec<FilterBytecodeOp>) -> Self {
        Self { ops }
    }

    #[inline]
    fn eval_chunk_mask(&self, filter_chunk: &[u8], mask_buf: &mut [u8; INTERP_VEC_SIZE]) -> bool {
        let m = filter_chunk.len();
        mask_buf[..m].fill(0xFF);
        for op in &self.ops {
            match *op {
                FilterBytecodeOp::AlwaysFalse => return false,
                FilterBytecodeOp::GeU8(lo) => {
                    for j in 0..m {
                        mask_buf[j] &= if filter_chunk[j] >= lo { 0xFF } else { 0x00 };
                    }
                }
                FilterBytecodeOp::LeU8(hi) => {
                    for j in 0..m {
                        mask_buf[j] &= if filter_chunk[j] <= hi { 0xFF } else { 0x00 };
                    }
                }
                FilterBytecodeOp::EqU8(target) => {
                    for j in 0..m {
                        mask_buf[j] &= if filter_chunk[j] == target { 0xFF } else { 0x00 };
                    }
                }
            }
        }
        true
    }

    /// Single-pass 1024-tuple interpreted `Filter + GroupBy(counts, sums)` over `val_u16`.
    pub fn execute_groupby_sum(
        &self,
        filter_u8: &[u8],
        group_key_u8: &[u8],
        val_u16: &[u16],
        counts: &mut [u64; MAX_GROUPS],
        sums: &mut [u64; MAX_GROUPS],
    ) {
        let n = filter_u8.len();
        assert_eq!(group_key_u8.len(), n);
        assert_eq!(val_u16.len(), n);
        if n == 0 {
            return;
        }

        let mut mask_buf = [0u8; INTERP_VEC_SIZE];
        let mut off = 0usize;
        while off < n {
            let end = (off + INTERP_VEC_SIZE).min(n);
            let m = end - off;
            if self.eval_chunk_mask(&filter_u8[off..end], &mut mask_buf) {
                let g_slice = &group_key_u8[off..end];
                let v_slice = &val_u16[off..end];
                for j in 0..m {
                    if mask_buf[j] != 0 {
                        let g = (g_slice[j] & 63) as usize;
                        counts[g] += 1;
                        sums[g] += v_slice[j] as u64;
                    }
                }
            }
            off = end;
        }
    }

    /// Single-pass 1024-tuple interpreted `Filter + GroupBy(counts, sums)` over `val_u32`.
    pub fn execute_groupby_sum_u32(
        &self,
        filter_u8: &[u8],
        group_key_u8: &[u8],
        val_u32: &[u32],
        counts: &mut [u64; MAX_GROUPS],
        sums: &mut [u64; MAX_GROUPS],
    ) {
        let n = filter_u8.len();
        assert_eq!(group_key_u8.len(), n);
        assert_eq!(val_u32.len(), n);
        if n == 0 {
            return;
        }

        let mut mask_buf = [0u8; INTERP_VEC_SIZE];
        let mut off = 0usize;
        while off < n {
            let end = (off + INTERP_VEC_SIZE).min(n);
            let m = end - off;
            if self.eval_chunk_mask(&filter_u8[off..end], &mut mask_buf) {
                let g_slice = &group_key_u8[off..end];
                let v_slice = &val_u32[off..end];
                for j in 0..m {
                    if mask_buf[j] != 0 {
                        let g = (g_slice[j] & 63) as usize;
                        counts[g] += 1;
                        sums[g] += v_slice[j] as u64;
                    }
                }
            }
            off = end;
        }
    }

    /// Single-pass 1024-tuple interpreted `Filter + Dot(x_u8 * w_i8)`.
    pub fn execute_dot_i8(
        &self,
        filter_u8: &[u8],
        x_u8: &[u8],
        w_i8: &[i8],
    ) -> FusedDotResult {
        let n = filter_u8.len();
        assert_eq!(x_u8.len(), n);
        assert_eq!(w_i8.len(), n);
        if n == 0 {
            return FusedDotResult::default();
        }

        let mut mask_buf = [0u8; INTERP_VEC_SIZE];
        let mut count = 0u64;
        let mut dot = 0i64;
        let mut off = 0usize;
        while off < n {
            let end = (off + INTERP_VEC_SIZE).min(n);
            let m = end - off;
            if self.eval_chunk_mask(&filter_u8[off..end], &mut mask_buf) {
                let xs = &x_u8[off..end];
                let ws = &w_i8[off..end];
                for j in 0..m {
                    let keep = (mask_buf[j] & 1) as i64;
                    count += keep as u64;
                    dot += keep * (xs[j] as i64) * (ws[j] as i64);
                }
            }
            off = end;
        }

        FusedDotResult { count, dot }
    }
}

// ============================================================================
// 3. Pure Scalar Ground-Truth Reference Functions
// ============================================================================

pub fn scalar_filter_groupby_sum(
    filter_u8: &[u8],
    group_key_u8: &[u8],
    val_u16: &[u16],
    lo: u8,
    hi: u8,
    counts: &mut [u64; MAX_GROUPS],
    sums: &mut [u64; MAX_GROUPS],
) {
    assert_eq!(filter_u8.len(), group_key_u8.len());
    assert_eq!(filter_u8.len(), val_u16.len());
    if lo > hi {
        return;
    }
    for i in 0..filter_u8.len() {
        let f = filter_u8[i];
        if f >= lo && f <= hi {
            let g = (group_key_u8[i] & 63) as usize;
            counts[g] += 1;
            sums[g] += val_u16[i] as u64;
        }
    }
}

pub fn scalar_filter_groupby_sum_u32(
    filter_u8: &[u8],
    group_key_u8: &[u8],
    val_u32: &[u32],
    lo: u8,
    hi: u8,
    counts: &mut [u64; MAX_GROUPS],
    sums: &mut [u64; MAX_GROUPS],
) {
    assert_eq!(filter_u8.len(), group_key_u8.len());
    assert_eq!(filter_u8.len(), val_u32.len());
    if lo > hi {
        return;
    }
    for i in 0..filter_u8.len() {
        let f = filter_u8[i];
        if f >= lo && f <= hi {
            let g = (group_key_u8[i] & 63) as usize;
            counts[g] += 1;
            sums[g] += val_u32[i] as u64;
        }
    }
}

pub fn scalar_filter_dot_i8(
    filter_u8: &[u8],
    x_u8: &[u8],
    w_i8: &[i8],
    lo: u8,
    hi: u8,
) -> FusedDotResult {
    assert_eq!(filter_u8.len(), x_u8.len());
    assert_eq!(filter_u8.len(), w_i8.len());
    if lo > hi {
        return FusedDotResult::default();
    }
    let mut count = 0u64;
    let mut dot = 0i64;
    for i in 0..filter_u8.len() {
        let f = filter_u8[i];
        if f >= lo && f <= hi {
            count += 1;
            dot += (x_u8[i] as i64) * (w_i8[i] as i64);
        }
    }
    FusedDotResult { count, dot }
}
