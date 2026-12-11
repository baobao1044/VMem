// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::mem::size_of;

/// A single piecewise-linear segment in `LearnedIndex` covering contiguous IDs
/// `[start_id, start_id + count)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LearnedSegment {
    pub start_id: u32,
    pub count: u32,
    pub slope: f64,
    pub intercept: f64,
    pub max_err: u32,
}

#[derive(Debug, Clone, Copy)]
enum ResidualRef {
    Exact,
    I8 { offset: usize },
    I16 { offset: usize },
    I32 { offset: usize },
}

/// LeaFTL-inspired Piecewise-Linear Learned Index (ASPLOS '23).
///
/// Compresses dense ID runs into error-bounded linear segments
/// (`pos_hat = slope * id + intercept`) with compact residual storage
/// (0 bytes when `max_err == 0`, 1-4 bytes/entry when `0 < max_err <= error_bound`)
/// and falls back to a compact sorted table for sparse non-contiguous IDs,
/// guaranteeing 100% exact lookup.
#[derive(Debug, Clone)]
pub struct LearnedIndex {
    segments: Vec<LearnedSegment>,
    residual_refs: Vec<ResidualRef>,
    residuals_i8: Vec<i8>,
    residuals_i16: Vec<i16>,
    residuals_i32: Vec<i32>,
    fallback: Vec<(u32, u64)>,
    total_entries: usize,
}

impl LearnedIndex {
    /// Builds a `LearnedIndex` from `sorted_id_offsets` with bounded prediction error `error_bound`.
    pub fn build(sorted_id_offsets: &[(u32, u64)], error_bound: u32) -> Self {
        let total_entries = sorted_id_offsets.len();
        let mut segments = Vec::new();
        let mut residual_refs = Vec::new();
        let mut residuals_i8 = Vec::new();
        let mut residuals_i16 = Vec::new();
        let mut residuals_i32 = Vec::new();
        let mut fallback = Vec::new();

        let n = sorted_id_offsets.len();
        let mut i = 0;

        while i < n {
            // Find maximal contiguous ID run starting at i
            let mut run_end = i + 1;
            while run_end < n
                && sorted_id_offsets[run_end].0
                    == sorted_id_offsets[run_end - 1].0.wrapping_add(1)
                && sorted_id_offsets[run_end].0 > sorted_id_offsets[run_end - 1].0
            {
                run_end += 1;
            }

            // Partition this contiguous run into error-bounded linear segments
            let mut pos = i;
            while pos < run_end {
                let remaining = run_end - pos;
                if remaining < 3 {
                    fallback.extend_from_slice(&sorted_id_offsets[pos..run_end]);
                    break;
                }

                let (seg_len, slope, intercept, max_err, res_vec) =
                    Self::fit_swing_segment(&sorted_id_offsets[pos..run_end], error_bound);

                let min_worthwhile = if max_err == 0 {
                    3
                } else if max_err <= i8::MAX as u32 {
                    4
                } else if max_err <= i16::MAX as u32 {
                    4
                } else {
                    6
                };

                if seg_len >= min_worthwhile {
                    let seg = LearnedSegment {
                        start_id: sorted_id_offsets[pos].0,
                        count: seg_len as u32,
                        slope,
                        intercept,
                        max_err,
                    };
                    let rref = if max_err == 0 {
                        ResidualRef::Exact
                    } else if max_err <= i8::MAX as u32 {
                        let offset = residuals_i8.len();
                        residuals_i8.extend(res_vec.iter().map(|&r| r as i8));
                        ResidualRef::I8 { offset }
                    } else if max_err <= i16::MAX as u32 {
                        let offset = residuals_i16.len();
                        residuals_i16.extend(res_vec.iter().map(|&r| r as i16));
                        ResidualRef::I16 { offset }
                    } else {
                        let offset = residuals_i32.len();
                        residuals_i32.extend(res_vec.iter().map(|&r| r as i32));
                        ResidualRef::I32 { offset }
                    };

                    segments.push(seg);
                    residual_refs.push(rref);
                    pos += seg_len;
                } else {
                    fallback.push(sorted_id_offsets[pos]);
                    pos += 1;
                }
            }

            i = run_end;
        }

        Self {
            segments,
            residual_refs,
            residuals_i8,
            residuals_i16,
            residuals_i32,
            fallback,
            total_entries,
        }
    }

    /// Swing / Shrinking-Cone PLA fitting on a contiguous ID slice.
    fn fit_swing_segment(
        slice: &[(u32, u64)],
        error_bound: u32,
    ) -> (usize, f64, f64, u32, Vec<i64>) {
        let x0 = slice[0].0 as f64;
        let y0 = slice[0].1 as f64;
        let eps = error_bound as f64;

        let mut slope_lo = f64::NEG_INFINITY;
        let mut slope_hi = f64::INFINITY;
        let mut best_len = 1usize;

        for (k, &(id, off)) in slice.iter().enumerate().skip(1) {
            let dx = (id as f64) - x0;
            let yk = off as f64;
            // Small numerical slack avoids breaking exact lines on f64 rounding.
            let tol = eps.max(1e-9 * yk.abs().max(1.0));
            let lo_k = (yk - tol - y0) / dx;
            let hi_k = (yk + tol - y0) / dx;

            let new_lo = slope_lo.max(lo_k);
            let new_hi = slope_hi.min(hi_k);
            if new_lo <= new_hi {
                slope_lo = new_lo;
                slope_hi = new_hi;
                best_len = k + 1;
            } else {
                break;
            }
        }

        if best_len < 2 {
            return (1, 0.0, y0, 0, Vec::new());
        }

        // Refine slope using endpoints if exact, or midpoint of feasible cone
        let mut len = best_len;
        loop {
            let x_end = slice[len - 1].0 as f64;
            let y_end = slice[len - 1].1 as f64;
            let slope = if error_bound == 0 {
                (y_end - y0) / (x_end - x0)
            } else if slope_lo.is_finite() && slope_hi.is_finite() {
                0.5 * (slope_lo + slope_hi)
            } else {
                (y_end - y0) / (x_end - x0)
            };
            let intercept = y0 - slope * x0;

            let mut max_err: u64 = 0;
            let mut res_vec = Vec::with_capacity(len);
            let mut ok = true;

            for &(id, off) in &slice[..len] {
                let pos_hat = (slope * (id as f64) + intercept).round() as i128;
                let diff = (off as i128) - pos_hat;
                let abs_diff = diff.unsigned_abs() as u64;
                if abs_diff > error_bound as u64 || diff < i64::MIN as i128 || diff > i64::MAX as i128
                {
                    ok = false;
                    break;
                }
                if abs_diff > max_err {
                    max_err = abs_diff;
                }
                res_vec.push(diff as i64);
            }

            if ok {
                return (len, slope, intercept, max_err as u32, res_vec);
            }

            if len <= 2 {
                return (1, 0.0, y0, 0, Vec::new());
            }
            len -= 1;
        }
    }

    /// Performs an exact lookup for `id`, returning `Some(offset)` if present.
    pub fn lookup(&self, id: u32) -> Option<u64> {
        if !self.segments.is_empty() {
            let idx = self.segments.partition_point(|seg| seg.start_id <= id);
            if idx > 0 {
                let seg_idx = idx - 1;
                let seg = &self.segments[seg_idx];
                if id >= seg.start_id && (id - seg.start_id) < seg.count {
                    let local_idx = (id - seg.start_id) as usize;
                    let pos_hat = (seg.slope * (id as f64) + seg.intercept).round() as i128;
                    let res: i128 = match self.residual_refs[seg_idx] {
                        ResidualRef::Exact => 0,
                        ResidualRef::I8 { offset } => self.residuals_i8[offset + local_idx] as i128,
                        ResidualRef::I16 { offset } => {
                            self.residuals_i16[offset + local_idx] as i128
                        }
                        ResidualRef::I32 { offset } => {
                            self.residuals_i32[offset + local_idx] as i128
                        }
                    };
                    return Some((pos_hat + res) as u64);
                }
            }
        }

        self.fallback
            .binary_search_by_key(&id, |&(k, _)| k)
            .ok()
            .map(|i| self.fallback[i].1)
    }

    /// Returns the number of learned linear segments.
    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }

    /// Returns the total memory footprint of this `LearnedIndex` in bytes.
    pub fn memory_bytes(&self) -> usize {
        size_of::<Self>()
            + self.segments.len() * size_of::<LearnedSegment>()
            + self.residual_refs.len() * size_of::<ResidualRef>()
            + self.residuals_i8.len() * size_of::<i8>()
            + self.residuals_i16.len() * size_of::<i16>()
            + self.residuals_i32.len() * size_of::<i32>()
            + self.fallback.len() * size_of::<(u32, u64)>()
    }

    /// Returns the raw flat `(u32, u64)` mapping table size in bytes for comparison.
    pub fn raw_table_bytes(&self) -> usize {
        self.total_entries * size_of::<(u32, u64)>()
    }
}
