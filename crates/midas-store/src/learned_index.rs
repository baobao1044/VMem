// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::borrow::Cow;
use std::mem::size_of;

const LFTL_MAGIC: &[u8; 4] = b"LFTL";
const LFTL_VERSION: u32 = 1;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
/// guaranteeing 100% exact lookup in RAM and on disk.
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
        let error_bound = error_bound.min(i32::MAX as u32);
        let is_strictly_sorted = sorted_id_offsets.windows(2).all(|w| w[0].0 < w[1].0);
        let clean_slice: Cow<'_, [(u32, u64)]> = if is_strictly_sorted {
            Cow::Borrowed(sorted_id_offsets)
        } else {
            let mut owned = sorted_id_offsets.to_vec();
            owned.sort_by_key(|&(id, _)| id);
            if owned.len() >= 2 {
                let mut write = 0usize;
                for read in 1..owned.len() {
                    if owned[read].0 == owned[write].0 {
                        owned[write] = owned[read];
                    } else {
                        write += 1;
                        owned[write] = owned[read];
                    }
                }
                owned.truncate(write + 1);
            }
            Cow::Owned(owned)
        };
        let sorted_id_offsets = clean_slice.as_ref();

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
            let mut run_end = i + 1;
            while run_end < n
                && sorted_id_offsets[run_end].0
                    == sorted_id_offsets[run_end - 1].0.wrapping_add(1)
                && sorted_id_offsets[run_end].0 > sorted_id_offsets[run_end - 1].0
            {
                run_end += 1;
            }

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
            if !slope.is_finite() || !intercept.is_finite() {
                if len <= 2 {
                    return (1, 0.0, y0, 0, Vec::new());
                }
                len -= 1;
                continue;
            }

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
                    let resolved = pos_hat + res;
                    if resolved >= 0 {
                        return Some(resolved as u64);
                    }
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

    /// Returns the total number of indexed entries (`segments` + `fallback`).
    pub fn entry_count(&self) -> usize {
        self.total_entries
    }

    /// Exact serialized byte length produced by [`Self::to_bytes`].
    pub fn serialized_bytes(&self) -> usize {
        4 // magic
            + 4 // version
            + 8 // total_entries
            + 4 + self.segments.len() * 33
            + 4 + self.residuals_i8.len()
            + 4 + self.residuals_i16.len() * 2
            + 4 + self.residuals_i32.len() * 4
            + 4 + self.fallback.len() * 12
    }

    /// Serializes this `LearnedIndex` (segments + compact residual tables + sparse fallback)
    /// into a self-contained compact binary slice for `.fls` trailer persistence.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.serialized_bytes());
        out.extend_from_slice(LFTL_MAGIC);
        out.extend_from_slice(&LFTL_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.total_entries as u64).to_le_bytes());

        out.extend_from_slice(&(self.segments.len() as u32).to_le_bytes());
        for (seg, rref) in self.segments.iter().zip(self.residual_refs.iter()) {
            out.extend_from_slice(&seg.start_id.to_le_bytes());
            out.extend_from_slice(&seg.count.to_le_bytes());
            out.extend_from_slice(&seg.slope.to_bits().to_le_bytes());
            out.extend_from_slice(&seg.intercept.to_bits().to_le_bytes());
            out.extend_from_slice(&seg.max_err.to_le_bytes());
            let (tag, off): (u8, u32) = match *rref {
                ResidualRef::Exact => (0, 0),
                ResidualRef::I8 { offset } => (1, offset as u32),
                ResidualRef::I16 { offset } => (2, offset as u32),
                ResidualRef::I32 { offset } => (3, offset as u32),
            };
            out.push(tag);
            out.extend_from_slice(&off.to_le_bytes());
        }

        out.extend_from_slice(&(self.residuals_i8.len() as u32).to_le_bytes());
        for &r in &self.residuals_i8 {
            out.push(r as u8);
        }

        out.extend_from_slice(&(self.residuals_i16.len() as u32).to_le_bytes());
        for &r in &self.residuals_i16 {
            out.extend_from_slice(&r.to_le_bytes());
        }

        out.extend_from_slice(&(self.residuals_i32.len() as u32).to_le_bytes());
        for &r in &self.residuals_i32 {
            out.extend_from_slice(&r.to_le_bytes());
        }

        out.extend_from_slice(&(self.fallback.len() as u32).to_le_bytes());
        for &(id, off) in &self.fallback {
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }

        out
    }

    /// Deserializes and validates a `LearnedIndex` from bytes produced by [`Self::to_bytes`].
    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        let mut pos = 0usize;
        let read_slice = |pos: &mut usize, len: usize| -> Result<&[u8], String> {
            let end = pos
                .checked_add(len)
                .ok_or_else(|| "LearnedIndex cursor overflow".to_string())?;
            if end > buf.len() {
                return Err("unexpected EOF in serialized LearnedIndex".to_string());
            }
            let s = &buf[*pos..end];
            *pos = end;
            Ok(s)
        };

        if read_slice(&mut pos, 4)? != LFTL_MAGIC {
            return Err("invalid LearnedIndex magic".to_string());
        }
        let ver = u32::from_le_bytes(read_slice(&mut pos, 4)?.try_into().unwrap());
        if ver != LFTL_VERSION {
            return Err(format!("unsupported LearnedIndex version: {ver}"));
        }
        let total_entries = u64::from_le_bytes(read_slice(&mut pos, 8)?.try_into().unwrap()) as usize;

        let seg_count = u32::from_le_bytes(read_slice(&mut pos, 4)?.try_into().unwrap()) as usize;
        if seg_count.saturating_mul(33) > buf.len().saturating_sub(pos) {
            return Err("corrupt LearnedIndex segment count".to_string());
        }
        let mut segments = Vec::with_capacity(seg_count);
        let mut raw_refs = Vec::with_capacity(seg_count);
        let mut prev_end_id: Option<u64> = None;

        for _ in 0..seg_count {
            let start_id = u32::from_le_bytes(read_slice(&mut pos, 4)?.try_into().unwrap());
            let count = u32::from_le_bytes(read_slice(&mut pos, 4)?.try_into().unwrap());
            let slope = f64::from_bits(u64::from_le_bytes(
                read_slice(&mut pos, 8)?.try_into().unwrap(),
            ));
            let intercept = f64::from_bits(u64::from_le_bytes(
                read_slice(&mut pos, 8)?.try_into().unwrap(),
            ));
            let max_err = u32::from_le_bytes(read_slice(&mut pos, 4)?.try_into().unwrap());
            let tag = read_slice(&mut pos, 1)?[0];
            let r_off = u32::from_le_bytes(read_slice(&mut pos, 4)?.try_into().unwrap()) as usize;

            if count == 0 || !slope.is_finite() || !intercept.is_finite() {
                return Err("corrupt LearnedSegment parameters".to_string());
            }
            if let Some(pe) = prev_end_id {
                if (start_id as u64) < pe {
                    return Err("overlapping or unsorted LearnedSegments".to_string());
                }
            }
            prev_end_id = Some((start_id as u64) + (count as u64));

            segments.push(LearnedSegment {
                start_id,
                count,
                slope,
                intercept,
                max_err,
            });
            raw_refs.push((tag, r_off, count as usize));
        }

        let i8_len = u32::from_le_bytes(read_slice(&mut pos, 4)?.try_into().unwrap()) as usize;
        let i8_bytes = read_slice(&mut pos, i8_len)?;
        let residuals_i8: Vec<i8> = i8_bytes.iter().map(|&b| b as i8).collect();

        let i16_len = u32::from_le_bytes(read_slice(&mut pos, 4)?.try_into().unwrap()) as usize;
        let i16_bytes = read_slice(&mut pos, i16_len.checked_mul(2).ok_or("i16 overflow")?)?;
        let mut residuals_i16 = Vec::with_capacity(i16_len);
        for c in i16_bytes.chunks_exact(2) {
            residuals_i16.push(i16::from_le_bytes([c[0], c[1]]));
        }

        let i32_len = u32::from_le_bytes(read_slice(&mut pos, 4)?.try_into().unwrap()) as usize;
        let i32_bytes = read_slice(&mut pos, i32_len.checked_mul(4).ok_or("i32 overflow")?)?;
        let mut residuals_i32 = Vec::with_capacity(i32_len);
        for c in i32_bytes.chunks_exact(4) {
            residuals_i32.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }

        let fb_len = u32::from_le_bytes(read_slice(&mut pos, 4)?.try_into().unwrap()) as usize;
        let fb_bytes = read_slice(&mut pos, fb_len.checked_mul(12).ok_or("fallback overflow")?)?;
        let mut fallback = Vec::with_capacity(fb_len);
        let mut prev_fb: Option<u32> = None;
        for c in fb_bytes.chunks_exact(12) {
            let id = u32::from_le_bytes(c[0..4].try_into().unwrap());
            let off = u64::from_le_bytes(c[4..12].try_into().unwrap());
            if let Some(p) = prev_fb {
                if id <= p {
                    return Err("unsorted fallback table in LearnedIndex".to_string());
                }
            }
            prev_fb = Some(id);
            fallback.push((id, off));
        }

        if pos != buf.len() {
            return Err("trailing bytes in serialized LearnedIndex".to_string());
        }

        let mut residual_refs = Vec::with_capacity(seg_count);
        let mut accounted_entries = fb_len;
        for (tag, r_off, count) in raw_refs {
            accounted_entries = accounted_entries.saturating_add(count);
            let rref = match tag {
                0 => ResidualRef::Exact,
                1 => {
                    if r_off.checked_add(count).map_or(true, |e| e > residuals_i8.len()) {
                        return Err("LearnedIndex i8 residual out of bounds".to_string());
                    }
                    ResidualRef::I8 { offset: r_off }
                }
                2 => {
                    if r_off.checked_add(count).map_or(true, |e| e > residuals_i16.len()) {
                        return Err("LearnedIndex i16 residual out of bounds".to_string());
                    }
                    ResidualRef::I16 { offset: r_off }
                }
                3 => {
                    if r_off.checked_add(count).map_or(true, |e| e > residuals_i32.len()) {
                        return Err("LearnedIndex i32 residual out of bounds".to_string());
                    }
                    ResidualRef::I32 { offset: r_off }
                }
                other => return Err(format!("invalid ResidualRef tag: {other}")),
            };
            residual_refs.push(rref);
        }

        if accounted_entries != total_entries {
            return Err("LearnedIndex total_entries mismatch".to_string());
        }

        Ok(Self {
            segments,
            residual_refs,
            residuals_i8,
            residuals_i16,
            residuals_i32,
            fallback,
            total_entries,
        })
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
