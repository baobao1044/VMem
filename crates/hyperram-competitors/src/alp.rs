// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `AlpF64Column`: Adaptive Lossless Floating-Point Compression (SIGMOD '24, Afroozeh, Kuffo & Boncz),
//! as deployed in DuckDB, BtrBlocks, and Velox.
//!
//! ### Faithful Vectorized SOTA Architecture
//! 1. **Decimal Factor Quantization**: Per 1024-value vector (`ALP_VECTOR_LEN = 1024`), selects
//!    exponent/factor `(e, f)` (`0 <= f <= e <= 18`) via two-stage sampling to quantize IEEE-754
//!    `f64` values into integers:
//!    $$d_i = \text{round\_nearest\_even}(v_i \cdot 10^e \cdot 10^{-f})$$
//!    verifying exact bit-identity (`((d_i as f64) * 10^f * 10^{-e}).to_bits() == v_i.to_bits()`).
//! 2. **Cost-Optimal FOR + Sparse Exception Patching**: Packs non-exception deltas
//!    `u_i = (d_i - base_i64) as u32` into 8-lane transposed SIMD bit-packed vectors (`0..=32` bits)
//!    and stores any non-decimal or wide-range values (`-0.0`, `NaN`, `±Inf`, high-entropy floats,
//!    or PFOR outliers) losslessly as `(u16_pos, u64_f64_bits)` exception patches.
//! 3. **DuckDB Materializing Vector Execution Contract**: Decompresses each 1024-value block via
//!    AVX2 (`_mm256_srlv_epi32` + `_mm256_cvtepi32_pd` + `__m256d` decimal FMA/mul + exception
//!    patching) into an L1d-aligned `[f64; 1024]` vector buffer before executing AVX2 4-wide
//!    `__m256d` `sum_f64`, `count_between_f64`, and `filtered_sum_f64`.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const ALP_VECTOR_LEN: usize = 1024;
const ALP_MAX_EXP: usize = 18;
const ALP_SAFE_INT_LIMIT: f64 = (1i64 << 51) as f64;
/// IEEE-754 double-precision magic constant $3 \cdot 2^{51}$ for branchless round-to-nearest-even.
const ALP_MAGIC_RNE_F64: f64 = 6_755_399_441_055_744.0;
const MAX_ALP_EXCEPTIONS_PER_VEC: usize = 128;

/// Exact powers of 10 ($10^0 \dots 10^{18}$ are 100% exact in IEEE-754 `f64` since $5^{18} < 2^{53}$).
pub const ALP_POW10: [f64; 19] = [
    1.0,
    10.0,
    100.0,
    1_000.0,
    10_000.0,
    100_000.0,
    1_000_000.0,
    10_000_000.0,
    100_000_000.0,
    1_000_000_000.0,
    10_000_000_000.0,
    100_000_000_000.0,
    1_000_000_000_000.0,
    10_000_000_000_000.0,
    100_000_000_000_000.0,
    1_000_000_000_000_000.0,
    10_000_000_000_000_000.0,
    100_000_000_000_000_000.0,
    1_000_000_000_000_000_000.0,
];

/// Reciprocal powers of 10 ($10^{-e}$) matching ALP's fast multiplication decode table.
pub const ALP_INV_POW10: [f64; 19] = [
    1.0,
    1e-1,
    1e-2,
    1e-3,
    1e-4,
    1e-5,
    1e-6,
    1e-7,
    1e-8,
    1e-9,
    1e-10,
    1e-11,
    1e-12,
    1e-13,
    1e-14,
    1e-15,
    1e-16,
    1e-17,
    1e-18,
];

/// Fast IEEE-754 round-to-nearest-even ALP encoder returning `Some(d)` iff `d` reconstructs `v`
/// with **100% bit-identity (`to_bits() == v.to_bits()`)**.
#[inline]
pub fn alp_try_encode_exact(v: f64, e: u8, f: u8) -> Option<i64> {
    if !v.is_finite() {
        return None;
    }
    let scaled = (v * ALP_POW10[e as usize]) * ALP_INV_POW10[f as usize];
    if !scaled.is_finite() || scaled.abs() >= ALP_SAFE_INT_LIMIT {
        return None;
    }
    let rounded = (scaled + ALP_MAGIC_RNE_F64) - ALP_MAGIC_RNE_F64;
    let d = rounded as i64;
    let recon = alp_decode_scalar(d, e, f);
    if recon.to_bits() == v.to_bits() {
        Some(d)
    } else {
        None
    }
}

/// Exact ALP scalar decoder: `((d as f64) * 10^f) * 10^{-e}`.
#[inline]
pub fn alp_decode_scalar(d: i64, e: u8, f: u8) -> f64 {
    ((d as f64) * ALP_POW10[f as usize]) * ALP_INV_POW10[e as usize]
}

/// Compact 24-byte per-1024-value block descriptor for [`AlpF64Column`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlpBlockMeta {
    pub base: i64,
    pub payload_offset: u32,
    pub exc_start: u32,
    pub exc_len: u16,
    pub bit_width: u8,
    pub exp_e: u8,
    pub fac_f: u8,
    pub _pad: [u8; 3],
}

#[repr(C, align(32))]
struct AlignedF64Vec1024([f64; ALP_VECTOR_LEN]);

/// Selects cost-optimal `(e, f)` on a 32-element equidistant sample of `chunk`.
fn choose_alp_exponents(chunk: &[f64]) -> (u8, u8) {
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

    // Stage 1: evaluate canonical `(e, 0)` for `e in 0..=14` + common factor pairs `(e, f)`.
    let mut best_e = 0u8;
    let mut best_f = 0u8;
    let mut best_bits = usize::MAX;

    // Candidate grid: first test `f = 0` (`e = 0..=18`), then test trimmed factors `f in 1..=e` around top `e`s.
    let mut top_es = [0u8; 4];
    let mut top_scores = [usize::MAX; 4];

    for e in 0u8..=(ALP_MAX_EXP as u8) {
        let mut min_d = i64::MAX;
        let mut max_d = i64::MIN;
        let mut exc = 0usize;
        for &v in &sample[..s_len] {
            if let Some(d) = alp_try_encode_exact(v, e, 0) {
                if d < min_d {
                    min_d = d;
                }
                if d > max_d {
                    max_d = d;
                }
            } else {
                exc += 1;
            }
        }
        let bw = if min_d <= max_d {
            let span = (max_d as i128) - (min_d as i128);
            if span == 0 {
                0usize
            } else if span <= u32::MAX as i128 {
                (32 - (span as u32).leading_zeros()) as usize
            } else {
                64usize
            }
        } else {
            0usize
        };
        let est_bits = s_len * bw + exc * 80 + (e as usize); // tiny tie-breaker prefers smaller `e`
        if est_bits < best_bits {
            best_bits = est_bits;
            best_e = e;
            best_f = 0;
        }
        // Track top-4 `e` candidates for `(e, f)` factor refinement (e.g. floats rounded to tens/hundreds or binary-to-decimal trimming).
        for slot in 0..4 {
            if est_bits < top_scores[slot] {
                for sh in (slot + 1..4).rev() {
                    top_scores[sh] = top_scores[sh - 1];
                    top_es[sh] = top_es[sh - 1];
                }
                top_scores[slot] = est_bits;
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
                if d < min_d {
                    min_d = d;
                }
                if d > max_d {
                    max_d = d;
                }
            } else {
                exc += 1;
            }
        }
        let bw = if min_d <= max_d {
            let span = (max_d as i128) - (min_d as i128);
            if span == 0 {
                0usize
            } else if span <= u32::MAX as i128 {
                (32 - (span as u32).leading_zeros()) as usize
            } else {
                64usize
            }
        } else {
            0usize
        };
        let est_bits = s_len * bw + exc * 80 + (e as usize);
        if est_bits < best_bits {
            best_bits = est_bits;
            best_e = e;
            best_f = f;
        }
    };

    for &k in &top_es {
        if k as usize > ALP_MAX_EXP {
            continue;
        }
        // (a) Trailing-zero trimming at fixed `e = k`
        for f in 1u8..=k {
            eval_pair(k, f);
        }
        // (b) Same-effective-scale (`e - f == k`) IEEE-754 factor alignment when `(e, 0)` exceeded `2^51`
        for f in 1u8..=(ALP_MAX_EXP as u8 - k) {
            eval_pair(k + f, f);
        }
    }

    (best_e, best_f)
}

/// Chooses `(base_i64, bit_width_u8)` for valid ALP integers in a 1024-block, routing `<= 128`
/// extreme range outliers to the `80-bit` (`u16 + f64`) exception list so narrow `0..=32`-bit
/// FOR packing never blows up to 64 bits on 0.5% outliers.
fn choose_alp_for_frame(valid_ds: &[i64], initial_exc: usize) -> (i64, u8) {
    if valid_ds.is_empty() {
        return (0, 0);
    }
    let mut sorted = Vec::with_capacity(valid_ds.len());
    sorted.extend_from_slice(valid_ds);
    sorted.sort_unstable();

    let m = sorted.len();
    // Anchor `base` either at true minimum `sorted[0]` or trimmed low quantile if negative outliers exist.
    let trim_budget = MAX_ALP_EXCEPTIONS_PER_VEC.saturating_sub(initial_exc).min(m - 1);
    let candidate_lows: [usize; 3] = [0, (trim_budget / 4).min(m - 1), (trim_budget / 2).min(m - 1)];

    let mut best_base = sorted[0];
    let mut best_bw = 32u8;
    let mut best_cost_bytes = usize::MAX;

    for &lo_idx in &candidate_lows {
        let base = sorted[lo_idx];
        // Build bit-width histogram relative to `base`
        let mut hist = [0usize; 34]; // 0..=32, plus 33 = "> 32-bit or < base"
        for &d in &sorted {
            if d < base {
                hist[33] += 1;
            } else {
                let diff = (d as i128 - base as i128) as u128;
                if diff == 0 {
                    hist[0] += 1;
                } else if diff <= u32::MAX as u128 {
                    let req = (32 - (diff as u32).leading_zeros()) as usize;
                    hist[req] += 1;
                } else {
                    hist[33] += 1;
                }
            }
        }

        let mut covered = 0usize;
        for bw in 0u8..=32 {
            covered += hist[bw as usize];
            let range_exc = m - covered;
            let total_exc = initial_exc + range_exc;
            if range_exc == 0 || total_exc <= MAX_ALP_EXCEPTIONS_PER_VEC {
                // Physical bytes: `128 * bw` packed bytes per 1024-vector + `10 * total_exc`
                let packed_bytes = 128 * (bw as usize);
                let cost = packed_bytes + total_exc * 10;
                if cost < best_cost_bytes {
                    best_cost_bytes = cost;
                    best_base = base;
                    best_bw = bw;
                }
            }
        }
    }

    // If even `bw == 32` had `total_exc > MAX_ALP_EXCEPTIONS_PER_VEC` (e.g. uniform 50-bit integers),
    // `best_bw = 32` still losslessly patches all remaining `> 32-bit` entries in `exc_bits`!
    (best_base, best_bw)
}

#[inline]
fn pack_1024_8lane_u32(values: &[u32; ALP_VECTOR_LEN], bw: u8, out: &mut [u8]) {
    if bw == 0 {
        return;
    }
    let bw_usize = bw as usize;
    let words_per_lane = 4 * bw_usize;
    debug_assert_eq!(out.len(), 128 * bw_usize);

    if bw == 32 {
        for i in 0..ALP_VECTOR_LEN {
            out[i * 4..i * 4 + 4].copy_from_slice(&values[i].to_le_bytes());
        }
        return;
    }

    let mask = ((1u64 << bw) - 1) as u32;
    let mut lane_words = vec![0u32; 8 * words_per_lane];
    for t in 0..128usize {
        let bit_pos = t * bw_usize;
        let w_idx = bit_pos >> 5;
        let shift = bit_pos & 31;
        for lane in 0..8usize {
            let v = values[t * 8 + lane] & mask;
            let dst = &mut lane_words[lane * words_per_lane..][..words_per_lane];
            dst[w_idx] |= v << shift;
            if shift + bw_usize > 32 {
                dst[w_idx + 1] |= v >> (32 - shift);
            }
        }
    }
    for w in 0..words_per_lane {
        for lane in 0..8usize {
            let word = lane_words[lane * words_per_lane + w];
            let off = (w * 8 + lane) * 4;
            out[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

#[inline]
fn get_1024_8lane_u32(block_bytes: &[u8], bw: u8, in_block: usize) -> u32 {
    if bw == 0 {
        return 0;
    }
    if bw == 32 {
        let off = in_block * 4;
        return u32::from_le_bytes(block_bytes[off..off + 4].try_into().unwrap());
    }
    let lane = in_block & 7;
    let t = in_block >> 3;
    let bw_usize = bw as usize;
    let bit_pos = t * bw_usize;
    let w_idx = bit_pos >> 5;
    let shift = bit_pos & 31;
    let mask = ((1u64 << bw) - 1) as u32;

    let off0 = (w_idx * 8 + lane) * 4;
    let w0 = u32::from_le_bytes(block_bytes[off0..off0 + 4].try_into().unwrap());
    let mut val = w0 >> shift;
    if shift + bw_usize > 32 {
        let off1 = ((w_idx + 1) * 8 + lane) * 4;
        let w1 = u32::from_le_bytes(block_bytes[off1..off1 + 4].try_into().unwrap());
        val |= w1 << (32 - shift);
    }
    val & mask
}

/// Adaptive Lossless Floating-Point (`ALP`, SIGMOD '24) `f64` Columnar Store.
#[derive(Debug, Clone)]
pub struct AlpF64Column {
    len: usize,
    metas: Vec<AlpBlockMeta>,
    payload: Vec<u8>,
    exc_indices: Vec<u16>,
    exc_f64_bits: Vec<u64>,
}

impl AlpF64Column {
    /// Compresses `data` into 1024-value ALP decimal-quantized + 8-lane bit-packed blocks with
    /// 100% `to_bits()` bit-exact IEEE-754 lossless exception patching.
    pub fn from_slice(data: &[f64]) -> Self {
        if data.is_empty() {
            return Self {
                len: 0,
                metas: Vec::new(),
                payload: Vec::new(),
                exc_indices: Vec::new(),
                exc_f64_bits: Vec::new(),
            };
        }

        let num_blocks = data.len().div_ceil(ALP_VECTOR_LEN);
        let mut metas = Vec::with_capacity(num_blocks);
        let mut payload = Vec::new();
        let mut exc_indices = Vec::new();
        let mut exc_f64_bits = Vec::new();

        let mut encoded_opt = [None::<i64>; ALP_VECTOR_LEN];
        let mut valid_ds = Vec::with_capacity(ALP_VECTOR_LEN);
        let mut packed_u32 = [0u32; ALP_VECTOR_LEN];

        for chunk in data.chunks(ALP_VECTOR_LEN) {
            let (exp_e, fac_f) = choose_alp_exponents(chunk);
            valid_ds.clear();
            let mut initial_exc = 0usize;
            for (i, &v) in chunk.iter().enumerate() {
                let enc = alp_try_encode_exact(v, exp_e, fac_f);
                encoded_opt[i] = enc;
                if let Some(d) = enc {
                    valid_ds.push(d);
                } else {
                    initial_exc += 1;
                }
            }

            let (base, bw) = choose_alp_for_frame(&valid_ds, initial_exc);
            let max_delta_u64: u64 = if bw == 0 {
                0
            } else if bw == 32 {
                u32::MAX as u64
            } else {
                (1u64 << bw) - 1
            };

            let payload_offset = payload.len() as u32;
            let exc_start = exc_indices.len() as u32;
            packed_u32.fill(0);

            for (i, &v) in chunk.iter().enumerate() {
                let mut stored_in_for = false;
                if let Some(d) = encoded_opt[i] {
                    if d >= base {
                        let diff = (d as i128 - base as i128) as u128;
                        if diff <= max_delta_u64 as u128 {
                            packed_u32[i] = diff as u32;
                            stored_in_for = true;
                        }
                    }
                }
                if !stored_in_for {
                    packed_u32[i] = 0;
                    exc_indices.push(i as u16);
                    exc_f64_bits.push(v.to_bits());
                }
            }

            let block_bytes = 128 * (bw as usize);
            if block_bytes > 0 {
                let start = payload.len();
                payload.resize(start + block_bytes, 0);
                pack_1024_8lane_u32(&packed_u32, bw, &mut payload[start..start + block_bytes]);
            }

            let exc_len = (exc_indices.len() as u32 - exc_start) as u16;
            metas.push(AlpBlockMeta {
                base,
                payload_offset,
                exc_start,
                exc_len,
                bit_width: bw,
                exp_e,
                fac_f,
                _pad: [0; 3],
            });
        }

        Self {
            len: data.len(),
            metas,
            payload,
            exc_indices,
            exc_f64_bits,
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
    pub fn block_metas(&self) -> &[AlpBlockMeta] {
        &self.metas
    }

    #[inline]
    pub fn total_exceptions(&self) -> usize {
        self.exc_f64_bits.len()
    }

    #[inline]
    pub fn logical_bytes(&self) -> usize {
        self.len * std::mem::size_of::<f64>()
    }

    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.payload.len()
            + self.metas.len() * std::mem::size_of::<AlpBlockMeta>()
            + self.exc_indices.len() * std::mem::size_of::<u16>()
            + self.exc_f64_bits.len() * std::mem::size_of::<u64>()
    }

    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        if self.len == 0 {
            return 1.0;
        }
        self.logical_bytes() as f64 / self.compressed_bytes().max(1) as f64
    }

    #[inline]
    pub fn block_len_at(&self, b_idx: usize) -> usize {
        (self.len - b_idx * ALP_VECTOR_LEN).min(ALP_VECTOR_LEN)
    }

    /// O(1) lossless random element access (`100%` `to_bits()` identical to original `f64`).
    #[inline]
    pub fn get(&self, idx: usize) -> f64 {
        assert!(
            idx < self.len,
            "AlpF64Column::get index {} out of bounds for len {}",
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

        let delta = if meta.bit_width == 0 {
            0u32
        } else {
            let off = meta.payload_offset as usize;
            let bbytes = 128 * (meta.bit_width as usize);
            get_1024_8lane_u32(&self.payload[off..off + bbytes], meta.bit_width, in_block)
        };
        alp_decode_scalar(meta.base + delta as i64, meta.exp_e, meta.fac_f)
    }

    /// Materializes a single 1024-value vector block into `out` (`AVX2` + scalar fallback),
    /// matching DuckDB's `StandardVectorSize = 1024` scan operator contract.
    pub fn decode_block_f64(&self, b_idx: usize, out: &mut [f64; ALP_VECTOR_LEN]) -> usize {
        assert!(b_idx < self.metas.len(), "AlpF64Column block out of bounds");
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.decode_block_f64_avx2(b_idx, out) };
            }
        }
        self.decode_block_f64_scalar(b_idx, out)
    }

    pub fn decode_block_f64_scalar(&self, b_idx: usize, out: &mut [f64; ALP_VECTOR_LEN]) -> usize {
        let meta = &self.metas[b_idx];
        let blen = self.block_len_at(b_idx);
        let bw = meta.bit_width;
        let fac = ALP_POW10[meta.fac_f as usize];
        let inv_e = ALP_INV_POW10[meta.exp_e as usize];

        if bw == 0 {
            let val = ((meta.base as f64) * fac) * inv_e;
            out[..blen].fill(val);
        } else {
            let off = meta.payload_offset as usize;
            let slice = &self.payload[off..off + 128 * (bw as usize)];
            for (i, dst) in out[..blen].iter_mut().enumerate() {
                let delta = get_1024_8lane_u32(slice, bw, i);
                let d = meta.base + delta as i64;
                *dst = ((d as f64) * fac) * inv_e;
            }
        }

        if meta.exc_len > 0 {
            let s = meta.exc_start as usize;
            let e = s + meta.exc_len as usize;
            for (&pos, &bits) in self.exc_indices[s..e].iter().zip(&self.exc_f64_bits[s..e]) {
                out[pos as usize] = f64::from_bits(bits);
            }
        }
        blen
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn decode_block_f64_avx2(&self, b_idx: usize, out: &mut [f64; ALP_VECTOR_LEN]) -> usize {
        let meta = &self.metas[b_idx];
        let blen = self.block_len_at(b_idx);
        let bw = meta.bit_width;
        let fac = ALP_POW10[meta.fac_f as usize];
        let inv_e = ALP_INV_POW10[meta.exp_e as usize];
        let dst_ptr = out.as_mut_ptr();

        if bw == 0 {
            let vconst = _mm256_set1_pd(((meta.base as f64) * fac) * inv_e);
            let mut i = 0usize;
            while i < ALP_VECTOR_LEN {
                _mm256_storeu_pd(dst_ptr.add(i), vconst);
                _mm256_storeu_pd(dst_ptr.add(i + 4), vconst);
                i += 8;
            }
        } else {
            let src_ptr = self.payload.as_ptr().add(meta.payload_offset as usize) as *const __m256i;
            // Bias unsigned 32-bit delta `u` via `u ^ 0x8000_0000` (`i32` in `[-2^31, 2^31-1]`)
            // + `(base + 2^31) as f64` so `_mm256_cvtepi32_pd` is 100% 0-ULP exact for ALL `bw in 1..=32`!
            let sign_flip = _mm256_set1_epi32(-2_147_483_648i32);
            let vbase_biased = _mm256_set1_pd((meta.base + 2_147_483_648i64) as f64);
            let vfac = _mm256_set1_pd(fac);
            let vinv_e = _mm256_set1_pd(inv_e);

            macro_rules! store_8_f64 {
                ($idx:expr, $vu32:expr) => {{
                    let vs32 = _mm256_xor_si256($vu32, sign_flip);
                    let lo128 = _mm256_castsi256_si128(vs32);
                    let hi128 = _mm256_extracti128_si256(vs32, 1);
                    let d_lo = _mm256_add_pd(_mm256_cvtepi32_pd(lo128), vbase_biased);
                    let d_hi = _mm256_add_pd(_mm256_cvtepi32_pd(hi128), vbase_biased);
                    let v_lo = _mm256_mul_pd(_mm256_mul_pd(d_lo, vfac), vinv_e);
                    let v_hi = _mm256_mul_pd(_mm256_mul_pd(d_hi, vfac), vinv_e);
                    _mm256_storeu_pd(dst_ptr.add($idx), v_lo);
                    _mm256_storeu_pd(dst_ptr.add($idx + 4), v_hi);
                }};
            }

            if bw == 32 {
                for t in 0..128usize {
                    let vu = _mm256_loadu_si256(src_ptr.add(t));
                    store_8_f64!(t * 8, vu);
                }
            } else {
                let bw_u = bw as usize;
                let vmask = _mm256_set1_epi32(((1u32 << bw_u) - 1) as i32);
                let mut w_idx = 0usize;
                let mut bit_off = 0usize;
                let mut w_cur = _mm256_loadu_si256(src_ptr);

                for t in 0..128usize {
                    let s_vec = _mm256_set1_epi32(bit_off as i32);
                    let mut vu = _mm256_srlv_epi32(w_cur, s_vec);
                    if bit_off + bw_u >= 32 {
                        w_idx += 1;
                        let rem = bit_off + bw_u - 32;
                        if w_idx < 4 * bw_u {
                            w_cur = _mm256_loadu_si256(src_ptr.add(w_idx));
                            if rem > 0 {
                                let l_vec = _mm256_set1_epi32((bw_u - rem) as i32);
                                vu = _mm256_or_si256(vu, _mm256_sllv_epi32(w_cur, l_vec));
                            }
                        }
                        bit_off = rem;
                    } else {
                        bit_off += bw_u;
                    }
                    vu = _mm256_and_si256(vu, vmask);
                    store_8_f64!(t * 8, vu);
                }
            }
        }

        if meta.exc_len > 0 {
            let s = meta.exc_start as usize;
            let e = s + meta.exc_len as usize;
            for (&pos, &bits) in self.exc_indices[s..e].iter().zip(&self.exc_f64_bits[s..e]) {
                *dst_ptr.add(pos as usize) = f64::from_bits(bits);
            }
        }
        blen
    }

    pub fn to_vec(&self) -> Vec<f64> {
        let mut out = vec![0.0f64; self.len];
        if self.len == 0 {
            return out;
        }
        let mut scratch = AlignedF64Vec1024([0.0; ALP_VECTOR_LEN]);
        for b_idx in 0..self.metas.len() {
            let start = b_idx * ALP_VECTOR_LEN;
            let blen = self.decode_block_f64(b_idx, &mut scratch.0);
            out[start..start + blen].copy_from_slice(&scratch.0[..blen]);
        }
        out
    }

    /// Vectorized `SUM(x)` decompressing 1024-value blocks into an L1d `f64` vector buffer
    /// and reducing with 4-wide AVX2 `__m256d` accumulators.
    pub fn sum_f64(&self) -> f64 {
        self.sum_f64_block_range(0, self.metas.len())
    }

    pub fn sum_f64_scalar(&self) -> f64 {
        let mut scratch = [0.0f64; ALP_VECTOR_LEN];
        let mut total = 0.0f64;
        for b_idx in 0..self.metas.len() {
            let blen = self.decode_block_f64_scalar(b_idx, &mut scratch);
            for &v in &scratch[..blen] {
                total += v;
            }
        }
        total
    }

    pub fn sum_f64_block_range(&self, b_start: usize, b_end: usize) -> f64 {
        if b_start >= b_end || self.len == 0 {
            return 0.0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.sum_f64_block_range_avx2(b_start, b_end) };
            }
        }
        let mut scratch = [0.0f64; ALP_VECTOR_LEN];
        let mut total = 0.0f64;
        for b_idx in b_start..b_end {
            let blen = self.decode_block_f64_scalar(b_idx, &mut scratch);
            for &v in &scratch[..blen] {
                total += v;
            }
        }
        total
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_f64_block_range_avx2(&self, b_start: usize, b_end: usize) -> f64 {
        let mut scratch = AlignedF64Vec1024([0.0; ALP_VECTOR_LEN]);
        let mut total = 0.0f64;

        for b_idx in b_start..b_end {
            let blen = self.decode_block_f64_avx2(b_idx, &mut scratch.0);
            let p = scratch.0.as_ptr();
            let mut acc0 = _mm256_setzero_pd();
            let mut acc1 = _mm256_setzero_pd();
            let mut acc2 = _mm256_setzero_pd();
            let mut acc3 = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 16 <= blen {
                acc0 = _mm256_add_pd(acc0, _mm256_load_pd(p.add(i)));
                acc1 = _mm256_add_pd(acc1, _mm256_load_pd(p.add(i + 4)));
                acc2 = _mm256_add_pd(acc2, _mm256_load_pd(p.add(i + 8)));
                acc3 = _mm256_add_pd(acc3, _mm256_load_pd(p.add(i + 12)));
                i += 16;
            }
            let acc = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
            let lo = _mm256_castpd256_pd128(acc);
            let hi = _mm256_extractf128_pd(acc, 1);
            let s2 = _mm_add_pd(lo, hi);
            let mut bsum = _mm_cvtsd_f64(s2) + _mm_cvtsd_f64(_mm_unpackhi_pd(s2, s2));
            while i < blen {
                bsum += *p.add(i);
                i += 1;
            }
            total += bsum;
        }
        total
    }

    /// Vectorized `SELECT COUNT(*) WHERE lo <= x <= hi` over materialized 1024-value `f64` vectors.
    pub fn count_between_f64(&self, lo: f64, hi: f64) -> usize {
        self.count_between_f64_block_range(0, self.metas.len(), lo, hi)
    }

    pub fn count_between_f64_scalar(&self, lo: f64, hi: f64) -> usize {
        if self.len == 0 || lo.is_nan() || hi.is_nan() || lo > hi {
            return 0;
        }
        let mut scratch = [0.0f64; ALP_VECTOR_LEN];
        let mut count = 0usize;
        for b_idx in 0..self.metas.len() {
            let blen = self.decode_block_f64_scalar(b_idx, &mut scratch);
            for &v in &scratch[..blen] {
                if v >= lo && v <= hi {
                    count += 1;
                }
            }
        }
        count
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
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.count_between_f64_block_range_avx2(b_start, b_end, lo, hi) };
            }
        }
        let mut scratch = [0.0f64; ALP_VECTOR_LEN];
        let mut count = 0usize;
        for b_idx in b_start..b_end {
            let blen = self.decode_block_f64_scalar(b_idx, &mut scratch);
            for &v in &scratch[..blen] {
                if v >= lo && v <= hi {
                    count += 1;
                }
            }
        }
        count
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn count_between_f64_block_range_avx2(
        &self,
        b_start: usize,
        b_end: usize,
        lo: f64,
        hi: f64,
    ) -> usize {
        let mut scratch = AlignedF64Vec1024([0.0; ALP_VECTOR_LEN]);
        let vlo = _mm256_set1_pd(lo);
        let vhi = _mm256_set1_pd(hi);
        let mut count = 0usize;

        for b_idx in b_start..b_end {
            let blen = self.decode_block_f64_avx2(b_idx, &mut scratch.0);
            let p = scratch.0.as_ptr();
            let mut c_vec = _mm256_setzero_si256();
            let mut i = 0usize;
            while i + 4 <= blen {
                let v = _mm256_load_pd(p.add(i));
                // Ordered non-signaling comparisons (`NaN` -> false)
                let ge = _mm256_cmp_pd(v, vlo, _CMP_GE_OQ);
                let le = _mm256_cmp_pd(v, vhi, _CMP_LE_OQ);
                let m = _mm256_castpd_si256(_mm256_and_pd(ge, le));
                c_vec = _mm256_sub_epi64(c_vec, m);
                i += 4;
            }
            let lo128 = _mm256_castsi256_si128(c_vec);
            let hi128 = _mm256_extracti128_si256(c_vec, 1);
            let s2 = _mm_add_epi64(lo128, hi128);
            count += (_mm_cvtsi128_si64(s2) as usize)
                + (_mm_extract_epi64(s2, 1) as usize);
            while i < blen {
                let v = *p.add(i);
                if v >= lo && v <= hi {
                    count += 1;
                }
                i += 1;
            }
        }
        count
    }

    /// Vectorized `SELECT COUNT(*), SUM(x) WHERE lo <= x <= hi` over materialized 1024-value `f64` vectors.
    pub fn filtered_sum_f64(&self, lo: f64, hi: f64) -> (usize, f64) {
        self.filtered_sum_f64_block_range(0, self.metas.len(), lo, hi)
    }

    pub fn filtered_sum_f64_scalar(&self, lo: f64, hi: f64) -> (usize, f64) {
        if self.len == 0 || lo.is_nan() || hi.is_nan() || lo > hi {
            return (0, 0.0);
        }
        let mut scratch = [0.0f64; ALP_VECTOR_LEN];
        let mut count = 0usize;
        let mut sum = 0.0f64;
        for b_idx in 0..self.metas.len() {
            let blen = self.decode_block_f64_scalar(b_idx, &mut scratch);
            for &v in &scratch[..blen] {
                if v >= lo && v <= hi {
                    count += 1;
                    sum += v;
                }
            }
        }
        (count, sum)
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
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.filtered_sum_f64_block_range_avx2(b_start, b_end, lo, hi) };
            }
        }
        let mut scratch = [0.0f64; ALP_VECTOR_LEN];
        let mut count = 0usize;
        let mut sum = 0.0f64;
        for b_idx in b_start..b_end {
            let blen = self.decode_block_f64_scalar(b_idx, &mut scratch);
            for &v in &scratch[..blen] {
                if v >= lo && v <= hi {
                    count += 1;
                    sum += v;
                }
            }
        }
        (count, sum)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn filtered_sum_f64_block_range_avx2(
        &self,
        b_start: usize,
        b_end: usize,
        lo: f64,
        hi: f64,
    ) -> (usize, f64) {
        let mut scratch = AlignedF64Vec1024([0.0; ALP_VECTOR_LEN]);
        let vlo = _mm256_set1_pd(lo);
        let vhi = _mm256_set1_pd(hi);
        let mut count = 0usize;
        let mut total_sum = 0.0f64;

        for b_idx in b_start..b_end {
            let blen = self.decode_block_f64_avx2(b_idx, &mut scratch.0);
            let p = scratch.0.as_ptr();
            let mut c_vec = _mm256_setzero_si256();
            let mut s_vec = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 4 <= blen {
                let v = _mm256_load_pd(p.add(i));
                let ge = _mm256_cmp_pd(v, vlo, _CMP_GE_OQ);
                let le = _mm256_cmp_pd(v, vhi, _CMP_LE_OQ);
                let mask_pd = _mm256_and_pd(ge, le);
                s_vec = _mm256_add_pd(s_vec, _mm256_and_pd(v, mask_pd));
                c_vec = _mm256_sub_epi64(c_vec, _mm256_castpd_si256(mask_pd));
                i += 4;
            }
            let c_lo = _mm256_castsi256_si128(c_vec);
            let c_hi = _mm256_extracti128_si256(c_vec, 1);
            let cs = _mm_add_epi64(c_lo, c_hi);
            count += (_mm_cvtsi128_si64(cs) as usize) + (_mm_extract_epi64(cs, 1) as usize);

            let s_lo = _mm256_castpd256_pd128(s_vec);
            let s_hi = _mm256_extractf128_pd(s_vec, 1);
            let ss = _mm_add_pd(s_lo, s_hi);
            let mut bsum = _mm_cvtsd_f64(ss) + _mm_cvtsd_f64(_mm_unpackhi_pd(ss, ss));
            while i < blen {
                let v = *p.add(i);
                if v >= lo && v <= hi {
                    count += 1;
                    bsum += v;
                }
                i += 1;
            }
            total_sum += bsum;
        }
        (count, total_sum)
    }
}
