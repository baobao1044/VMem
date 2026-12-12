// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! FlashStream Layer 2 (v5): Integer-LUT Sampled Shannon Entropy Gate,
//! Shift-Invariant 64B-Overlapped 4-Lane AVX2 Split-Nibble Odess Similarity Sketch,
//! Delta-First Fine-Grained Byte/Block Delta Codec, Fast LZ4 Block Codec,
//! and 4-Way Interleaved Byte-Renormalized `rANS` Entropy Coding for `ColdArchive` streams.

use std::collections::HashMap;
use std::sync::OnceLock;

/// 3-super-feature Odess similarity fingerprint.
pub type OdessSketch = [u64; 3];

/// Representation chosen for a reduced chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PayloadKind {
    Raw,
    LzCompressed,
    DeltaCompressed { base_id: u32 },
    DeltaThenLz { base_id: u32 },
}

/// Output of the Layer 2 reduction pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct ReducedChunk {
    pub kind: PayloadKind,
    pub payload: Vec<u8>,
    pub original_len: usize,
    pub entropy: f32,
    pub sketch: OdessSketch,
}

// ---------------------------------------------------------------------------
// 1. Sampled Shannon Entropy Gate (Integer C*log2(C) Fixed-Point LUT)
// ---------------------------------------------------------------------------

const ENTROPY_SAMPLE_LIMIT: usize = 4096;
const LOG2_FIXED_SCALE: f64 = 65536.0;

static C_LOG2_C_LUT: OnceLock<Box<[u32; ENTROPY_SAMPLE_LIMIT + 1]>> = OnceLock::new();

#[inline]
fn get_c_log2_c_lut() -> &'static [u32; ENTROPY_SAMPLE_LIMIT + 1] {
    C_LOG2_C_LUT.get_or_init(|| {
        let mut table = Box::new([0u32; ENTROPY_SAMPLE_LIMIT + 1]);
        for c in 2..=ENTROPY_SAMPLE_LIMIT {
            let cf = c as f64;
            table[c] = (cf * cf.log2() * LOG2_FIXED_SCALE).round() as u32;
        }
        table
    })
}

/// Compute Shannon entropy H in `[0.0, 8.0]` bits/byte over up to 4096 sampled bytes
/// using an integer `c * log2(c)` lookup table (`0` runtime transcendental `log2` calls).
pub fn estimate_entropy(data: &[u8]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }

    let mut c0 = [0u32; 256];
    let mut c1 = [0u32; 256];
    let mut c2 = [0u32; 256];
    let mut c3 = [0u32; 256];
    let sample_count: usize;

    if data.len() <= ENTROPY_SAMPLE_LIMIT {
        sample_count = data.len();
        let mut chunks = data.chunks_exact(4);
        for q in &mut chunks {
            c0[q[0] as usize] += 1;
            c1[q[1] as usize] += 1;
            c2[q[2] as usize] += 1;
            c3[q[3] as usize] += 1;
        }
        for &b in chunks.remainder() {
            c0[b as usize] += 1;
        }
    } else {
        // Sample 16 evenly-spaced 256-byte cache-friendly bursts (4096 bytes total).
        sample_count = ENTROPY_SAMPLE_LIMIT;
        let span = data.len() - 256;
        for w in 0..16usize {
            let start = (((w as u64) * (span as u64)) / 15) as usize;
            let win = &data[start..start + 256];
            for q in win.chunks_exact(4) {
                c0[q[0] as usize] += 1;
                c1[q[1] as usize] += 1;
                c2[q[2] as usize] += 1;
                c3[q[3] as usize] += 1;
            }
        }
    }

    if sample_count <= 1 {
        return 0.0;
    }

    let lut = get_c_log2_c_lut();
    let mut sum_c_log2_c: u64 = 0;
    for i in 0..256 {
        let count = (c0[i] + c1[i] + c2[i] + c3[i]) as usize;
        if count > 1 {
            sum_c_log2_c += lut[count] as u64;
        }
    }

    let n_log2_n = lut[sample_count] as f64;
    let h = (n_log2_n - (sum_c_log2_c as f64)) / ((sample_count as f64) * LOG2_FIXED_SCALE);

    if h <= 0.0 {
        0.0
    } else if h >= 8.0 {
        8.0
    } else {
        h as f32
    }
}

// ---------------------------------------------------------------------------
// 2. Shift-Invariant 64B-Overlapped 4-Lane AVX2 Split-Nibble Odess Sketch
// ---------------------------------------------------------------------------

const NIB_LUT_LO: [u8; 16] = [
    0x6B, 0xC1, 0xBE, 0xE2, 0x2E, 0x40, 0x9F, 0x96,
    0xE9, 0x3D, 0x7E, 0x11, 0x73, 0x93, 0x17, 0x2A,
];

const NIB_LUT_HI: [u8; 16] = [
    0xAE, 0x2D, 0x8A, 0x57, 0x1E, 0x03, 0xAC, 0x9C,
    0x9E, 0xB7, 0x6F, 0xC4, 0x45, 0xAF, 0x8E, 0x51,
];

const LANE_SALT_LO: [u8; 8] = [0x0, 0x3, 0x6, 0x9, 0xC, 0xF, 0x5, 0xA];
const LANE_SALT_HI: [u8; 8] = [0xB, 0xE, 0x1, 0x4, 0x7, 0xA, 0xD, 0x2];

const GEAR_SPLIT_TABLE: [u64; 256] = generate_split_nibble_gear_table();

const fn generate_split_nibble_gear_table() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut b = 0usize;
    while b < 256 {
        let lo = (b as u8) & 0x0F;
        let hi = ((b as u8) >> 4) & 0x0F;
        let mut word_bytes = [0u8; 8];
        let mut k = 0usize;
        while k < 8 {
            let bl = NIB_LUT_LO[(lo ^ LANE_SALT_LO[k]) as usize];
            let bh = NIB_LUT_HI[(hi ^ LANE_SALT_HI[k]) as usize];
            word_bytes[k] = bl ^ bh;
            k += 1;
        }
        table[b] = u64::from_le_bytes(word_bytes);
        b += 1;
    }
    table
}

const TRANSFORM_A: [u64; 12] = [
    0xD6E8_FEB8_6659_FD93,
    0xA5A3_564E_27F8_862D,
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
    0xC6A4_A793_5BD1_E995,
    0xE703_7ED1_A0B4_28DB,
    0x8EBC_6AF0_9C88_C6E3,
    0x5899_65CC_7537_4CC3,
    0x1D8E_4E27_C47D_124F,
    0xEB44_ACC5_A57F_9A31,
    0xF398_B43D_2B71_C917,
];

const TRANSFORM_B: [u64; 12] = [
    0x243F_6A88_85A3_08D3,
    0x1319_8A2E_0370_7344,
    0xA409_3822_299F_31D0,
    0x082E_FA98_EC4E_6C89,
    0x4528_21E6_38D0_1377,
    0xBE54_66CF_34E9_0C6C,
    0xC0AC_29B7_C97C_50DD,
    0x3F84_D5B5_B547_0917,
    0x9216_D5D9_8979_FB1B,
    0xD131_0BA6_98DF_B5AC,
    0x2FFD_72DB_D01A_DFB7,
    0xB8E1_AFED_6A26_7E96,
];

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline(always)]
fn update_odess_mins(fp: u64, mins: &mut [u64; 12]) {
    for j in 0..12 {
        let val = fp.wrapping_mul(TRANSFORM_A[j]).wrapping_add(TRANSFORM_B[j]);
        if val < mins[j] {
            mins[j] = val;
        }
    }
}

#[inline]
fn finalize_odess_sketch(mins: &[u64; 12]) -> OdessSketch {
    let mut sketch = [0u64; 3];
    for s in 0..3 {
        let base = s * 4;
        let mut h = 0x517C_C1B7_2722_0A95_u64;
        for k in 0..4 {
            h = mix64(h ^ mins[base + k]);
        }
        sketch[s] = h;
    }
    sketch
}

/// Scalar reference for shift-invariant 64B-window Gear-XOR Odess similarity sketch.
///
/// Because `fp = (fp << 1) ^ GEAR_SPLIT_TABLE[b]` over GF(2)^64 shifts out bit 64 after
/// exactly 64 steps with zero carry propagation, every sampled position `t >= 63` depends
/// exclusively on the 64-byte sliding window `data[t - 63 ..= t]` (`100%` shift-invariant).
pub fn compute_sketch_scalar(data: &[u8]) -> OdessSketch {
    if data.is_empty() {
        return [0, 0, 0];
    }

    let mut mins = [u64::MAX; 12];
    let mut fp: u64 = 0;
    let mut sampled = false;

    if data.len() < 128 {
        for &b in data {
            fp = (fp << 1) ^ GEAR_SPLIT_TABLE[b as usize];
            sampled = true;
            update_odess_mins(fp, &mut mins);
        }
    } else {
        // Warm up exact 63-byte sliding window before sampling at 1/32 rate.
        for &b in &data[..63] {
            fp = (fp << 1) ^ GEAR_SPLIT_TABLE[b as usize];
        }
        for &b in &data[63..] {
            fp = (fp << 1) ^ GEAR_SPLIT_TABLE[b as usize];
            if (fp & 0x1F) == 0 {
                sampled = true;
                update_odess_mins(fp, &mut mins);
            }
        }
    }

    if !sampled {
        for j in 0..12 {
            mins[j] = fp.wrapping_mul(TRANSFORM_A[j]).wrapping_add(TRANSFORM_B[j]);
        }
    }

    finalize_odess_sketch(&mins)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn compute_sketch_avx2(data: &[u8]) -> OdessSketch {
    use std::arch::x86_64::*;

    let rem = data.len().saturating_sub(63);
    if data.len() < 128 || rem < 256 {
        return compute_sketch_scalar(data);
    }

    let per_lane = (rem / 4) & !7; // multiple of 8 bytes >= 64
    let s0 = 63usize;
    let s1 = 63 + per_lane;
    let s2 = 63 + 2 * per_lane;
    let s3 = 63 + 3 * per_lane;

    let ptr = data.as_ptr();
    let lut_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(NIB_LUT_LO.as_ptr() as *const __m128i));
    let lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(NIB_LUT_HI.as_ptr() as *const __m128i));
    let salt_lo = _mm256_set1_epi64x(u64::from_le_bytes(LANE_SALT_LO) as i64);
    let salt_hi = _mm256_set1_epi64x(u64::from_le_bytes(LANE_SALT_HI) as i64);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let sample_mask = _mm256_set1_epi64x(0x1F);
    let zero = _mm256_setzero_si256();

    // Broadcast masks replicating byte `step` (0..8) of each 64-bit lane inside each 128-bit half.
    let bcast_masks: [__m256i; 8] = [
        _mm256_set_epi64x(0x0808_0808_0808_0808, 0x0000_0000_0000_0000, 0x0808_0808_0808_0808, 0x0000_0000_0000_0000),
        _mm256_set_epi64x(0x0909_0909_0909_0909, 0x0101_0101_0101_0101, 0x0909_0909_0909_0909, 0x0101_0101_0101_0101),
        _mm256_set_epi64x(0x0A0A_0A0A_0A0A_0A0A, 0x0202_0202_0202_0202, 0x0A0A_0A0A_0A0A_0A0A, 0x0202_0202_0202_0202),
        _mm256_set_epi64x(0x0B0B_0B0B_0B0B_0B0B, 0x0303_0303_0303_0303, 0x0B0B_0B0B_0B0B_0B0B, 0x0303_0303_0303_0303),
        _mm256_set_epi64x(0x0C0C_0C0C_0C0C_0C0C, 0x0404_0404_0404_0404, 0x0C0C_0C0C_0C0C_0C0C, 0x0404_0404_0404_0404),
        _mm256_set_epi64x(0x0D0D_0D0D_0D0D_0D0D, 0x0505_0505_0505_0505, 0x0D0D_0D0D_0D0D_0D0D, 0x0505_0505_0505_0505),
        _mm256_set_epi64x(0x0E0E_0E0E_0E0E_0E0E, 0x0606_0606_0606_0606, 0x0E0E_0E0E_0E0E_0E0E, 0x0606_0606_0606_0606),
        _mm256_set_epi64x(0x0F0F_0F0F_0F0F_0F0F, 0x0707_0707_0707_0707, 0x0F0F_0F0F_0F0F_0F0F, 0x0707_0707_0707_0707),
    ];

    let mut fp_vec = _mm256_setzero_si256();

    // 1. Parallel 63-byte warmup across all 4 lanes simultaneously: [s_l - 63 .. s_l).
    // 7 blocks of 8 bytes = 56 bytes, plus 7 single-byte steps = 63 bytes exact.
    let mut w_off = 0usize;
    while w_off + 8 <= 63 {
        let w0 = u64::from_le_bytes(*(ptr.add(s0 - 63 + w_off) as *const [u8; 8])) as i64;
        let w1 = u64::from_le_bytes(*(ptr.add(s1 - 63 + w_off) as *const [u8; 8])) as i64;
        let w2 = u64::from_le_bytes(*(ptr.add(s2 - 63 + w_off) as *const [u8; 8])) as i64;
        let w3 = u64::from_le_bytes(*(ptr.add(s3 - 63 + w_off) as *const [u8; 8])) as i64;
        let words = _mm256_set_epi64x(w3, w2, w1, w0);

        for step in 0..8 {
            let b_rep = _mm256_shuffle_epi8(words, bcast_masks[step]);
            let lo = _mm256_xor_si256(_mm256_and_si256(b_rep, mask_0f), salt_lo);
            let hi = _mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(b_rep, 4), mask_0f), salt_hi);
            let g = _mm256_xor_si256(_mm256_shuffle_epi8(lut_lo, lo), _mm256_shuffle_epi8(lut_hi, hi));
            fp_vec = _mm256_xor_si256(_mm256_slli_epi64(fp_vec, 1), g);
        }
        w_off += 8;
    }
    while w_off < 63 {
        let b0 = *ptr.add(s0 - 63 + w_off) as i64;
        let b1 = *ptr.add(s1 - 63 + w_off) as i64;
        let b2 = *ptr.add(s2 - 63 + w_off) as i64;
        let b3 = *ptr.add(s3 - 63 + w_off) as i64;
        let words = _mm256_set_epi64x(b3, b2, b1, b0);
        let b_rep = _mm256_shuffle_epi8(words, bcast_masks[0]);
        let lo = _mm256_xor_si256(_mm256_and_si256(b_rep, mask_0f), salt_lo);
        let hi = _mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(b_rep, 4), mask_0f), salt_hi);
        let g = _mm256_xor_si256(_mm256_shuffle_epi8(lut_lo, lo), _mm256_shuffle_epi8(lut_hi, hi));
        fp_vec = _mm256_xor_si256(_mm256_slli_epi64(fp_vec, 1), g);
        w_off += 1;
    }

    // 2. Main 4-lane parallel sampling pass over `per_lane` positions per lane (`4 * per_lane` bytes).
    let mut mins = [u64::MAX; 12];
    let mut sampled = false;
    let mut off = 0usize;

    while off < per_lane {
        let w0 = u64::from_le_bytes(*(ptr.add(s0 + off) as *const [u8; 8])) as i64;
        let w1 = u64::from_le_bytes(*(ptr.add(s1 + off) as *const [u8; 8])) as i64;
        let w2 = u64::from_le_bytes(*(ptr.add(s2 + off) as *const [u8; 8])) as i64;
        let w3 = u64::from_le_bytes(*(ptr.add(s3 + off) as *const [u8; 8])) as i64;
        let words = _mm256_set_epi64x(w3, w2, w1, w0);

        for step in 0..8 {
            let b_rep = _mm256_shuffle_epi8(words, bcast_masks[step]);
            let lo = _mm256_xor_si256(_mm256_and_si256(b_rep, mask_0f), salt_lo);
            let hi = _mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(b_rep, 4), mask_0f), salt_hi);
            let g = _mm256_xor_si256(_mm256_shuffle_epi8(lut_lo, lo), _mm256_shuffle_epi8(lut_hi, hi));
            fp_vec = _mm256_xor_si256(_mm256_slli_epi64(fp_vec, 1), g);

            let eq = _mm256_cmpeq_epi64(_mm256_and_si256(fp_vec, sample_mask), zero);
            let mut hit = _mm256_movemask_pd(_mm256_castsi256_pd(eq)) as u32;
            if hit != 0 {
                sampled = true;
                let mut fps = [0u64; 4];
                _mm256_storeu_si256(fps.as_mut_ptr() as *mut __m256i, fp_vec);
                while hit != 0 {
                    let lane = hit.trailing_zeros() as usize;
                    update_odess_mins(fps[lane], &mut mins);
                    hit &= hit - 1;
                }
            }
        }
        off += 8;
    }

    // 3. Finish remaining `< 32` tail bytes sequentially starting seamlessly from Lane 3's final `fp`.
    let mut final_lanes = [0u64; 4];
    _mm256_storeu_si256(final_lanes.as_mut_ptr() as *mut __m256i, fp_vec);
    let mut fp = final_lanes[3];
    let tail_start = s3 + per_lane;
    for &b in &data[tail_start..] {
        fp = (fp << 1) ^ GEAR_SPLIT_TABLE[b as usize];
        if (fp & 0x1F) == 0 {
            sampled = true;
            update_odess_mins(fp, &mut mins);
        }
    }

    if !sampled {
        for j in 0..12 {
            mins[j] = fp.wrapping_mul(TRANSFORM_A[j]).wrapping_add(TRANSFORM_B[j]);
        }
    }

    finalize_odess_sketch(&mins)
}

/// Compute a shift-invariant Odess-style 3-super-feature similarity sketch over `data`
/// (4-lane AVX2 Split-Nibble SIMD when available, bit-identical to `compute_sketch_scalar`).
pub fn compute_sketch(data: &[u8]) -> OdessSketch {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { compute_sketch_avx2(data) };
        }
    }
    compute_sketch_scalar(data)
}

/// Index mapping Odess super-features to base chunk IDs.
#[derive(Debug, Clone, Default)]
pub struct SimilarityIndex {
    tables: [HashMap<u64, u32>; 3],
}

impl SimilarityIndex {
    pub fn new() -> Self {
        Self {
            tables: [HashMap::new(), HashMap::new(), HashMap::new()],
        }
    }

    /// Insert a base chunk's 3 super-features into the index.
    pub fn insert(&mut self, base_id: u32, sketch: OdessSketch) {
        for i in 0..3 {
            self.tables[i].insert(sketch[i], base_id);
        }
    }

    /// Remove a base chunk's 3 super-features if they still point to `base_id` (used for bounded LRU eviction).
    pub fn remove_if_matches(&mut self, base_id: u32, sketch: &OdessSketch) {
        for i in 0..3 {
            if self.tables[i].get(&sketch[i]) == Some(&base_id) {
                self.tables[i].remove(&sketch[i]);
            }
        }
    }

    /// Find a similar base chunk ID sharing at least one super-feature.
    pub fn find_similar(&self, sketch: &OdessSketch) -> Option<u32> {
        let mut hits = [None; 3];
        for i in 0..3 {
            hits[i] = self.tables[i].get(&sketch[i]).copied();
        }
        if let Some(a) = hits[0] {
            if hits[1] == Some(a) || hits[2] == Some(a) {
                return Some(a);
            }
        }
        if let Some(b) = hits[1] {
            if hits[2] == Some(b) {
                return Some(b);
            }
        }
        hits[0].or(hits[1]).or(hits[2])
    }
}

// ---------------------------------------------------------------------------
// 3. Varint Helpers (for Delta & DeltaThenLz headers)
// ---------------------------------------------------------------------------

#[inline]
fn write_varint(out: &mut Vec<u8>, mut val: usize) {
    while val >= 0x80 {
        out.push(((val as u8) & 0x7F) | 0x80);
        val >>= 7;
    }
    out.push(val as u8);
}

#[inline]
fn read_varint(input: &[u8], pos: &mut usize) -> Result<usize, String> {
    let mut result: usize = 0;
    let mut shift: u32 = 0;
    loop {
        if *pos >= input.len() {
            return Err("unexpected EOF while reading varint".to_string());
        }
        let byte = input[*pos];
        *pos += 1;
        let low = (byte & 0x7F) as usize;
        if shift >= usize::BITS || (low.checked_shl(shift).is_none()) {
            return Err("varint overflow".to_string());
        }
        result |= low << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

// ---------------------------------------------------------------------------
// 4. Fine-Grained Byte/Block Delta Codec
// ---------------------------------------------------------------------------

const DELTA_MIN_MATCH: usize = 8;

#[inline(always)]
fn hash8(v: u64, shift: u32) -> usize {
    (v.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize
}

#[inline]
fn emit_delta_insert(out: &mut Vec<u8>, lit: &[u8]) {
    if lit.is_empty() {
        return;
    }
    if lit.len() <= 127 {
        out.push((lit.len() - 1) as u8);
    } else {
        out.push(0x7F);
        write_varint(out, lit.len());
    }
    out.extend_from_slice(lit);
}

#[inline]
fn emit_delta_copy(out: &mut Vec<u8>, offset: usize, len: usize) {
    debug_assert!(len >= DELTA_MIN_MATCH);
    let adj = len - DELTA_MIN_MATCH;
    if adj < 127 {
        out.push(0x80 | (adj as u8));
    } else {
        out.push(0xFF);
        write_varint(out, len);
    }
    write_varint(out, offset);
}

/// Encode `target` as copy/insert opcodes relative to `base`.
pub fn encode_delta(base: &[u8], target: &[u8]) -> Vec<u8> {
    if target.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(target.len() / 8 + 32);
    if base.len() < DELTA_MIN_MATCH || target.len() < DELTA_MIN_MATCH {
        emit_delta_insert(&mut out, target);
        return out;
    }

    let step = if base.len() <= 65536 {
        1
    } else {
        (base.len() / 65536).max(1)
    };
    let entries = (base.len() / step).max(1);
    let table_len = (entries * 2).next_power_of_two().clamp(256, 1 << 18);
    let shift = 64 - table_len.trailing_zeros();
    let mut table = vec![u32::MAX; table_len];

    let mut b_pos = 0;
    let b_max = base.len().min(u32::MAX as usize);
    let b_limit = b_max - DELTA_MIN_MATCH;
    while b_pos <= b_limit {
        let v = u64::from_le_bytes(base[b_pos..b_pos + 8].try_into().unwrap());
        let h = hash8(v, shift);
        table[h] = b_pos as u32;
        b_pos += step;
    }

    let mut t_pos = 0;
    let mut lit_start = 0;
    let t_limit = target.len() - DELTA_MIN_MATCH;

    while t_pos <= t_limit {
        let v = u64::from_le_bytes(target[t_pos..t_pos + 8].try_into().unwrap());
        let h = hash8(v, shift);
        let cand = table[h];
        if cand != u32::MAX {
            let mut base_off = cand as usize;
            let cand_v = u64::from_le_bytes(base[base_off..base_off + 8].try_into().unwrap());
            if cand_v == v {
                let mut cur_t = t_pos;
                while base_off > 0 && cur_t > lit_start && base[base_off - 1] == target[cur_t - 1] {
                    base_off -= 1;
                    cur_t -= 1;
                }

                let mut match_len = t_pos - cur_t + DELTA_MIN_MATCH;
                while cur_t + match_len + 8 <= target.len()
                    && base_off + match_len + 8 <= base.len()
                {
                    let a = u64::from_le_bytes(
                        base[base_off + match_len..base_off + match_len + 8]
                            .try_into()
                            .unwrap(),
                    );
                    let b = u64::from_le_bytes(
                        target[cur_t + match_len..cur_t + match_len + 8]
                            .try_into()
                            .unwrap(),
                    );
                    if a == b {
                        match_len += 8;
                    } else {
                        match_len += ((a ^ b).trailing_zeros() / 8) as usize;
                        break;
                    }
                }
                while cur_t + match_len < target.len()
                    && base_off + match_len < base.len()
                    && base[base_off + match_len] == target[cur_t + match_len]
                {
                    match_len += 1;
                }

                emit_delta_insert(&mut out, &target[lit_start..cur_t]);
                emit_delta_copy(&mut out, base_off, match_len);

                t_pos = cur_t + match_len;
                lit_start = t_pos;
                continue;
            }
        }
        t_pos += 1;
    }

    if lit_start < target.len() {
        emit_delta_insert(&mut out, &target[lit_start..]);
    }

    out
}

/// Decode a delta stream produced by `encode_delta` against `base`.
pub fn decode_delta(base: &[u8], delta: &[u8]) -> Result<Vec<u8>, String> {
    if delta.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::with_capacity(delta.len() * 2);
    let mut pos = 0;

    while pos < delta.len() {
        let tag = delta[pos];
        pos += 1;
        if (tag & 0x80) == 0 {
            let len = if tag < 0x7F {
                (tag as usize) + 1
            } else {
                read_varint(delta, &mut pos)?
            };
            let end = pos
                .checked_add(len)
                .ok_or_else(|| "delta insert length overflow".to_string())?;
            if end > delta.len() {
                return Err("delta insert extends past end of delta buffer".to_string());
            }
            out.extend_from_slice(&delta[pos..end]);
            pos = end;
        } else {
            let small = tag & 0x7F;
            let len = if small < 0x7F {
                (small as usize) + DELTA_MIN_MATCH
            } else {
                read_varint(delta, &mut pos)?
            };
            let offset = read_varint(delta, &mut pos)?;
            let base_end = offset
                .checked_add(len)
                .ok_or_else(|| "delta copy offset+len overflow".to_string())?;
            if base_end > base.len() {
                return Err("delta copy extends past end of base buffer".to_string());
            }
            out.extend_from_slice(&base[offset..base_end]);
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// 5. 4-Way Interleaved Byte-Renormalized rANS Entropy Codec (ColdArchive)
// ---------------------------------------------------------------------------

const RANS_PROB_BITS: u32 = 12;
const RANS_PROB_SCALE: usize = 1 << RANS_PROB_BITS; // 4096
const RANS_L: u32 = 1u32 << 23;

// Disjoint framing prefix inside LzCompressed/DeltaThenLz:
// Every valid non-empty LZ4 block starts with >= 1 literal (`token >= 0x10`), so `[0x00, 0x00, b'R', mode]`
// is 100% disjoint from all valid LZ4 streams.
const COLD_RANS_MAGIC_0: u8 = 0x00;
const COLD_RANS_MAGIC_1: u8 = 0x00;
const COLD_RANS_MAGIC_2: u8 = b'R';
const COLD_MODE_RAW_RANS4: u8 = 1;
const COLD_MODE_LZ_RANS4: u8 = 2;

fn normalize_rans_freqs(data: &[u8]) -> (usize, u8, [u16; 256], [u16; 256]) {
    let mut raw = [0u32; 256];
    for &b in data {
        raw[b as usize] += 1;
    }

    let mut active = 0usize;
    let mut single_sym = 0u8;
    let mut max_sym = 0usize;
    let mut max_raw = 0u32;
    for (s, &cnt) in raw.iter().enumerate() {
        if cnt > 0 {
            active += 1;
            single_sym = s as u8;
            if cnt > max_raw {
                max_raw = cnt;
                max_sym = s;
            }
        }
    }

    let mut freq = [0u16; 256];
    let mut start = [0u16; 256];
    if active <= 1 {
        if active == 1 {
            freq[single_sym as usize] = RANS_PROB_SCALE as u16;
        }
        return (active, single_sym, freq, start);
    }

    let total = data.len() as u64;
    let mut sum = 0i32;
    for s in 0..256 {
        if raw[s] > 0 {
            let scaled = ((raw[s] as u64 * RANS_PROB_SCALE as u64) / total).max(1) as u16;
            freq[s] = scaled;
            sum += scaled as i32;
        }
    }

    let target = RANS_PROB_SCALE as i32;
    if sum < target {
        freq[max_sym] = (freq[max_sym] as i32 + (target - sum)) as u16;
    } else if sum > target {
        let mut excess = (sum - target) as usize;
        // Trim largest frequencies (> 1) proportionally/iteratively until exact sum == 4096.
        while excess > 0 {
            let mut best_s = usize::MAX;
            let mut best_f = 1u16;
            for s in 0..256 {
                if freq[s] > best_f {
                    best_f = freq[s];
                    best_s = s;
                }
            }
            if best_s == usize::MAX {
                break;
            }
            freq[best_s] -= 1;
            excess -= 1;
        }
    }

    let mut cum = 0u16;
    for s in 0..256 {
        start[s] = cum;
        cum = cum.wrapping_add(freq[s]);
    }
    debug_assert_eq!(cum as usize, RANS_PROB_SCALE);

    (active, single_sym, freq, start)
}

/// Compress `data` using a 4-Way Interleaved Byte-Renormalized `rANS` entropy coder (`M = 4096`).
pub fn compress_rans4(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }

    let (active, single_sym, freq, start) = normalize_rans_freqs(data);
    if active == 1 {
        return vec![0x00, single_sym];
    }

    let mut bitmap = [0u8; 32];
    for s in 0..256 {
        if freq[s] > 0 {
            bitmap[s >> 3] |= 1u8 << (s & 7);
        }
    }

    let mut out = Vec::with_capacity(64 + (data.len() * 3) / 4);
    out.push(0x01); // multi-symbol 4-way rANS tag
    out.extend_from_slice(&bitmap);
    for s in 0..256 {
        let f = freq[s];
        if f > 0 {
            if f < 128 {
                out.push(f as u8);
            } else {
                out.push(0x80 | ((f >> 8) as u8));
                out.push((f & 0xFF) as u8);
            }
        }
    }

    let mut state = [RANS_L; 4];
    let mut rev_stream = Vec::with_capacity(data.len());

    for i in (0..data.len()).rev() {
        let lane = i & 3;
        let s = data[i] as usize;
        let f = freq[s] as u32;
        let st = start[s] as u32;
        let x_max = ((RANS_L >> RANS_PROB_BITS) << 8) * f;
        let mut x = state[lane];
        while x >= x_max {
            rev_stream.push((x & 0xFF) as u8);
            x >>= 8;
        }
        state[lane] = ((x / f) << RANS_PROB_BITS) + (x % f) + st;
    }

    for &x in &state {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &b in rev_stream.iter().rev() {
        out.push(b);
    }

    out
}

/// Decompress a 4-Way Interleaved `rANS` block produced by [`compress_rans4`].
pub fn decompress_rans4(compressed: &[u8], original_len: usize) -> Result<Vec<u8>, String> {
    if original_len == 0 {
        if compressed.is_empty() {
            return Ok(Vec::new());
        }
        return Err("non-empty rANS4 payload for zero-length output".to_string());
    }
    if compressed.len() < 2 {
        return Err("truncated rANS4 header".to_string());
    }

    match compressed[0] {
        0x00 => {
            if compressed.len() != 2 {
                return Err("invalid rANS4 constant RLE frame length".to_string());
            }
            if original_len > 256 * 1024 * 1024 {
                return Err("rANS4 RLE output exceeds 256 MiB chunk safety limit".to_string());
            }
            Ok(vec![compressed[1]; original_len])
        }
        0x01 => {
            if compressed.len() < 1 + 32 + 2 + 16 {
                return Err("truncated rANS4 table header".to_string());
            }
            if original_len > compressed.len().saturating_mul(24_576)
                || original_len > 256 * 1024 * 1024
            {
                return Err("corrupt rANS4 original_len exceeds theoretical coder bound".to_string());
            }
            let bitmap = &compressed[1..33];
            let mut pos = 33usize;
            // Packed 16 KiB L1 decode table: bits 0..8 = sym, bits 8..20 = freq, bits 20..32 = start
            let mut lut = [0u32; RANS_PROB_SCALE];
            let mut cum = 0usize;
            let mut active = 0usize;

            for s in 0..256usize {
                if (bitmap[s >> 3] & (1u8 << (s & 7))) != 0 {
                    if pos >= compressed.len() {
                        return Err("unexpected EOF in rANS4 frequency table".to_string());
                    }
                    let b0 = compressed[pos];
                    pos += 1;
                    let f = if (b0 & 0x80) == 0 {
                        b0 as usize
                    } else {
                        if pos >= compressed.len() {
                            return Err("unexpected EOF in rANS4 2-byte frequency".to_string());
                        }
                        let b1 = compressed[pos];
                        pos += 1;
                        (((b0 & 0x7F) as usize) << 8) | (b1 as usize)
                    };
                    if f == 0 || f >= RANS_PROB_SCALE || cum + f > RANS_PROB_SCALE {
                        return Err("corrupt rANS4 symbol frequency".to_string());
                    }
                    let entry = (s as u32) | ((f as u32) << 8) | ((cum as u32) << 20);
                    lut[cum..cum + f].fill(entry);
                    cum += f;
                    active += 1;
                }
            }

            if active < 2 || cum != RANS_PROB_SCALE {
                return Err("rANS4 frequency sum != 4096".to_string());
            }
            if pos + 16 > compressed.len() {
                return Err("truncated rANS4 initial 4-way state".to_string());
            }

            let mut x0 = u32::from_le_bytes(compressed[pos..pos + 4].try_into().unwrap());
            let mut x1 = u32::from_le_bytes(compressed[pos + 4..pos + 8].try_into().unwrap());
            let mut x2 = u32::from_le_bytes(compressed[pos + 8..pos + 12].try_into().unwrap());
            let mut x3 = u32::from_le_bytes(compressed[pos + 12..pos + 16].try_into().unwrap());
            pos += 16;

            if x0 < RANS_L || x1 < RANS_L || x2 < RANS_L || x3 < RANS_L {
                return Err("invalid rANS4 initial state below RANS_L".to_string());
            }

            let mut out = vec![0u8; original_len];
            let mut out_idx = 0usize;

            macro_rules! renorm {
                ($x:ident) => {
                    while $x < RANS_L {
                        if pos >= compressed.len() {
                            return Err("unexpected EOF during rANS4 renormalization".to_string());
                        }
                        $x = ($x << 8) | (compressed[pos] as u32);
                        pos += 1;
                    }
                };
            }

            while out_idx + 4 <= original_len {
                let e0 = lut[(x0 & 0xFFF) as usize];
                let e1 = lut[(x1 & 0xFFF) as usize];
                let e2 = lut[(x2 & 0xFFF) as usize];
                let e3 = lut[(x3 & 0xFFF) as usize];

                out[out_idx] = (e0 & 0xFF) as u8;
                out[out_idx + 1] = (e1 & 0xFF) as u8;
                out[out_idx + 2] = (e2 & 0xFF) as u8;
                out[out_idx + 3] = (e3 & 0xFF) as u8;

                x0 = ((e0 >> 8) & 0xFFF) * (x0 >> 12) + (x0 & 0xFFF) - (e0 >> 20);
                x1 = ((e1 >> 8) & 0xFFF) * (x1 >> 12) + (x1 & 0xFFF) - (e1 >> 20);
                x2 = ((e2 >> 8) & 0xFFF) * (x2 >> 12) + (x2 & 0xFFF) - (e2 >> 20);
                x3 = ((e3 >> 8) & 0xFFF) * (x3 >> 12) + (x3 & 0xFFF) - (e3 >> 20);

                renorm!(x0);
                renorm!(x1);
                renorm!(x2);
                renorm!(x3);

                out_idx += 4;
            }

            let mut state = [x0, x1, x2, x3];
            while out_idx < original_len {
                let lane = out_idx & 3;
                let mut x = state[lane];
                let e = lut[(x & 0xFFF) as usize];
                out[out_idx] = (e & 0xFF) as u8;
                x = ((e >> 8) & 0xFFF) * (x >> 12) + (x & 0xFFF) - (e >> 20);
                renorm!(x);
                state[lane] = x;
                out_idx += 1;
            }

            if pos != compressed.len() || state != [RANS_L; 4] {
                return Err("corrupt rANS4 trailing stream or non-terminal state".to_string());
            }

            Ok(out)
        }
        other => Err(format!("unknown rANS4 frame tag: {other:#04x}")),
    }
}

// ---------------------------------------------------------------------------
// 6. Fast Pure-Rust LZ4-style Block Codec (+ Transparent Cold rANS4 Unpack)
// ---------------------------------------------------------------------------

const LZ_HASH_LOG: usize = 12;
const LZ_HASH_SIZE: usize = 1 << LZ_HASH_LOG;
const LZ_MIN_MATCH: usize = 4;
const LZ_LAST_LITERALS: usize = 5;
const LZ_MF_LIMIT: usize = 12;
const LZ_MAX_DISTANCE: usize = 65535;
const LZ_SKIP_TRIGGER: usize = 6;

#[inline(always)]
fn lz_hash4(v: u32) -> usize {
    (v.wrapping_mul(2654435761_u32) >> (32 - LZ_HASH_LOG)) as usize
}

#[inline]
fn write_lz_ext_len(out: &mut Vec<u8>, mut len: usize) {
    while len >= 255 {
        out.push(255);
        len -= 255;
    }
    out.push(len as u8);
}

#[inline]
fn read_lz_ext_len(input: &[u8], pos: &mut usize) -> Result<usize, String> {
    let mut total: usize = 0;
    loop {
        if *pos >= input.len() {
            return Err("unexpected EOF in LZ extended length".to_string());
        }
        let b = input[*pos];
        *pos += 1;
        total = total
            .checked_add(b as usize)
            .ok_or_else(|| "LZ length overflow".to_string())?;
        if b != 255 {
            return Ok(total);
        }
    }
}

/// Compress `data` using a fast LZ4-style block format.
pub fn compress_lz(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(data.len() + (data.len() / 255) + 16);

    if data.len() < LZ_MF_LIMIT {
        let lit_len = data.len();
        if lit_len >= 15 {
            out.push(0xF0);
            write_lz_ext_len(&mut out, lit_len - 15);
        } else {
            out.push((lit_len as u8) << 4);
        }
        out.extend_from_slice(data);
        return out;
    }

    let mut table = [0u32; LZ_HASH_SIZE];
    let mut anchor: usize = 0;
    let mut ip: usize = 1;
    let mf_limit = data.len() - LZ_MF_LIMIT;
    let match_limit = data.len() - LZ_LAST_LITERALS;

    let v0 = u32::from_le_bytes(data[0..4].try_into().unwrap());
    table[lz_hash4(v0)] = 0;

    'outer: while ip <= mf_limit {
        let mut step: usize = 1;
        let mut search_match_nb: usize = 1 << LZ_SKIP_TRIGGER;
        let mut cand: usize;

        loop {
            let v = u32::from_le_bytes(data[ip..ip + 4].try_into().unwrap());
            let h = lz_hash4(v);
            cand = table[h] as usize;
            table[h] = ip as u32;

            if cand < ip && (ip - cand) <= LZ_MAX_DISTANCE {
                let cv = u32::from_le_bytes(data[cand..cand + 4].try_into().unwrap());
                if cv == v {
                    break;
                }
            }

            ip += step;
            step = search_match_nb >> LZ_SKIP_TRIGGER;
            search_match_nb += 1;
            if ip > mf_limit {
                break 'outer;
            }
        }

        while ip > anchor && cand > 0 && data[ip - 1] == data[cand - 1] {
            ip -= 1;
            cand -= 1;
        }

        let mut offset = ip - cand;

        let lit_len = ip - anchor;
        let mut token_idx = out.len();
        out.push(0);
        if lit_len >= 15 {
            out[token_idx] = 0xF0;
            write_lz_ext_len(&mut out, lit_len - 15);
        } else {
            out[token_idx] = (lit_len as u8) << 4;
        }
        out.extend_from_slice(&data[anchor..ip]);

        loop {
            out.extend_from_slice(&(offset as u16).to_le_bytes());

            let mut match_end = ip + LZ_MIN_MATCH;
            let mut cand_end = cand + LZ_MIN_MATCH;

            while match_end + 8 <= match_limit {
                let a = u64::from_le_bytes(data[match_end..match_end + 8].try_into().unwrap());
                let b = u64::from_le_bytes(data[cand_end..cand_end + 8].try_into().unwrap());
                if a == b {
                    match_end += 8;
                    cand_end += 8;
                } else {
                    let common = ((a ^ b).trailing_zeros() / 8) as usize;
                    match_end += common;
                    cand_end += common;
                    break;
                }
            }
            while match_end < match_limit && data[match_end] == data[cand_end] {
                match_end += 1;
                cand_end += 1;
            }

            let match_len_adj = (match_end - ip) - LZ_MIN_MATCH;
            if match_len_adj >= 15 {
                out[token_idx] |= 0x0F;
                write_lz_ext_len(&mut out, match_len_adj - 15);
            } else {
                out[token_idx] |= match_len_adj as u8;
            }

            ip = match_end;
            anchor = ip;
            if ip > mf_limit {
                break 'outer;
            }

            let v_prev = u32::from_le_bytes(data[ip - 2..ip + 2].try_into().unwrap());
            table[lz_hash4(v_prev)] = (ip - 2) as u32;

            let v_next = u32::from_le_bytes(data[ip..ip + 4].try_into().unwrap());
            let h_next = lz_hash4(v_next);
            let next_cand = table[h_next] as usize;
            table[h_next] = ip as u32;
            if next_cand < ip && (ip - next_cand) <= LZ_MAX_DISTANCE {
                let cv_next = u32::from_le_bytes(data[next_cand..next_cand + 4].try_into().unwrap());
                if cv_next == v_next {
                    token_idx = out.len();
                    out.push(0);
                    cand = next_cand;
                    offset = ip - cand;
                    continue;
                }
            }
            break;
        }

        ip += 1;
    }

    let last_lits = data.len() - anchor;
    if last_lits >= 15 {
        out.push(0xF0);
        write_lz_ext_len(&mut out, last_lits - 15);
    } else {
        out.push((last_lits as u8) << 4);
    }
    out.extend_from_slice(&data[anchor..]);

    out
}

/// Compress `data` for `ColdArchive` streams by cascading `LZ4` and 4-way interleaved `rANS`,
/// picking whichever of `LZ4`, `rANS4(data)`, or `rANS4(LZ4(data))` yields the smallest payload.
pub fn compress_cold_archive(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }

    let lz = compress_lz(data);
    let mut best = lz;

    // 1. Cascaded LZ4 -> 4-way rANS (Zstd/LZFSE style entropy post-stage on LZ4 tokens/literals)
    if best.len() >= 32 {
        let lz_rans = compress_rans4(&best);
        let mut framed = Vec::with_capacity(9 + lz_rans.len());
        framed.extend_from_slice(&[
            COLD_RANS_MAGIC_0,
            COLD_RANS_MAGIC_1,
            COLD_RANS_MAGIC_2,
            COLD_MODE_LZ_RANS4,
        ]);
        write_varint(&mut framed, best.len());
        framed.extend_from_slice(&lz_rans);
        if framed.len() < best.len() {
            best = framed;
        }
    }

    // 2. Direct 4-way rANS on skewed low-match byte distributions (e.g. quantized weights / telemetry)
    if data.len() >= 32 && best.len() * 2 > data.len() {
        let raw_rans = compress_rans4(data);
        if 4 + raw_rans.len() < best.len() {
            let mut framed = Vec::with_capacity(4 + raw_rans.len());
            framed.extend_from_slice(&[
                COLD_RANS_MAGIC_0,
                COLD_RANS_MAGIC_1,
                COLD_RANS_MAGIC_2,
                COLD_MODE_RAW_RANS4,
            ]);
            framed.extend_from_slice(&raw_rans);
            best = framed;
        }
    }

    best
}

fn decompress_lz_raw(compressed: &[u8], original_len: usize) -> Result<Vec<u8>, String> {
    // Upper-bound preallocation against untrusted `original_len` (each compressed byte can emit at most ~255 match bytes).
    let max_plausible = compressed.len().saturating_mul(260).saturating_add(64);
    if original_len > max_plausible {
        return Err("corrupt LZ original_len exceeds maximum possible expansion".to_string());
    }
    let mut out = Vec::with_capacity(original_len);
    let mut src = 0;

    while src < compressed.len() {
        let token = compressed[src];
        src += 1;

        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            lit_len = lit_len
                .checked_add(read_lz_ext_len(compressed, &mut src)?)
                .ok_or_else(|| "LZ literal length overflow".to_string())?;
        }

        let lit_end = src
            .checked_add(lit_len)
            .ok_or_else(|| "LZ literal end overflow".to_string())?;
        if lit_end > compressed.len() {
            return Err("LZ literal extends past compressed buffer".to_string());
        }
        if out.len() + lit_len > original_len {
            return Err("LZ literal exceeds original_len".to_string());
        }
        out.extend_from_slice(&compressed[src..lit_end]);
        src = lit_end;

        if src == compressed.len() {
            break;
        }

        if src + 2 > compressed.len() {
            return Err("LZ truncated match offset".to_string());
        }
        let offset = u16::from_le_bytes([compressed[src], compressed[src + 1]]) as usize;
        src += 2;

        if offset == 0 || offset > out.len() {
            return Err("LZ invalid match offset".to_string());
        }

        let mut match_len = (token & 0x0F) as usize + LZ_MIN_MATCH;
        if (token & 0x0F) == 15 {
            match_len = match_len
                .checked_add(read_lz_ext_len(compressed, &mut src)?)
                .ok_or_else(|| "LZ match length overflow".to_string())?;
        }

        if out.len() + match_len > original_len {
            return Err("LZ match exceeds original_len".to_string());
        }

        let start = out.len() - offset;
        if offset >= match_len {
            out.extend_from_within(start..start + match_len);
        } else {
            let mut copied = offset;
            out.extend_from_within(start..start + offset);
            while copied < match_len {
                let step = copied.min(match_len - copied);
                let cur_start = out.len() - copied;
                out.extend_from_within(cur_start..cur_start + step);
                copied += step;
            }
        }
    }

    if out.len() != original_len {
        return Err(format!(
            "LZ decompressed length mismatch: got {}, expected {}",
            out.len(),
            original_len
        ));
    }

    Ok(out)
}

/// Decompress an LZ4-style (or ColdArchive `LZ4 + 4-way rANS`) block.
pub fn decompress_lz(compressed: &[u8], original_len: usize) -> Result<Vec<u8>, String> {
    if original_len == 0 {
        if compressed.is_empty() {
            return Ok(Vec::new());
        }
        return Err("non-empty compressed payload for zero-length output".to_string());
    }

    if compressed.len() >= 4
        && compressed[0] == COLD_RANS_MAGIC_0
        && compressed[1] == COLD_RANS_MAGIC_1
        && compressed[2] == COLD_RANS_MAGIC_2
    {
        match compressed[3] {
            COLD_MODE_RAW_RANS4 => return decompress_rans4(&compressed[4..], original_len),
            COLD_MODE_LZ_RANS4 => {
                let mut pos = 4usize;
                let lz_len = read_varint(compressed, &mut pos)?;
                if lz_len > original_len.saturating_mul(2).saturating_add(64) {
                    return Err("corrupt ColdArchive intermediate LZ length".to_string());
                }
                let lz_bytes = decompress_rans4(&compressed[pos..], lz_len)?;
                return decompress_lz_raw(&lz_bytes, original_len);
            }
            _ => return Err("unknown ColdArchive rANS4 mode".to_string()),
        }
    }

    decompress_lz_raw(compressed, original_len)
}

// ---------------------------------------------------------------------------
// 7. Unified Reduction Pipeline (Zero-Duplicate Sketch + Delta-First + Cold rANS4)
// ---------------------------------------------------------------------------

/// Reduce a chunk using a **precomputed** [`OdessSketch`] (eliminating duplicate `compute_sketch` calls),
/// trying `encode_delta` BEFORE full-chunk `compress_lz(data)` when `base_lookup` exists, and optionally
/// enabling 4-way interleaved `rANS` entropy coding for `ColdArchive` streams (`cold_archive = true`).
pub fn reduce_chunk_with_sketch_cold(
    data: &[u8],
    sketch: OdessSketch,
    base_lookup: Option<(u32, &[u8])>,
    entropy_threshold: f32,
    cold_archive: bool,
) -> ReducedChunk {
    let entropy = estimate_entropy(data);
    let original_len = data.len();

    if data.is_empty() {
        return ReducedChunk {
            kind: PayloadKind::Raw,
            payload: Vec::new(),
            original_len: 0,
            entropy,
            sketch,
        };
    }

    // Entropy gate: if high entropy and no delta base applies, bypass compression immediately.
    if base_lookup.is_none() && entropy > entropy_threshold {
        return ReducedChunk {
            kind: PayloadKind::Raw,
            payload: data.to_vec(),
            original_len,
            entropy,
            sketch,
        };
    }

    let mut best_kind = PayloadKind::Raw;
    let mut best_payload: Option<Vec<u8>> = None;
    let mut best_len = data.len();

    // 1. Delta-FIRST fast path when a similarity/anchor base chunk is available!
    if let Some((base_id, base)) = base_lookup {
        let delta = encode_delta(base, data);
        if !delta.is_empty() {
            let delta_comp = if cold_archive {
                compress_cold_archive(&delta)
            } else {
                compress_lz(&delta)
            };
            let mut framed_len = 0usize;
            let mut tmp_varint = Vec::with_capacity(5);
            write_varint(&mut tmp_varint, delta.len());
            framed_len += tmp_varint.len() + delta_comp.len();

            if framed_len < delta.len() && framed_len < best_len {
                let mut framed = Vec::with_capacity(framed_len);
                framed.extend_from_slice(&tmp_varint);
                framed.extend_from_slice(&delta_comp);
                best_len = framed.len();
                best_kind = PayloadKind::DeltaThenLz { base_id };
                best_payload = Some(framed);
            } else if delta.len() < best_len {
                best_len = delta.len();
                best_kind = PayloadKind::DeltaCompressed { base_id };
                best_payload = Some(delta);
            }
        }
    }

    // 2. Only run full-chunk LZ / Cold-rANS4 if delta didn't already achieve >= 4x reduction!
    let delta_strong_hit = base_lookup.is_some() && best_len <= (data.len() / 4).max(64);
    if !delta_strong_hit && entropy <= entropy_threshold {
        let comp = if cold_archive {
            compress_cold_archive(data)
        } else {
            compress_lz(data)
        };
        if comp.len() < best_len {
            best_kind = PayloadKind::LzCompressed;
            best_payload = Some(comp);
        }
    }

    let payload = best_payload.unwrap_or_else(|| data.to_vec());
    ReducedChunk {
        kind: best_kind,
        payload,
        original_len,
        entropy,
        sketch,
    }
}

/// Reduce a chunk using a precomputed [`OdessSketch`] without recomputing `compute_sketch`.
#[inline]
pub fn reduce_chunk_with_sketch(
    data: &[u8],
    sketch: OdessSketch,
    base_lookup: Option<(u32, &[u8])>,
    entropy_threshold: f32,
) -> ReducedChunk {
    reduce_chunk_with_sketch_cold(data, sketch, base_lookup, entropy_threshold, false)
}

/// Reduce a chunk by selecting the smallest representation among
/// `Raw`, `LzCompressed`, `DeltaCompressed`, and `DeltaThenLz`, never expanding past `data.len()`.
pub fn reduce_chunk(
    data: &[u8],
    base_lookup: Option<(u32, &[u8])>,
    entropy_threshold: f32,
) -> ReducedChunk {
    let sketch = compute_sketch(data);
    reduce_chunk_with_sketch_cold(data, sketch, base_lookup, entropy_threshold, false)
}

/// Restore a chunk from its `PayloadKind` and payload bytes.
pub fn restore_chunk(
    kind: PayloadKind,
    payload: &[u8],
    original_len: usize,
    base_data: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    match kind {
        PayloadKind::Raw => {
            if payload.len() != original_len {
                return Err(format!(
                    "Raw payload length mismatch: got {}, expected {}",
                    payload.len(),
                    original_len
                ));
            }
            Ok(payload.to_vec())
        }
        PayloadKind::LzCompressed => decompress_lz(payload, original_len),
        PayloadKind::DeltaCompressed { .. } => {
            let base = base_data
                .ok_or_else(|| "missing base_data for DeltaCompressed".to_string())?;
            let out = decode_delta(base, payload)?;
            if out.len() != original_len {
                return Err(format!(
                    "DeltaCompressed restored length mismatch: got {}, expected {}",
                    out.len(),
                    original_len
                ));
            }
            Ok(out)
        }
        PayloadKind::DeltaThenLz { .. } => {
            let base =
                base_data.ok_or_else(|| "missing base_data for DeltaThenLz".to_string())?;
            let mut pos = 0;
            let delta_len = read_varint(payload, &mut pos)?;
            if delta_len > original_len.saturating_mul(2).saturating_add(64) {
                return Err("corrupt DeltaThenLz intermediate delta length".to_string());
            }
            let delta = decompress_lz(&payload[pos..], delta_len)?;
            let out = decode_delta(base, &delta)?;
            if out.len() != original_len {
                return Err(format!(
                    "DeltaThenLz restored length mismatch: got {}, expected {}",
                    out.len(),
                    original_len
                ));
            }
            Ok(out)
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn make_pseudo_random(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let v = xorshift64(&mut state).to_le_bytes();
            let take = (len - out.len()).min(8);
            out.extend_from_slice(&v[..take]);
        }
        out
    }

    fn make_source_code_buffer(len: usize) -> Vec<u8> {
        let sample = b"pub fn process_chunk(input: &[u8], threshold: f32) -> Result<Vec<u8>, String> {\n\
            let mut buffer = Vec::with_capacity(input.len());\n\
            if input.is_empty() { return Ok(buffer); }\n\
            for (idx, chunk) in input.chunks(64).enumerate() {\n\
                let hash = idx.wrapping_mul(0x9E37_79B9);\n\
                buffer.extend_from_slice(chunk);\n\
                if hash & 1 == 0 { buffer.push(b'\\n'); }\n\
            }\n\
            Ok(buffer)\n\
        }\n";
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let take = (len - out.len()).min(sample.len());
            out.extend_from_slice(&sample[..take]);
        }
        out
    }

    #[test]
    fn test_empty_one_byte_and_edge_buffers() {
        for buf in [
            vec![],
            vec![0x42],
            vec![0x00; 17],
            vec![0xAA; 4096],
            b"short".to_vec(),
            b"abcabcabcabc".to_vec(),
        ] {
            let reduced = reduce_chunk(&buf, None, 7.65);
            assert!(reduced.payload.len() <= buf.len());
            let restored = restore_chunk(reduced.kind, &reduced.payload, reduced.original_len, None)
                .expect("restore failed");
            assert_eq!(restored, buf);

            let lz = compress_lz(&buf);
            let lz_dec = decompress_lz(&lz, buf.len()).expect("lz decompress failed");
            assert_eq!(lz_dec, buf);

            let rans = compress_rans4(&buf);
            let rans_dec = decompress_rans4(&rans, buf.len()).expect("rans4 decompress failed");
            assert_eq!(rans_dec, buf);

            let delta = encode_delta(&buf, &buf);
            let delta_dec = decode_delta(&buf, &delta).expect("delta decode failed");
            assert_eq!(delta_dec, buf);
        }

        assert_eq!(estimate_entropy(&[]), 0.0);
        assert_eq!(estimate_entropy(&[0x7F; 1024]), 0.0);
        assert_eq!(compute_sketch(&[]), [0, 0, 0]);
    }

    #[test]
    fn test_odess_avx2_scalar_bit_identical_and_100pct_shift_invariant() {
        let raw = make_pseudo_random(70_000, 0xCAFE_F00D_1234_5678);
        for len in [
            0, 1, 15, 63, 64, 65, 127, 128, 129, 255, 318, 319, 320, 321, 511, 512, 519, 4096,
            16384, 32771, 65536, 69999,
        ] {
            let sl = &raw[..len];
            assert_eq!(
                compute_sketch(sl),
                compute_sketch_scalar(sl),
                "AVX2 vs scalar Odess sketch mismatch at len={len}"
            );
        }

        // Shift invariance check: prepending arbitrary bytes at offset 0 and trimming the tail
        // by a small amount must preserve the Odess super-features!
        let base = &raw[100..16484];
        let mut shifted = Vec::with_capacity(base.len() + 29);
        shifted.extend_from_slice(&[0xEE; 29]);
        shifted.extend_from_slice(base);
        let s_base = compute_sketch(base);
        let s_shift = compute_sketch(&shifted);
        let matches = (0..3).filter(|&i| s_base[i] == s_shift[i]).count();
        assert!(
            matches >= 2,
            "expected shift-invariant super-feature preservation, got {matches}/3 ({s_base:?} vs {s_shift:?})"
        );
    }

    #[test]
    fn test_4way_rans_and_cold_archive_cascade_beat_pure_lz() {
        // Skewed telemetry / quantized symbol stream + structured JSON where rANS4 / LZ4+rANS4 shines
        let mut skewed = Vec::with_capacity(32768);
        let mut st = 0x1122_3344_5566_7788u64;
        for i in 0..32768 {
            let r = (xorshift64(&mut st) & 0xFF) as u8;
            let sym = if r < 140 {
                0u8
            } else if r < 210 {
                1u8
            } else if r < 240 {
                2u8
            } else {
                3 + ((i as u8) & 7)
            };
            skewed.push(sym);
        }

        let lz_only = compress_lz(&skewed);
        let rans_only = compress_rans4(&skewed);
        assert_eq!(decompress_rans4(&rans_only, skewed.len()).unwrap(), skewed);

        let sk = compute_sketch(&skewed);
        let cold_red = reduce_chunk_with_sketch_cold(&skewed, sk, None, 7.65, true);
        assert!(
            cold_red.payload.len() < lz_only.len(),
            "ColdArchive 4-way rANS cascade ({} B) should beat pure LZ4 ({} B) on skewed stream",
            cold_red.payload.len(),
            lz_only.len()
        );
        let restored = restore_chunk(cold_red.kind, &cold_red.payload, cold_red.original_len, None)
            .expect("ColdArchive restore failed");
        assert_eq!(restored, skewed);

        // Odd tail lengths mod 4 for 4-way rANS
        for odd_len in [1, 2, 3, 4, 5, 6, 7, 13, 63, 64, 65, 1021, 4097] {
            let sub = &skewed[..odd_len];
            let c = compress_rans4(sub);
            let d = decompress_rans4(&c, odd_len).unwrap();
            assert_eq!(d, sub, "rANS4 odd tail mismatch at len={odd_len}");
        }

        // Extreme 4095:1 skew (1,000,000 bytes with 2 active symbols)
        let mut extreme = vec![0u8; 1_000_000];
        extreme[543_210] = 1;
        let ext_c = compress_rans4(&extreme);
        assert!(ext_c.len() < 200);
        assert_eq!(decompress_rans4(&ext_c, extreme.len()).unwrap(), extreme);
    }

    #[test]
    fn test_high_entropy_raw_bypass_zero_expansion() {
        let rand_buf = make_pseudo_random(64 * 1024, 0xDEAD_BEEF_CAFE_BABE);
        let h = estimate_entropy(&rand_buf);
        assert!(h > 7.65, "expected high entropy > 7.65, got {}", h);

        let reduced = reduce_chunk(&rand_buf, None, 7.65);
        assert_eq!(reduced.kind, PayloadKind::Raw);
        assert_eq!(reduced.payload.len(), rand_buf.len());
        assert_eq!(reduced.payload, rand_buf);

        let restored = restore_chunk(reduced.kind, &reduced.payload, reduced.original_len, None)
            .expect("raw restore failed");
        assert_eq!(restored, rand_buf);
    }

    #[test]
    fn test_similar_16kb_chunk_sketch_and_tiny_delta() {
        let base = make_pseudo_random(16 * 1024, 0x1234_5678_9ABC_DEF0);
        let mut target = base.clone();

        for i in 500..700 {
            target[i] ^= 0x5A;
        }
        for i in 5000..5150 {
            target[i] = target[i].wrapping_add(17);
        }
        for i in 12000..12140 {
            target[i] = 0xFF;
        }
        target.splice(8192..8192, [0x11; 13]);

        let base_sketch = compute_sketch(&base);
        let target_sketch = compute_sketch(&target);

        let mut index = SimilarityIndex::new();
        index.insert(42, base_sketch);
        assert_eq!(index.find_similar(&target_sketch), Some(42));

        let delta = encode_delta(&base, &target);
        assert!(
            delta.len() < 1024,
            "expected tiny delta < 1024 bytes for 97%-similar 16KB chunk, got {}",
            delta.len()
        );

        let decoded = decode_delta(&base, &delta).expect("decode_delta failed");
        assert_eq!(decoded, target);

        let reduced = reduce_chunk_with_sketch(&target, target_sketch, Some((42, &base)), 7.65);
        assert!(
            matches!(
                reduced.kind,
                PayloadKind::DeltaCompressed { base_id: 42 }
                    | PayloadKind::DeltaThenLz { base_id: 42 }
            ),
            "expected delta kind, got {:?}",
            reduced.kind
        );
        assert!(reduced.payload.len() < 1024);

        let restored = restore_chunk(
            reduced.kind,
            &reduced.payload,
            reduced.original_len,
            Some(&base),
        )
        .expect("restore_chunk failed");
        assert_eq!(restored, target);
    }

    #[test]
    fn test_source_code_compression_ratio_and_throughput() {
        let buf = make_source_code_buffer(4 * 1024 * 1024);
        let h = estimate_entropy(&buf);
        assert!(h < 6.0, "source code entropy should be < 6.0, got {}", h);

        let _ = compress_lz(&buf[..65536]);

        let t0 = Instant::now();
        let compressed = compress_lz(&buf);
        let comp_elapsed = t0.elapsed().as_secs_f64();

        let ratio = (buf.len() as f64) / (compressed.len() as f64);
        let comp_gb_s = (buf.len() as f64) / (1024.0 * 1024.0 * 1024.0) / comp_elapsed;

        let t1 = Instant::now();
        let decompressed = decompress_lz(&compressed, buf.len()).expect("lz decompress failed");
        let decomp_elapsed = t1.elapsed().as_secs_f64();
        let decomp_gb_s = (buf.len() as f64) / (1024.0 * 1024.0 * 1024.0) / decomp_elapsed;

        assert_eq!(decompressed, buf);
        assert!(
            ratio > 3.0,
            "expected source-code compression ratio > 3.0, got {:.2}",
            ratio
        );

        println!(
            "[delta-lz bench] source 4MB: ratio={:.2}x ({} -> {} bytes), comp={:.3} GB/s, decomp={:.3} GB/s",
            ratio,
            buf.len(),
            compressed.len(),
            comp_gb_s,
            decomp_gb_s
        );
    }

    #[test]
    fn test_corrupt_inputs_return_err_without_panic() {
        assert!(decompress_lz(&[0xFF], 100).is_err());
        assert!(decompress_lz(&[0x10, 0xAA, 0x00, 0x00], 10).is_err());
        assert!(decompress_lz(&[0x00, 0x00, b'R', 0x01, 0x01], 10).is_err());
        assert!(decompress_lz(&[0x00, 0x00, b'R', 0xFF], 10).is_err());
        assert!(decompress_rans4(&[0x01, 0x00], 16).is_err());
        assert!(decode_delta(b"abc", &[0x80, 0x00]).is_err());
        assert!(decode_delta(b"abc", &[0x05, 0x01, 0x02]).is_err());
        assert!(restore_chunk(
            PayloadKind::DeltaCompressed { base_id: 1 },
            b"x",
            1,
            None
        )
        .is_err());
        assert!(restore_chunk(
            PayloadKind::DeltaThenLz { base_id: 1 },
            b"x",
            1,
            None
        )
        .is_err());
        // Zip-bomb varint (32 GiB intermediate delta_len + 2-byte rANS RLE) must reject without OOM!
        let bomb_payload = [0xFF, 0xFF, 0xFF, 0xFF, 0x7F, 0x00, 0x00, b'R', 0x01, 0x00, 0x41];
        assert!(restore_chunk(
            PayloadKind::DeltaThenLz { base_id: 1 },
            &bomb_payload,
            16,
            Some(b"0123456789abcdef")
        )
        .is_err());
        assert!(decompress_lz(&[0xFF], usize::MAX / 2).is_err());
        assert!(decompress_rans4(&[0x00, 0x41], usize::MAX / 2).is_err());
    }
}
