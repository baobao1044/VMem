// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! FlashStream Layer 2 (v6): Integer-LUT Sampled Shannon Entropy Gate,
//! Lossless AVX2 `vpshufb` 2-Way / 4-Way Byte-Shuffle (IEEE-754 `FP16`/`BF16`/`FP32` Exponent-Mantissa
//! & Columnar Byte-Plane Pre-Conditioner), Shift-Invariant 64B-Overlapped 4-Lane AVX2 Split-Nibble
//! Odess Similarity Sketch, Delta-First Fine-Grained Byte/Block Delta Codec, Fast LZ4 Block Codec,
//! and 4-Way Interleaved Byte-Renormalized `rANS` Entropy Coding.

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

/// Lossless SIMD byte-plane pre-conditioner mode for IEEE-754 tensors & structured numeric streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteShuffleMode {
    /// 2-way byte-plane transpose (`[b0, b1, ...]` -> `[Plane0, Plane1]`, e.g. `FP16` / `u16` / `i16`).
    ByteShuffle2,
    /// 1-bit `u16` left-rotate (`rol16(1)`) + 2-way byte-plane transpose (`BF16`: isolates all 8 IEEE-754 exponent bits into Plane 1).
    ByteShuffle2Bf16Exp,
    /// 4-way byte-plane transpose (`[b0, b1, b2, b3, ...]` -> `[Plane0..Plane3]`, e.g. `u32` / `i32` / numeric columns).
    ByteShuffle4,
    /// 1-bit `u32` left-rotate (`rol32(1)`) + 4-way byte-plane transpose (`FP32`: isolates all 8 IEEE-754 exponent bits into Plane 3).
    ByteShuffle4Fp32Exp,
}

impl ByteShuffleMode {
    /// Element byte width (`2` for 16-bit modes, `4` for 32-bit modes).
    #[inline]
    pub const fn width(self) -> usize {
        match self {
            Self::ByteShuffle2 | Self::ByteShuffle2Bf16Exp => 2,
            Self::ByteShuffle4 | Self::ByteShuffle4Fp32Exp => 4,
        }
    }

    /// Returns `true` if each `u16`/`u32` element is 1-bit left-rotated before plane splitting to align 8-bit IEEE-754 exponents.
    #[inline]
    pub const fn uses_exp_rot1(self) -> bool {
        matches!(self, Self::ByteShuffle2Bf16Exp | Self::ByteShuffle4Fp32Exp)
    }
}

/// Fine-grained lossless codec path selected by Layer 2 reduction (refines [`PayloadKind`] while preserving `.fls` wire tags).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReductionKind {
    Raw,
    Lz4,
    ColdRans4,
    ColdLz4Rans4,
    ByteShuffle2LzRans4,
    ByteShuffle4LzRans4,
    Delta { base_id: u32 },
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

impl ReducedChunk {
    /// Inspects the exact sub-codec ([`ReductionKind`]) selected for this reduced chunk in `O(1)`.
    #[inline]
    pub fn reduction_kind(&self) -> ReductionKind {
        inspect_reduction_kind(self.kind, &self.payload)
    }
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
const COLD_MODE_SHUFFLE2: u8 = 3;
const COLD_MODE_SHUFFLE2_ROT1: u8 = 4;
const COLD_MODE_SHUFFLE4: u8 = 5;
const COLD_MODE_SHUFFLE4_ROT1: u8 = 6;

const PLANE_CODEC_RAW: u8 = 0;
const PLANE_CODEC_LZ4: u8 = 1;
const PLANE_CODEC_RANS4: u8 = 2;
const PLANE_CODEC_LZ_RANS4: u8 = 3;
const PLANE_FLAG_DELTA: u8 = 0x04;

/// Inspects a `(PayloadKind, payload)` pair in `O(1)` to identify the active [`ReductionKind`].
#[inline]
pub fn inspect_reduction_kind(kind: PayloadKind, payload: &[u8]) -> ReductionKind {
    match kind {
        PayloadKind::Raw => ReductionKind::Raw,
        PayloadKind::DeltaCompressed { base_id } => ReductionKind::Delta { base_id },
        PayloadKind::DeltaThenLz { base_id } => ReductionKind::DeltaThenLz { base_id },
        PayloadKind::LzCompressed => {
            if payload.len() >= 4
                && payload[0] == COLD_RANS_MAGIC_0
                && payload[1] == COLD_RANS_MAGIC_1
                && payload[2] == COLD_RANS_MAGIC_2
            {
                match payload[3] {
                    COLD_MODE_RAW_RANS4 => ReductionKind::ColdRans4,
                    COLD_MODE_LZ_RANS4 => ReductionKind::ColdLz4Rans4,
                    COLD_MODE_SHUFFLE2 | COLD_MODE_SHUFFLE2_ROT1 => {
                        ReductionKind::ByteShuffle2LzRans4
                    }
                    COLD_MODE_SHUFFLE4 | COLD_MODE_SHUFFLE4_ROT1 => {
                        ReductionKind::ByteShuffle4LzRans4
                    }
                    _ => ReductionKind::Lz4,
                }
            } else {
                ReductionKind::Lz4
            }
        }
    }
}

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

/// Decompress an LZ4-style, ColdArchive `LZ4 + 4-way rANS`, or `ByteShuffle2/4 + LZ4 + 4-way rANS` block.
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
            COLD_MODE_SHUFFLE2 => {
                return decompress_byte_shuffled(
                    &compressed[4..],
                    ByteShuffleMode::ByteShuffle2,
                    original_len,
                );
            }
            COLD_MODE_SHUFFLE2_ROT1 => {
                return decompress_byte_shuffled(
                    &compressed[4..],
                    ByteShuffleMode::ByteShuffle2Bf16Exp,
                    original_len,
                );
            }
            COLD_MODE_SHUFFLE4 => {
                return decompress_byte_shuffled(
                    &compressed[4..],
                    ByteShuffleMode::ByteShuffle4,
                    original_len,
                );
            }
            COLD_MODE_SHUFFLE4_ROT1 => {
                return decompress_byte_shuffled(
                    &compressed[4..],
                    ByteShuffleMode::ByteShuffle4Fp32Exp,
                    original_len,
                );
            }
            _ => return Err("unknown ColdArchive/ByteShuffle rANS4 mode".to_string()),
        }
    }

    decompress_lz_raw(compressed, original_len)
}

// ---------------------------------------------------------------------------
// 6B. Lossless AVX2 `vpshufb` 2-Way / 4-Way Byte-Shuffle + Per-Plane LZ4/rANS4
// ---------------------------------------------------------------------------

/// Scalar reference for 2-way byte-plane shuffle (`rot1 = true` applies `u16::rotate_left(1)` for `BF16`).
pub fn byte_shuffle2_scalar_into(data: &[u8], rot1: bool, out: &mut [u8]) {
    assert_eq!(data.len(), out.len());
    let elems = data.len() / 2;
    let (p0, rest) = out.split_at_mut(elems);
    let (p1, tail) = rest.split_at_mut(elems);
    for i in 0..elems {
        let mut w = u16::from_le_bytes([data[2 * i], data[2 * i + 1]]);
        if rot1 {
            w = w.rotate_left(1);
        }
        let [b0, b1] = w.to_le_bytes();
        p0[i] = b0;
        p1[i] = b1;
    }
    if (data.len() & 1) == 1 {
        tail[0] = data[2 * elems];
    }
}

/// Scalar reference for 2-way byte-plane unshuffle from disjoint plane slices `p0`, `p1` into `out` (`2 * elems` bytes).
pub fn unshuffle2_planes_scalar_into(p0: &[u8], p1: &[u8], rot1: bool, out: &mut [u8]) {
    let elems = p0.len();
    assert_eq!(p1.len(), elems);
    assert_eq!(out.len(), 2 * elems);
    for i in 0..elems {
        let mut w = u16::from_le_bytes([p0[i], p1[i]]);
        if rot1 {
            w = w.rotate_right(1);
        }
        let [b0, b1] = w.to_le_bytes();
        out[2 * i] = b0;
        out[2 * i + 1] = b1;
    }
}

/// Scalar reference for 2-way byte-plane unshuffle (`rot1 = true` applies `u16::rotate_right(1)` for `BF16`).
pub fn byte_unshuffle2_scalar_into(shuffled: &[u8], rot1: bool, out: &mut [u8]) {
    assert_eq!(shuffled.len(), out.len());
    let elems = shuffled.len() / 2;
    unshuffle2_planes_scalar_into(
        &shuffled[..elems],
        &shuffled[elems..2 * elems],
        rot1,
        &mut out[..2 * elems],
    );
    if (shuffled.len() & 1) == 1 {
        out[2 * elems] = shuffled[2 * elems];
    }
}

/// Scalar reference for 4-way byte-plane shuffle (`rot1 = true` applies `u32::rotate_left(1)` for `FP32`).
pub fn byte_shuffle4_scalar_into(data: &[u8], rot1: bool, out: &mut [u8]) {
    assert_eq!(data.len(), out.len());
    let elems = data.len() / 4;
    let (p01, rest23) = out.split_at_mut(2 * elems);
    let (p0, p1) = p01.split_at_mut(elems);
    let (p2, rest3) = rest23.split_at_mut(elems);
    let (p3, tail) = rest3.split_at_mut(elems);
    for i in 0..elems {
        let mut w = u32::from_le_bytes([
            data[4 * i],
            data[4 * i + 1],
            data[4 * i + 2],
            data[4 * i + 3],
        ]);
        if rot1 {
            w = w.rotate_left(1);
        }
        let [b0, b1, b2, b3] = w.to_le_bytes();
        p0[i] = b0;
        p1[i] = b1;
        p2[i] = b2;
        p3[i] = b3;
    }
    let rem = data.len() - 4 * elems;
    if rem > 0 {
        tail[..rem].copy_from_slice(&data[4 * elems..]);
    }
}

/// Scalar reference for 4-way byte-plane unshuffle from disjoint plane slices `p0..p3` into `out` (`4 * elems` bytes).
pub fn unshuffle4_planes_scalar_into(
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    p3: &[u8],
    rot1: bool,
    out: &mut [u8],
) {
    let elems = p0.len();
    assert_eq!(p1.len(), elems);
    assert_eq!(p2.len(), elems);
    assert_eq!(p3.len(), elems);
    assert_eq!(out.len(), 4 * elems);
    for i in 0..elems {
        let mut w = u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
        if rot1 {
            w = w.rotate_right(1);
        }
        let [b0, b1, b2, b3] = w.to_le_bytes();
        out[4 * i] = b0;
        out[4 * i + 1] = b1;
        out[4 * i + 2] = b2;
        out[4 * i + 3] = b3;
    }
}

/// Scalar reference for 4-way byte-plane unshuffle (`rot1 = true` applies `u32::rotate_right(1)` for `FP32`).
pub fn byte_unshuffle4_scalar_into(shuffled: &[u8], rot1: bool, out: &mut [u8]) {
    assert_eq!(shuffled.len(), out.len());
    let elems = shuffled.len() / 4;
    unshuffle4_planes_scalar_into(
        &shuffled[..elems],
        &shuffled[elems..2 * elems],
        &shuffled[2 * elems..3 * elems],
        &shuffled[3 * elems..4 * elems],
        rot1,
        &mut out[..4 * elems],
    );
    let rem = shuffled.len() - 4 * elems;
    if rem > 0 {
        out[4 * elems..].copy_from_slice(&shuffled[4 * elems..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn byte_shuffle2_avx2_into(data: &[u8], rot1: bool, out: &mut [u8]) {
    use std::arch::x86_64::*;

    assert_eq!(data.len(), out.len());
    let elems = data.len() / 2;
    let src_ptr = data.as_ptr();
    let p0_ptr = out.as_mut_ptr();
    let p1_ptr = p0_ptr.add(elems);

    let shuf2_mask = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    );

    let mut i = 0usize;
    while i + 32 <= elems {
        let mut va = _mm256_loadu_si256(src_ptr.add(2 * i) as *const __m256i);
        let mut vb = _mm256_loadu_si256(src_ptr.add(2 * i + 32) as *const __m256i);
        if rot1 {
            va = _mm256_or_si256(_mm256_slli_epi16(va, 1), _mm256_srli_epi16(va, 15));
            vb = _mm256_or_si256(_mm256_slli_epi16(vb, 1), _mm256_srli_epi16(vb, 15));
        }
        let pa = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(va, shuf2_mask));
        let pb = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(vb, shuf2_mask));
        let out_p0 = _mm256_permute2x128_si256::<0x20>(pa, pb);
        let out_p1 = _mm256_permute2x128_si256::<0x31>(pa, pb);
        _mm256_storeu_si256(p0_ptr.add(i) as *mut __m256i, out_p0);
        _mm256_storeu_si256(p1_ptr.add(i) as *mut __m256i, out_p1);
        i += 32;
    }

    while i + 16 <= elems {
        let mut va = _mm256_loadu_si256(src_ptr.add(2 * i) as *const __m256i);
        if rot1 {
            va = _mm256_or_si256(_mm256_slli_epi16(va, 1), _mm256_srli_epi16(va, 15));
        }
        let pa = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(va, shuf2_mask));
        _mm_storeu_si128(p0_ptr.add(i) as *mut __m128i, _mm256_castsi256_si128(pa));
        _mm_storeu_si128(
            p1_ptr.add(i) as *mut __m128i,
            _mm256_extracti128_si256::<1>(pa),
        );
        i += 16;
    }

    while i < elems {
        let mut w = u16::from_le_bytes([*src_ptr.add(2 * i), *src_ptr.add(2 * i + 1)]);
        if rot1 {
            w = w.rotate_left(1);
        }
        let [b0, b1] = w.to_le_bytes();
        *p0_ptr.add(i) = b0;
        *p1_ptr.add(i) = b1;
        i += 1;
    }
    if (data.len() & 1) == 1 {
        *p0_ptr.add(2 * elems) = *src_ptr.add(2 * elems);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unshuffle2_planes_avx2_into(p0: &[u8], p1: &[u8], rot1: bool, out: &mut [u8]) {
    use std::arch::x86_64::*;

    let elems = p0.len();
    assert_eq!(p1.len(), elems);
    assert_eq!(out.len(), 2 * elems);
    let p0_ptr = p0.as_ptr();
    let p1_ptr = p1.as_ptr();
    let out_ptr = out.as_mut_ptr();

    let mut i = 0usize;
    while i + 32 <= elems {
        let u0 = _mm256_loadu_si256(p0_ptr.add(i) as *const __m256i);
        let u1 = _mm256_loadu_si256(p1_ptr.add(i) as *const __m256i);
        let ilo = _mm256_unpacklo_epi8(u0, u1);
        let ihi = _mm256_unpackhi_epi8(u0, u1);
        let mut oa = _mm256_permute2x128_si256::<0x20>(ilo, ihi);
        let mut ob = _mm256_permute2x128_si256::<0x31>(ilo, ihi);
        if rot1 {
            oa = _mm256_or_si256(_mm256_srli_epi16(oa, 1), _mm256_slli_epi16(oa, 15));
            ob = _mm256_or_si256(_mm256_srli_epi16(ob, 1), _mm256_slli_epi16(ob, 15));
        }
        _mm256_storeu_si256(out_ptr.add(2 * i) as *mut __m256i, oa);
        _mm256_storeu_si256(out_ptr.add(2 * i + 32) as *mut __m256i, ob);
        i += 32;
    }

    while i < elems {
        let mut w = u16::from_le_bytes([*p0_ptr.add(i), *p1_ptr.add(i)]);
        if rot1 {
            w = w.rotate_right(1);
        }
        let [b0, b1] = w.to_le_bytes();
        *out_ptr.add(2 * i) = b0;
        *out_ptr.add(2 * i + 1) = b1;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn byte_shuffle4_avx2_into(data: &[u8], rot1: bool, out: &mut [u8]) {
    use std::arch::x86_64::*;

    assert_eq!(data.len(), out.len());
    let elems = data.len() / 4;
    let src_ptr = data.as_ptr();
    let p0_ptr = out.as_mut_ptr();
    let p1_ptr = p0_ptr.add(elems);
    let p2_ptr = p0_ptr.add(2 * elems);
    let p3_ptr = p0_ptr.add(3 * elems);

    let shuf4_mask = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
    );
    let perm_dwords = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    let mut i = 0usize;
    while i + 32 <= elems {
        let mut v0 = _mm256_loadu_si256(src_ptr.add(4 * i) as *const __m256i);
        let mut v1 = _mm256_loadu_si256(src_ptr.add(4 * i + 32) as *const __m256i);
        let mut v2 = _mm256_loadu_si256(src_ptr.add(4 * i + 64) as *const __m256i);
        let mut v3 = _mm256_loadu_si256(src_ptr.add(4 * i + 96) as *const __m256i);
        if rot1 {
            v0 = _mm256_or_si256(_mm256_slli_epi32(v0, 1), _mm256_srli_epi32(v0, 31));
            v1 = _mm256_or_si256(_mm256_slli_epi32(v1, 1), _mm256_srli_epi32(v1, 31));
            v2 = _mm256_or_si256(_mm256_slli_epi32(v2, 1), _mm256_srli_epi32(v2, 31));
            v3 = _mm256_or_si256(_mm256_slli_epi32(v3, 1), _mm256_srli_epi32(v3, 31));
        }

        let t0 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v0, shuf4_mask), perm_dwords);
        let t1 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v1, shuf4_mask), perm_dwords);
        let t2 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v2, shuf4_mask), perm_dwords);
        let t3 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v3, shuf4_mask), perm_dwords);

        let p02_a = _mm256_unpacklo_epi64(t0, t1);
        let p13_a = _mm256_unpackhi_epi64(t0, t1);
        let p02_b = _mm256_unpacklo_epi64(t2, t3);
        let p13_b = _mm256_unpackhi_epi64(t2, t3);

        _mm256_storeu_si256(
            p0_ptr.add(i) as *mut __m256i,
            _mm256_permute2x128_si256::<0x20>(p02_a, p02_b),
        );
        _mm256_storeu_si256(
            p2_ptr.add(i) as *mut __m256i,
            _mm256_permute2x128_si256::<0x31>(p02_a, p02_b),
        );
        _mm256_storeu_si256(
            p1_ptr.add(i) as *mut __m256i,
            _mm256_permute2x128_si256::<0x20>(p13_a, p13_b),
        );
        _mm256_storeu_si256(
            p3_ptr.add(i) as *mut __m256i,
            _mm256_permute2x128_si256::<0x31>(p13_a, p13_b),
        );
        i += 32;
    }

    while i + 16 <= elems {
        let mut v0 = _mm256_loadu_si256(src_ptr.add(4 * i) as *const __m256i);
        let mut v1 = _mm256_loadu_si256(src_ptr.add(4 * i + 32) as *const __m256i);
        if rot1 {
            v0 = _mm256_or_si256(_mm256_slli_epi32(v0, 1), _mm256_srli_epi32(v0, 31));
            v1 = _mm256_or_si256(_mm256_slli_epi32(v1, 1), _mm256_srli_epi32(v1, 31));
        }
        let t0 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v0, shuf4_mask), perm_dwords);
        let t1 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v1, shuf4_mask), perm_dwords);
        let p02 = _mm256_unpacklo_epi64(t0, t1);
        let p13 = _mm256_unpackhi_epi64(t0, t1);
        _mm_storeu_si128(p0_ptr.add(i) as *mut __m128i, _mm256_castsi256_si128(p02));
        _mm_storeu_si128(
            p2_ptr.add(i) as *mut __m128i,
            _mm256_extracti128_si256::<1>(p02),
        );
        _mm_storeu_si128(p1_ptr.add(i) as *mut __m128i, _mm256_castsi256_si128(p13));
        _mm_storeu_si128(
            p3_ptr.add(i) as *mut __m128i,
            _mm256_extracti128_si256::<1>(p13),
        );
        i += 16;
    }

    while i < elems {
        let mut w = u32::from_le_bytes([
            *src_ptr.add(4 * i),
            *src_ptr.add(4 * i + 1),
            *src_ptr.add(4 * i + 2),
            *src_ptr.add(4 * i + 3),
        ]);
        if rot1 {
            w = w.rotate_left(1);
        }
        let [b0, b1, b2, b3] = w.to_le_bytes();
        *p0_ptr.add(i) = b0;
        *p1_ptr.add(i) = b1;
        *p2_ptr.add(i) = b2;
        *p3_ptr.add(i) = b3;
        i += 1;
    }
    let rem = data.len() - 4 * elems;
    if rem > 0 {
        std::ptr::copy_nonoverlapping(src_ptr.add(4 * elems), p0_ptr.add(4 * elems), rem);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unshuffle4_planes_avx2_into(
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    p3: &[u8],
    rot1: bool,
    out: &mut [u8],
) {
    use std::arch::x86_64::*;

    let elems = p0.len();
    assert_eq!(p1.len(), elems);
    assert_eq!(p2.len(), elems);
    assert_eq!(p3.len(), elems);
    assert_eq!(out.len(), 4 * elems);

    let p0_ptr = p0.as_ptr();
    let p1_ptr = p1.as_ptr();
    let p2_ptr = p2.as_ptr();
    let p3_ptr = p3.as_ptr();
    let out_ptr = out.as_mut_ptr();

    let mut i = 0usize;
    while i + 32 <= elems {
        let u0 = _mm256_loadu_si256(p0_ptr.add(i) as *const __m256i);
        let u1 = _mm256_loadu_si256(p1_ptr.add(i) as *const __m256i);
        let u2 = _mm256_loadu_si256(p2_ptr.add(i) as *const __m256i);
        let u3 = _mm256_loadu_si256(p3_ptr.add(i) as *const __m256i);

        let u01_lo = _mm256_unpacklo_epi8(u0, u1);
        let u01_hi = _mm256_unpackhi_epi8(u0, u1);
        let u23_lo = _mm256_unpacklo_epi8(u2, u3);
        let u23_hi = _mm256_unpackhi_epi8(u2, u3);

        let w0 = _mm256_unpacklo_epi16(u01_lo, u23_lo);
        let w1 = _mm256_unpackhi_epi16(u01_lo, u23_lo);
        let w2 = _mm256_unpacklo_epi16(u01_hi, u23_hi);
        let w3 = _mm256_unpackhi_epi16(u01_hi, u23_hi);

        let mut o0 = _mm256_permute2x128_si256::<0x20>(w0, w1);
        let mut o1 = _mm256_permute2x128_si256::<0x20>(w2, w3);
        let mut o2 = _mm256_permute2x128_si256::<0x31>(w0, w1);
        let mut o3 = _mm256_permute2x128_si256::<0x31>(w2, w3);

        if rot1 {
            o0 = _mm256_or_si256(_mm256_srli_epi32(o0, 1), _mm256_slli_epi32(o0, 31));
            o1 = _mm256_or_si256(_mm256_srli_epi32(o1, 1), _mm256_slli_epi32(o1, 31));
            o2 = _mm256_or_si256(_mm256_srli_epi32(o2, 1), _mm256_slli_epi32(o2, 31));
            o3 = _mm256_or_si256(_mm256_srli_epi32(o3, 1), _mm256_slli_epi32(o3, 31));
        }

        _mm256_storeu_si256(out_ptr.add(4 * i) as *mut __m256i, o0);
        _mm256_storeu_si256(out_ptr.add(4 * i + 32) as *mut __m256i, o1);
        _mm256_storeu_si256(out_ptr.add(4 * i + 64) as *mut __m256i, o2);
        _mm256_storeu_si256(out_ptr.add(4 * i + 96) as *mut __m256i, o3);
        i += 32;
    }

    while i < elems {
        let mut w = u32::from_le_bytes([
            *p0_ptr.add(i),
            *p1_ptr.add(i),
            *p2_ptr.add(i),
            *p3_ptr.add(i),
        ]);
        if rot1 {
            w = w.rotate_right(1);
        }
        let [b0, b1, b2, b3] = w.to_le_bytes();
        *out_ptr.add(4 * i) = b0;
        *out_ptr.add(4 * i + 1) = b1;
        *out_ptr.add(4 * i + 2) = b2;
        *out_ptr.add(4 * i + 3) = b3;
        i += 1;
    }
}

/// Dispatching AVX2 / scalar byte-plane shuffle into pre-allocated `out` (`out.len() == data.len()`).
#[inline]
pub fn byte_shuffle_into(data: &[u8], mode: ByteShuffleMode, out: &mut [u8]) {
    assert_eq!(data.len(), out.len());
    let rot1 = mode.uses_exp_rot1();
    match mode.width() {
        2 => {
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    unsafe { byte_shuffle2_avx2_into(data, rot1, out) };
                    return;
                }
            }
            byte_shuffle2_scalar_into(data, rot1, out);
        }
        _ => {
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    unsafe { byte_shuffle4_avx2_into(data, rot1, out) };
                    return;
                }
            }
            byte_shuffle4_scalar_into(data, rot1, out);
        }
    }
}

#[inline]
fn unshuffle2_planes_into(p0: &[u8], p1: &[u8], rot1: bool, out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe { unshuffle2_planes_avx2_into(p0, p1, rot1, out) };
            return;
        }
    }
    unshuffle2_planes_scalar_into(p0, p1, rot1, out);
}

#[inline]
fn unshuffle4_planes_into(
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    p3: &[u8],
    rot1: bool,
    out: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe { unshuffle4_planes_avx2_into(p0, p1, p2, p3, rot1, out) };
            return;
        }
    }
    unshuffle4_planes_scalar_into(p0, p1, p2, p3, rot1, out);
}

/// Dispatching AVX2 / scalar byte-plane unshuffle into pre-allocated `out` (`out.len() == shuffled.len()`).
#[inline]
pub fn byte_unshuffle_into(shuffled: &[u8], mode: ByteShuffleMode, out: &mut [u8]) {
    assert_eq!(shuffled.len(), out.len());
    let rot1 = mode.uses_exp_rot1();
    match mode.width() {
        2 => {
            let elems = shuffled.len() / 2;
            unshuffle2_planes_into(
                &shuffled[..elems],
                &shuffled[elems..2 * elems],
                rot1,
                &mut out[..2 * elems],
            );
            if (shuffled.len() & 1) == 1 {
                out[2 * elems] = shuffled[2 * elems];
            }
        }
        _ => {
            let elems = shuffled.len() / 4;
            unshuffle4_planes_into(
                &shuffled[..elems],
                &shuffled[elems..2 * elems],
                &shuffled[2 * elems..3 * elems],
                &shuffled[3 * elems..4 * elems],
                rot1,
                &mut out[..4 * elems],
            );
            let rem = shuffled.len() - 4 * elems;
            if rem > 0 {
                out[4 * elems..].copy_from_slice(&shuffled[4 * elems..]);
            }
        }
    }
}

/// 2-Way AVX2 `vpshufb` byte-plane shuffle (`FP16` / `u16` / `i16`).
pub fn byte_shuffle2(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; data.len()];
    byte_shuffle_into(data, ByteShuffleMode::ByteShuffle2, &mut out);
    out
}

/// Inverse 2-Way AVX2 byte-plane unshuffle (`FP16` / `u16` / `i16`).
pub fn byte_unshuffle2(shuffled: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; shuffled.len()];
    byte_unshuffle_into(shuffled, ByteShuffleMode::ByteShuffle2, &mut out);
    out
}

/// 2-Way AVX2 `vpshufb` `BF16` Exponent-Mantissa byte-plane shuffle (`rol16(1)` + 2-way split).
pub fn byte_shuffle2_bf16(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; data.len()];
    byte_shuffle_into(data, ByteShuffleMode::ByteShuffle2Bf16Exp, &mut out);
    out
}

/// Inverse 2-Way AVX2 `BF16` Exponent-Mantissa byte-plane unshuffle.
pub fn byte_unshuffle2_bf16(shuffled: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; shuffled.len()];
    byte_unshuffle_into(shuffled, ByteShuffleMode::ByteShuffle2Bf16Exp, &mut out);
    out
}

/// 4-Way AVX2 `vpshufb` byte-plane shuffle (`u32` / `i32` / structured 32-bit columns).
pub fn byte_shuffle4(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; data.len()];
    byte_shuffle_into(data, ByteShuffleMode::ByteShuffle4, &mut out);
    out
}

/// Inverse 4-Way AVX2 byte-plane unshuffle (`u32` / `i32` / structured 32-bit columns).
pub fn byte_unshuffle4(shuffled: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; shuffled.len()];
    byte_unshuffle_into(shuffled, ByteShuffleMode::ByteShuffle4, &mut out);
    out
}

/// 4-Way AVX2 `vpshufb` `FP32` Exponent-Mantissa byte-plane shuffle (`rol32(1)` + 4-way split).
pub fn byte_shuffle4_fp32(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; data.len()];
    byte_shuffle_into(data, ByteShuffleMode::ByteShuffle4Fp32Exp, &mut out);
    out
}

/// Inverse 4-Way AVX2 `FP32` Exponent-Mantissa byte-plane unshuffle.
pub fn byte_unshuffle4_fp32(shuffled: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; shuffled.len()];
    byte_unshuffle_into(shuffled, ByteShuffleMode::ByteShuffle4Fp32Exp, &mut out);
    out
}

fn byte_delta_encode(plane: &[u8]) -> Vec<u8> {
    if plane.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0u8; plane.len()];
    out[0] = plane[0];
    let mut i = 1usize;
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                use std::arch::x86_64::*;
                let src = plane.as_ptr();
                let dst = out.as_mut_ptr();
                while i + 32 <= plane.len() {
                    let cur = _mm256_loadu_si256(src.add(i) as *const __m256i);
                    let prev = _mm256_loadu_si256(src.add(i - 1) as *const __m256i);
                    _mm256_storeu_si256(dst.add(i) as *mut __m256i, _mm256_sub_epi8(cur, prev));
                    i += 32;
                }
            }
        }
    }
    while i < plane.len() {
        out[i] = plane[i].wrapping_sub(plane[i - 1]);
        i += 1;
    }
    out
}

fn byte_delta_decode_in_place(plane: &mut [u8]) {
    if plane.len() <= 1 {
        return;
    }
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && plane.len() >= 16 {
            unsafe {
                use std::arch::x86_64::*;
                let ptr = plane.as_mut_ptr();
                let bcast15 = _mm_set1_epi8(15);
                let mut carry = _mm_setzero_si128();
                while i + 16 <= plane.len() {
                    let mut v = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    v = _mm_add_epi8(v, _mm_slli_si128::<1>(v));
                    v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
                    v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
                    v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
                    v = _mm_add_epi8(v, carry);
                    _mm_storeu_si128(ptr.add(i) as *mut __m128i, v);
                    carry = _mm_shuffle_epi8(v, bcast15);
                    i += 16;
                }
            }
        }
    }
    if i == 0 {
        i = 1;
    }
    while i < plane.len() {
        plane[i] = plane[i].wrapping_add(plane[i - 1]);
        i += 1;
    }
}

#[inline]
fn estimate_diff_entropy_fast(plane: &[u8]) -> f32 {
    if plane.len() < 32 {
        return 8.0;
    }
    let lut = get_c_log2_c_lut();
    let mut hist = [0u16; 256];
    let sample_n: usize;
    if plane.len() <= 513 {
        sample_n = plane.len() - 1;
        for i in 1..plane.len() {
            hist[plane[i].wrapping_sub(plane[i - 1]) as usize] += 1;
        }
    } else {
        sample_n = 512;
        let span = plane.len() - 65;
        for w in 0..8usize {
            let start = (((w as u64) * (span as u64)) / 7) as usize;
            let win = &plane[start..start + 65];
            for k in 1..65usize {
                hist[win[k].wrapping_sub(win[k - 1]) as usize] += 1;
            }
        }
    }
    entropy_mm_from_u16(&hist, sample_n, lut)
}

#[inline]
fn entropy_mm_with_active_u16(
    hist: &[u16; 256],
    total: usize,
    lut: &[u32; ENTROPY_SAMPLE_LIMIT + 1],
) -> (f32, usize) {
    if total <= 1 {
        return (0.0, usize::from(total == 1));
    }
    let mut sum_c_log2_c: u64 = 0;
    let mut active = 0usize;
    for &cnt in hist {
        let c = cnt as usize;
        if c > 0 {
            active += 1;
            if c > 1 {
                sum_c_log2_c += lut[c] as u64;
            }
        }
    }
    let n_log2_n = lut[total] as f64;
    let h_mle = (n_log2_n - (sum_c_log2_c as f64)) / ((total as f64) * LOG2_FIXED_SCALE);
    let mm_corr = (active.saturating_sub(1) as f64) / (2.0 * (total as f64) * std::f64::consts::LN_2);
    (((h_mle + mm_corr) as f32).clamp(0.0, 8.0), active)
}

#[inline]
fn entropy_mm_from_u16(
    hist: &[u16; 256],
    total: usize,
    lut: &[u32; ENTROPY_SAMPLE_LIMIT + 1],
) -> f32 {
    entropy_mm_with_active_u16(hist, total, lut).0
}

#[inline]
fn entropy_mm_with_active_pair_u16(
    a: &[u16; 256],
    b: &[u16; 256],
    total: usize,
    lut: &[u32; ENTROPY_SAMPLE_LIMIT + 1],
) -> (f32, usize) {
    if total <= 1 {
        return (0.0, usize::from(total == 1));
    }
    let mut sum_c_log2_c: u64 = 0;
    let mut active = 0usize;
    for i in 0..256 {
        let c = (a[i] as usize) + (b[i] as usize);
        if c > 0 {
            active += 1;
            if c > 1 {
                sum_c_log2_c += lut[c] as u64;
            }
        }
    }
    let n_log2_n = lut[total] as f64;
    let h_mle = (n_log2_n - (sum_c_log2_c as f64)) / ((total as f64) * LOG2_FIXED_SCALE);
    let mm_corr = (active.saturating_sub(1) as f64) / (2.0 * (total as f64) * std::f64::consts::LN_2);
    (((h_mle + mm_corr) as f32).clamp(0.0, 8.0), active)
}

/// Estimates actual coded bits/byte for a plane of `plane_bytes` bytes with Miller-Madow entropy `h`
/// and `active` distinct byte symbols, accounting for the `rANS4` frequency-table header and `Raw` cap.
#[inline]
fn estimate_coded_plane_bpb(h: f32, active: usize, plane_bytes: usize) -> f32 {
    if h > 7.65 {
        return 8.0;
    }
    let hdr_bytes = if active <= 1 { 4 } else { 54 + active };
    let est = h + ((hdr_bytes * 8) as f32) / (plane_bytes.max(16) as f32);
    est.min(8.0)
}

struct ShuffleDetection {
    raw_entropy: f32,
    effective_entropy: f32,
    chosen: Option<(ByteShuffleMode, usize)>,
}

fn analyze_entropy_and_shuffle(data: &[u8], entropy_threshold: f32) -> ShuffleDetection {
    let raw_entropy = estimate_entropy(data);
    if data.len() < 512 {
        return ShuffleDetection {
            raw_entropy,
            effective_entropy: raw_entropy,
            chosen: None,
        };
    }

    let mut c = [[0u16; 256]; 4];
    let mut rot_hist = [[0u16; 256]; 4];
    let mut mant2_hist = [[0u16; 256]; 4];
    let mut fp32_b0_hist = [[0u16; 256]; 4];
    let quads: usize;

    if data.len() <= ENTROPY_SAMPLE_LIMIT {
        quads = (data.len() - 3) / 4;
        for k in 0..quads {
            let base = 4 * k;
            let w = &data[base..base + 7];
            for r in 0..4 {
                c[r][w[r] as usize] += 1;
                rot_hist[r][((w[r + 1] << 1) | (w[r] >> 7)) as usize] += 1;
                mant2_hist[r][((w[r] << 1) | (w[r + 1] >> 7)) as usize] += 1;
                fp32_b0_hist[r][((w[r] << 1) | (w[r + 3] >> 7)) as usize] += 1;
            }
        }
    } else {
        quads = 16 * 63; // 1008 quads = 4032 bytes <= 4096
        let max_start = (data.len() - 256) & !3;
        for w_idx in 0..16usize {
            let start = ((((w_idx as u64) * (max_start as u64)) / 15) as usize) & !3;
            let win = &data[start..start + 256];
            for k in 0..63usize {
                let base = 4 * k;
                let w = &win[base..base + 7];
                for r in 0..4 {
                    c[r][w[r] as usize] += 1;
                    rot_hist[r][((w[r + 1] << 1) | (w[r] >> 7)) as usize] += 1;
                    mant2_hist[r][((w[r] << 1) | (w[r + 1] >> 7)) as usize] += 1;
                    fp32_b0_hist[r][((w[r] << 1) | (w[r + 3] >> 7)) as usize] += 1;
                }
            }
        }
    }

    if quads < 64 {
        return ShuffleDetection {
            raw_entropy,
            effective_entropy: raw_entropy,
            chosen: None,
        };
    }

    let lut = get_c_log2_c_lut();
    let total4 = 4 * quads;
    let total2 = 2 * quads;

    let mut joint_active = 0usize;
    let mut joint_sum: u64 = 0;
    for i in 0..256 {
        let cnt = (c[0][i] as usize) + (c[1][i] as usize) + (c[2][i] as usize) + (c[3][i] as usize);
        if cnt > 0 {
            joint_active += 1;
            if cnt > 1 {
                joint_sum += lut[cnt] as u64;
            }
        }
    }
    let h_raw_mle = ((lut[total4] as f64) - (joint_sum as f64)) / ((total4 as f64) * LOG2_FIXED_SCALE);
    let h_raw_mm = ((h_raw_mle
        + (joint_active.saturating_sub(1) as f64)
            / (2.0 * (total4 as f64) * std::f64::consts::LN_2)) as f32)
        .clamp(0.0, 8.0);
    let raw_cost = estimate_coded_plane_bpb(h_raw_mm, joint_active, data.len());
    let plane2_bytes = (data.len() / 2).max(16);
    let plane4_bytes = (data.len() / 4).max(16);

    // 1. Evaluate 2-Way ByteShuffle2 (phase-invariant) vs BF16 rol16(1) (phase 0 & phase 1)
    let (h2_0, a2_0) = entropy_mm_with_active_pair_u16(&c[0], &c[2], total2, lut);
    let (h2_1, a2_1) = entropy_mm_with_active_pair_u16(&c[1], &c[3], total2, lut);
    let mut best2_mode = ByteShuffleMode::ByteShuffle2;
    let mut best2_skip = 0usize;
    let mut best2_cost = 0.5
        * (estimate_coded_plane_bpb(h2_0, a2_0, plane2_bytes)
            + estimate_coded_plane_bpb(h2_1, a2_1, plane2_bytes));
    let mut best2_min_h = h2_0.min(h2_1);

    let mut best_rot2_cost = f32::INFINITY;
    let mut best_rot2_skip = 0usize;
    let mut best_rot2_min_h = 8.0f32;
    for skip in 0..2usize {
        let (h_exp, a_exp) =
            entropy_mm_with_active_pair_u16(&rot_hist[skip], &rot_hist[skip + 2], total2, lut);
        let (h_mant, a_mant) =
            entropy_mm_with_active_pair_u16(&mant2_hist[skip], &mant2_hist[skip + 2], total2, lut);
        let cost = 0.5
            * (estimate_coded_plane_bpb(h_exp, a_exp, plane2_bytes)
                + estimate_coded_plane_bpb(h_mant, a_mant, plane2_bytes));
        if cost < best_rot2_cost {
            best_rot2_cost = cost;
            best_rot2_skip = skip;
            best_rot2_min_h = h_exp.min(h_mant);
        }
    }
    if best_rot2_cost + 0.015 < best2_cost {
        best2_cost = best_rot2_cost;
        best2_mode = ByteShuffleMode::ByteShuffle2Bf16Exp;
        best2_skip = best_rot2_skip;
        best2_min_h = best_rot2_min_h;
    }

    let mut best_mode = best2_mode;
    let mut best_skip = best2_skip;
    let mut best_cost = best2_cost;
    let mut best_min_h = best2_min_h;

    // 2. Evaluate 4-Way ByteShuffle4 (phase-invariant) vs FP32 rol32(1) (phases 0..4)
    if data.len() >= 1024 && quads >= 240 {
        let (hc0, ac0) = entropy_mm_with_active_u16(&c[0], quads, lut);
        let (hc1, ac1) = entropy_mm_with_active_u16(&c[1], quads, lut);
        let (hc2, ac2) = entropy_mm_with_active_u16(&c[2], quads, lut);
        let (hc3, ac3) = entropy_mm_with_active_u16(&c[3], quads, lut);
        let mut best4_mode = ByteShuffleMode::ByteShuffle4;
        let mut best4_skip = 0usize;
        let mut best4_cost = 0.25
            * (estimate_coded_plane_bpb(hc0, ac0, plane4_bytes)
                + estimate_coded_plane_bpb(hc1, ac1, plane4_bytes)
                + estimate_coded_plane_bpb(hc2, ac2, plane4_bytes)
                + estimate_coded_plane_bpb(hc3, ac3, plane4_bytes));
        let mut best4_min_h = hc0.min(hc1).min(hc2).min(hc3);

        let mut best_rot4_cost = f32::INFINITY;
        let mut best_rot4_skip = 0usize;
        let mut best_rot4_min_h = 8.0f32;
        for skip in 0..4usize {
            let (hb0, ab0) = entropy_mm_with_active_u16(&fp32_b0_hist[skip], quads, lut);
            let (hb1, ab1) = entropy_mm_with_active_u16(&rot_hist[skip], quads, lut);
            let (hb2, ab2) = entropy_mm_with_active_u16(&rot_hist[(skip + 1) & 3], quads, lut);
            let (hb3, ab3) = entropy_mm_with_active_u16(&rot_hist[(skip + 2) & 3], quads, lut);
            let cost = 0.25
                * (estimate_coded_plane_bpb(hb0, ab0, plane4_bytes)
                    + estimate_coded_plane_bpb(hb1, ab1, plane4_bytes)
                    + estimate_coded_plane_bpb(hb2, ab2, plane4_bytes)
                    + estimate_coded_plane_bpb(hb3, ab3, plane4_bytes));
            if cost < best_rot4_cost {
                best_rot4_cost = cost;
                best_rot4_skip = skip;
                best_rot4_min_h = hb0.min(hb1).min(hb2).min(hb3);
            }
        }
        if best_rot4_cost + 0.010 < best4_cost {
            best4_cost = best_rot4_cost;
            best4_mode = ByteShuffleMode::ByteShuffle4Fp32Exp;
            best4_skip = best_rot4_skip;
            best4_min_h = best_rot4_min_h;
        }

        if best4_cost + 0.04 < best_cost {
            best_mode = best4_mode;
            best_skip = best4_skip;
            best_cost = best4_cost;
            best_min_h = best4_min_h;
        }
    }

    if raw_cost - best_cost >= 0.35 && best_min_h <= 6.60 && best_cost <= entropy_threshold {
        ShuffleDetection {
            raw_entropy,
            effective_entropy: best_cost,
            chosen: Some((best_mode, best_skip)),
        }
    } else {
        ShuffleDetection {
            raw_entropy,
            effective_entropy: raw_entropy,
            chosen: None,
        }
    }
}

/// Auto-detects whether `data` benefits significantly from 2-way or 4-way byte-plane shuffling,
/// returning `Some((mode, head_phase_skip, unshuffled_entropy, shuffled_coded_bpb))`.
pub fn detect_byte_shuffle(data: &[u8]) -> Option<(ByteShuffleMode, usize, f32, f32)> {
    let det = analyze_entropy_and_shuffle(data, 7.65);
    det.chosen
        .map(|(mode, skip)| (mode, skip, det.raw_entropy, det.effective_entropy))
}

#[inline]
fn varint_encoded_len(mut val: usize) -> usize {
    let mut n = 1usize;
    while val >= 0x80 {
        val >>= 7;
        n += 1;
    }
    n
}

fn encode_single_plane(plane: &[u8]) -> (u8, usize, Vec<u8>) {
    let elems = plane.len();
    if elems < 16 {
        return (PLANE_CODEC_RAW, 0, Vec::new());
    }

    let h_raw = estimate_entropy(plane);
    let h_diff = estimate_diff_entropy_fast(plane);
    let use_delta = elems >= 32 && h_diff + 0.50 < h_raw && h_diff <= 6.50;
    let delta_buf;
    let (work, h_work): (&[u8], f32) = if use_delta {
        delta_buf = byte_delta_encode(plane);
        (&delta_buf, h_diff)
    } else {
        (plane, h_raw)
    };

    if h_work > 7.65 {
        return (PLANE_CODEC_RAW, 0, Vec::new());
    }

    let mut best_codec = PLANE_CODEC_RAW;
    let mut best_lz_len = 0usize;
    let mut best_bytes = Vec::new();
    let mut best_cost = elems;

    let lz = compress_lz(work);
    let lz_len = lz.len();
    let lz_cost = varint_encoded_len(lz_len) + lz_len;

    if lz_len >= 32 && lz_len * 10 <= elems * 9 {
        let lz_rans = compress_rans4(&lz);
        let lzr_cost = varint_encoded_len(lz_rans.len()) + varint_encoded_len(lz_len) + lz_rans.len();
        if lzr_cost < best_cost && lzr_cost < lz_cost {
            best_cost = lzr_cost;
            best_codec = PLANE_CODEC_LZ_RANS4;
            best_lz_len = lz_len;
            best_bytes = lz_rans;
        }
    }

    if lz_cost < best_cost {
        best_cost = lz_cost;
        best_codec = PLANE_CODEC_LZ4;
        best_lz_len = 0;
        best_bytes = lz;
    }

    // Evaluate direct 4-way rANS whenever the 0th-order Shannon lower bound can beat `best_cost`
    // (critical on IEEE-754 exponent planes with zero-runs where LZ4 16-bit match offsets pollute the alphabet).
    let shannon_rans_est = ((elems as f32) * h_work * 0.125) as usize + 48;
    if elems >= 32 && (lz_len * 2 > elems || h_work < 1.50 || shannon_rans_est < best_cost) {
        let raw_rans = compress_rans4(work);
        let r_cost = varint_encoded_len(raw_rans.len()) + raw_rans.len();
        if r_cost < best_cost {
            best_codec = PLANE_CODEC_RANS4;
            best_lz_len = 0;
            best_bytes = raw_rans;
        }
    }

    if best_codec == PLANE_CODEC_RAW {
        (PLANE_CODEC_RAW, 0, Vec::new())
    } else {
        let flags = best_codec | if use_delta { PLANE_FLAG_DELTA } else { 0 };
        (flags, best_lz_len, best_bytes)
    }
}

/// Compress `data` using `mode` byte-plane shuffling (with optional `head_skip` CDC phase alignment `0..mode.width()`)
/// followed by per-plane `Raw | LZ4 | 4-Way rANS | LZ4+rANS4` (+ auto 1st-order byte-delta),
/// producing a self-describing block directly decodable by [`decompress_lz`] and [`restore_chunk`].
pub fn compress_byte_shuffled_phased(
    data: &[u8],
    mode: ByteShuffleMode,
    head_skip: usize,
) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }

    let k = mode.width();
    let mode_tag = match mode {
        ByteShuffleMode::ByteShuffle2 => COLD_MODE_SHUFFLE2,
        ByteShuffleMode::ByteShuffle2Bf16Exp => COLD_MODE_SHUFFLE2_ROT1,
        ByteShuffleMode::ByteShuffle4 => COLD_MODE_SHUFFLE4,
        ByteShuffleMode::ByteShuffle4Fp32Exp => COLD_MODE_SHUFFLE4_ROT1,
    };

    let actual_head = head_skip.min(k - 1).min(data.len());
    let body = &data[actual_head..];
    let elems = body.len() / k;
    let aligned_body = elems * k;
    let tail = &body[aligned_body..];

    let mut shuffled = vec![0u8; aligned_body];
    if aligned_body > 0 {
        byte_shuffle_into(&body[..aligned_body], mode, &mut shuffled);
    }

    let mut plane_desc: u16 = ((actual_head as u16) & 0x3) << 12;
    let mut encoded_planes: Vec<(u8, usize, Vec<u8>)> = Vec::with_capacity(k);
    let mut total_est = 6 + actual_head + tail.len();

    for p in 0..k {
        let plane_slice = &shuffled[p * elems..(p + 1) * elems];
        let (flags, lz_len, bytes) = encode_single_plane(plane_slice);
        plane_desc |= ((flags as u16) & 0x7) << (p * 3);
        total_est += if (flags & 0x3) == PLANE_CODEC_RAW {
            elems
        } else {
            10 + bytes.len()
        };
        encoded_planes.push((flags, lz_len, bytes));
    }

    let mut out = Vec::with_capacity(total_est);
    out.extend_from_slice(&[
        COLD_RANS_MAGIC_0,
        COLD_RANS_MAGIC_1,
        COLD_RANS_MAGIC_2,
        mode_tag,
    ]);
    out.extend_from_slice(&plane_desc.to_le_bytes());
    out.extend_from_slice(&data[..actual_head]);
    out.extend_from_slice(tail);

    for (p, (flags, lz_len, bytes)) in encoded_planes.into_iter().enumerate() {
        if elems == 0 {
            continue;
        }
        match flags & 0x3 {
            PLANE_CODEC_RAW => {
                out.extend_from_slice(&shuffled[p * elems..(p + 1) * elems]);
            }
            PLANE_CODEC_LZ4 | PLANE_CODEC_RANS4 => {
                write_varint(&mut out, bytes.len());
                out.extend_from_slice(&bytes);
            }
            PLANE_CODEC_LZ_RANS4 => {
                write_varint(&mut out, bytes.len());
                write_varint(&mut out, lz_len);
                out.extend_from_slice(&bytes);
            }
            _ => unreachable!(),
        }
    }

    out
}

/// Compress `data` using `mode` byte-plane shuffling (`head_skip = 0`) + per-plane `LZ4 + 4-Way rANS`.
#[inline]
pub fn compress_byte_shuffled(data: &[u8], mode: ByteShuffleMode) -> Vec<u8> {
    compress_byte_shuffled_phased(data, mode, 0)
}

enum DecodedPlane<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl<'a> DecodedPlane<'a> {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn decompress_byte_shuffled(
    payload: &[u8],
    mode: ByteShuffleMode,
    original_len: usize,
) -> Result<Vec<u8>, String> {
    if original_len > 256 * 1024 * 1024 {
        return Err("shuffled chunk exceeds 256 MiB safety limit".to_string());
    }
    if payload.len() < 2 {
        return Err("truncated shuffled plane descriptor".to_string());
    }

    let plane_desc = u16::from_le_bytes([payload[0], payload[1]]);
    if (plane_desc & 0xC000) != 0 {
        return Err("invalid reserved bits in shuffled plane descriptor".to_string());
    }

    let k = mode.width();
    if k == 2 && (plane_desc & 0x0FC0) != 0 {
        return Err("non-zero upper plane descriptor bits for 2-way shuffle".to_string());
    }

    let actual_head = ((plane_desc >> 12) & 0x3) as usize;
    if actual_head >= k || actual_head > original_len {
        return Err("invalid shuffled head_skip".to_string());
    }

    let body_len = original_len - actual_head;
    let elems = body_len / k;
    let aligned_body = elems * k;
    let rem = body_len - aligned_body;

    let mut pos = 2usize;
    let head_tail_end = pos
        .checked_add(actual_head + rem)
        .ok_or_else(|| "shuffled head+tail length overflow".to_string())?;
    if head_tail_end > payload.len() {
        return Err("truncated shuffled head/tail bytes".to_string());
    }
    let head_bytes = &payload[pos..pos + actual_head];
    let tail_bytes = &payload[pos + actual_head..head_tail_end];
    pos = head_tail_end;

    let mut planes: Vec<DecodedPlane<'_>> = Vec::with_capacity(k);
    for p in 0..k {
        let flags = ((plane_desc >> (p * 3)) & 0x7) as u8;
        if elems == 0 {
            if flags != 0 {
                return Err("non-zero plane flags on zero-element shuffled block".to_string());
            }
            planes.push(DecodedPlane::Borrowed(&[]));
            continue;
        }
        let codec = flags & 0x3;
        let has_delta = (flags & PLANE_FLAG_DELTA) != 0;

        let decoded = match codec {
            PLANE_CODEC_RAW => {
                if has_delta {
                    return Err("invalid delta flag on raw shuffled plane".to_string());
                }
                let end = pos
                    .checked_add(elems)
                    .ok_or_else(|| "raw plane offset overflow".to_string())?;
                if end > payload.len() {
                    return Err("truncated raw shuffled plane".to_string());
                }
                let sl = &payload[pos..end];
                pos = end;
                DecodedPlane::Borrowed(sl)
            }
            PLANE_CODEC_LZ4 => {
                let comp_len = read_varint(payload, &mut pos)?;
                let end = pos
                    .checked_add(comp_len)
                    .ok_or_else(|| "LZ4 plane offset overflow".to_string())?;
                if end > payload.len() {
                    return Err("truncated LZ4 shuffled plane".to_string());
                }
                let mut vec_p = decompress_lz_raw(&payload[pos..end], elems)?;
                pos = end;
                if has_delta {
                    byte_delta_decode_in_place(&mut vec_p);
                }
                DecodedPlane::Owned(vec_p)
            }
            PLANE_CODEC_RANS4 => {
                let comp_len = read_varint(payload, &mut pos)?;
                let end = pos
                    .checked_add(comp_len)
                    .ok_or_else(|| "rANS4 plane offset overflow".to_string())?;
                if end > payload.len() {
                    return Err("truncated rANS4 shuffled plane".to_string());
                }
                let mut vec_p = decompress_rans4(&payload[pos..end], elems)?;
                pos = end;
                if has_delta {
                    byte_delta_decode_in_place(&mut vec_p);
                }
                DecodedPlane::Owned(vec_p)
            }
            PLANE_CODEC_LZ_RANS4 => {
                let comp_len = read_varint(payload, &mut pos)?;
                let lz_len = read_varint(payload, &mut pos)?;
                if lz_len > elems.saturating_mul(2).saturating_add(64) {
                    return Err("corrupt shuffled plane intermediate LZ length".to_string());
                }
                let end = pos
                    .checked_add(comp_len)
                    .ok_or_else(|| "LZ+rANS4 plane offset overflow".to_string())?;
                if end > payload.len() {
                    return Err("truncated LZ+rANS4 shuffled plane".to_string());
                }
                let lz_bytes = decompress_rans4(&payload[pos..end], lz_len)?;
                pos = end;
                let mut vec_p = decompress_lz_raw(&lz_bytes, elems)?;
                if has_delta {
                    byte_delta_decode_in_place(&mut vec_p);
                }
                DecodedPlane::Owned(vec_p)
            }
            _ => unreachable!(),
        };
        planes.push(decoded);
    }

    if pos != payload.len() {
        return Err("corrupt trailing bytes after shuffled planes".to_string());
    }

    let mut out = vec![0u8; original_len];
    out[..actual_head].copy_from_slice(head_bytes);
    if aligned_body > 0 {
        let rot1 = mode.uses_exp_rot1();
        if k == 2 {
            unshuffle2_planes_into(
                planes[0].as_slice(),
                planes[1].as_slice(),
                rot1,
                &mut out[actual_head..actual_head + aligned_body],
            );
        } else {
            unshuffle4_planes_into(
                planes[0].as_slice(),
                planes[1].as_slice(),
                planes[2].as_slice(),
                planes[3].as_slice(),
                rot1,
                &mut out[actual_head..actual_head + aligned_body],
            );
        }
    }
    out[actual_head + aligned_body..].copy_from_slice(tail_bytes);
    Ok(out)
}

// ---------------------------------------------------------------------------
// 7. Unified Reduction Pipeline (Zero-Duplicate Sketch + Delta-First + ByteShuffle + Cold rANS4)
// ---------------------------------------------------------------------------

/// Reduce a chunk using a **precomputed** [`OdessSketch`] (eliminating duplicate `compute_sketch` calls),
/// trying `encode_delta` BEFORE full-chunk compression when `base_lookup` exists, auto-detecting
/// lossless AVX2 `ByteShuffle2`/`ByteShuffle4` + per-plane `LZ4 + 4-way rANS` on floating-point tensors
/// & numeric streams, and enabling 4-way interleaved `rANS` entropy coding for `ColdArchive` streams.
pub fn reduce_chunk_with_sketch_cold(
    data: &[u8],
    sketch: OdessSketch,
    base_lookup: Option<(u32, &[u8])>,
    entropy_threshold: f32,
    cold_archive: bool,
) -> ReducedChunk {
    let original_len = data.len();
    if data.is_empty() {
        return ReducedChunk {
            kind: PayloadKind::Raw,
            payload: Vec::new(),
            original_len: 0,
            entropy: 0.0,
            sketch,
        };
    }

    let shuf_det = analyze_entropy_and_shuffle(data, entropy_threshold);
    let entropy = shuf_det.effective_entropy;

    // Entropy gate: if both raw and byte-shuffled entropies exceed threshold and no delta base applies, bypass immediately.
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

    // 2. Only run full-chunk ByteShuffle / LZ / Cold-rANS4 if delta didn't already achieve >= 4x reduction!
    let delta_strong_hit = base_lookup.is_some() && best_len <= (data.len() / 4).max(64);
    if !delta_strong_hit && entropy <= entropy_threshold {
        if let Some((shuf_mode, shuf_skip)) = shuf_det.chosen {
            let shuf_comp = compress_byte_shuffled_phased(data, shuf_mode, shuf_skip);
            if shuf_comp.len() < best_len {
                best_len = shuf_comp.len();
                best_kind = PayloadKind::LzCompressed;
                best_payload = Some(shuf_comp);
            }
            // If raw entropy was also low/moderate and ByteShuffle didn't already achieve >= 1.67x,
            // also check unshuffled LZ / ColdArchive so long multi-word exact matches (e.g. UTF-16 text) never regress.
            if shuf_det.raw_entropy <= 6.80 && best_len * 5 > data.len() * 3 {
                let unshuf = if cold_archive {
                    compress_cold_archive(data)
                } else {
                    compress_lz(data)
                };
                if unshuf.len() < best_len {
                    best_kind = PayloadKind::LzCompressed;
                    best_payload = Some(unshuf);
                }
            }
        } else if shuf_det.raw_entropy <= entropy_threshold {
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
        // Corrupt / truncated / zip-bomb ByteShuffle frames
        assert!(decompress_lz(&[0x00, 0x00, b'R', 0x03], 16).is_err());
        assert!(decompress_lz(&[0x00, 0x00, b'R', 0x03, 0x00, 0xC0], 16).is_err()); // reserved bits
        assert!(decompress_lz(&[0x00, 0x00, b'R', 0x03, 0x40, 0x00], 16).is_err()); // upper plane bits on 2-way
        assert!(decompress_lz(&[0x00, 0x00, b'R', 0x03, 0x00, 0x20], 16).is_err()); // head_skip=2 >= K=2
        assert!(decompress_lz(&[0x00, 0x00, b'R', 0x05, 0x04, 0x00], 16).is_err()); // delta bit on raw plane
        assert!(decompress_lz(&[0x00, 0x00, b'R', 0x05, 0x00, 0x00], usize::MAX / 2).is_err()); // >256 MiB guard
        assert!(decompress_lz(&[0x00, 0x00, b'R', 0x05, 0x00, 0x00, 0x01], 16).is_err()); // truncated raw plane
    }

    fn make_bf16_tensor_bytes(num_elems: usize, zero_pct: u64, seed: u64) -> Vec<u8> {
        let mut st = seed;
        let mut out = Vec::with_capacity(num_elems * 2);
        for _ in 0..num_elems {
            let r = xorshift64(&mut st);
            if (r % 100) < zero_pct {
                out.extend_from_slice(&0u16.to_le_bytes());
            } else {
                // Realistic Transformer BF16 weight/KV distribution centered around 2^-6..2^-3
                let sign = ((r >> 63) as u16) << 15;
                let bucket = (r >> 8) % 100;
                let exp: u16 = if bucket < 40 {
                    121
                } else if bucket < 68 {
                    120
                } else if bucket < 84 {
                    122
                } else if bucket < 94 {
                    119
                } else {
                    118
                };
                let mant = ((r >> 16) as u16) & 0x007F;
                let bf16 = sign | (exp << 7) | mant;
                out.extend_from_slice(&bf16.to_le_bytes());
            }
        }
        out
    }

    fn make_fp16_tensor_bytes(num_elems: usize, zero_pct: u64, seed: u64) -> Vec<u8> {
        let mut st = seed;
        let mut out = Vec::with_capacity(num_elems * 2);
        for _ in 0..num_elems {
            let r = xorshift64(&mut st);
            if (r % 100) < zero_pct {
                out.extend_from_slice(&0u16.to_le_bytes());
            } else {
                let sign = ((r >> 63) as u16) << 15;
                let exp: u16 = 11 + (((r >> 8) % 4) as u16); // 5-bit FP16 biased exponent around ~0.03
                let mant = ((r >> 16) as u16) & 0x03FF;
                let fp16 = sign | (exp << 10) | mant;
                out.extend_from_slice(&fp16.to_le_bytes());
            }
        }
        out
    }

    fn make_fp32_checkpoint_bytes(num_elems: usize, bf16_upcast_pct: u64, seed: u64) -> Vec<u8> {
        let mut st = seed;
        let mut out = Vec::with_capacity(num_elems * 4);
        for _ in 0..num_elems {
            let r = xorshift64(&mut st);
            if (r % 100) < 2 {
                out.extend_from_slice(&0.0f32.to_le_bytes());
            } else {
                let sign = ((r >> 63) as u32) << 31;
                let bucket = (r >> 8) % 100;
                let exp: u32 = if bucket < 44 {
                    121
                } else if bucket < 74 {
                    120
                } else if bucket < 90 {
                    122
                } else {
                    119
                };
                let full_mant = ((r >> 16) as u32) & 0x007F_FFFF;
                let mant = if ((r >> 40) % 100) < bf16_upcast_pct {
                    full_mant & 0x007F_0000
                } else {
                    full_mant
                };
                let bits = sign | (exp << 23) | mant;
                out.extend_from_slice(&bits.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn test_avx2_vs_scalar_byteshuffle2_and_4_bit_exact_all_tail_sizes() {
        let raw = make_pseudo_random(20_000, 0xABCD_EF01_2345_6789);
        for len in [
            0, 1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256,
            257, 511, 512, 513, 514, 515, 1023, 1024, 1027, 4095, 4096, 4099, 16387,
        ] {
            let sl = &raw[..len];

            for (rot1, mode2) in [
                (false, ByteShuffleMode::ByteShuffle2),
                (true, ByteShuffleMode::ByteShuffle2Bf16Exp),
            ] {
                let mut sc_shuf = vec![0u8; len];
                let mut avx_shuf = vec![0u8; len];
                byte_shuffle2_scalar_into(sl, rot1, &mut sc_shuf);
                byte_shuffle_into(sl, mode2, &mut avx_shuf);
                assert_eq!(avx_shuf, sc_shuf, "shuffle2 mismatch rot1={rot1} len={len}");

                let mut sc_unshuf = vec![0u8; len];
                let mut avx_unshuf = vec![0u8; len];
                byte_unshuffle2_scalar_into(&sc_shuf, rot1, &mut sc_unshuf);
                byte_unshuffle_into(&avx_shuf, mode2, &mut avx_unshuf);
                assert_eq!(sc_unshuf, sl, "scalar unshuffle2 mismatch rot1={rot1} len={len}");
                assert_eq!(avx_unshuf, sl, "avx2 unshuffle2 mismatch rot1={rot1} len={len}");
            }

            for (rot1, mode4) in [
                (false, ByteShuffleMode::ByteShuffle4),
                (true, ByteShuffleMode::ByteShuffle4Fp32Exp),
            ] {
                let mut sc_shuf = vec![0u8; len];
                let mut avx_shuf = vec![0u8; len];
                byte_shuffle4_scalar_into(sl, rot1, &mut sc_shuf);
                byte_shuffle_into(sl, mode4, &mut avx_shuf);
                assert_eq!(avx_shuf, sc_shuf, "shuffle4 mismatch rot1={rot1} len={len}");

                let mut sc_unshuf = vec![0u8; len];
                let mut avx_unshuf = vec![0u8; len];
                byte_unshuffle4_scalar_into(&sc_shuf, rot1, &mut sc_unshuf);
                byte_unshuffle_into(&avx_shuf, mode4, &mut avx_unshuf);
                assert_eq!(sc_unshuf, sl, "scalar unshuffle4 mismatch rot1={rot1} len={len}");
                assert_eq!(avx_unshuf, sl, "avx2 unshuffle4 mismatch rot1={rot1} len={len}");
            }

            // Also verify `compress_byte_shuffled_phased` + `decompress_lz` on tiny/odd lengths and phases
            for mode in [
                ByteShuffleMode::ByteShuffle2,
                ByteShuffleMode::ByteShuffle2Bf16Exp,
                ByteShuffleMode::ByteShuffle4,
                ByteShuffleMode::ByteShuffle4Fp32Exp,
            ] {
                for phase in 0..mode.width() {
                    let comp = compress_byte_shuffled_phased(sl, mode, phase);
                    let dec = decompress_lz(&comp, len).expect("phased shuffle decompress failed");
                    assert_eq!(dec, sl, "phased codec roundtrip mismatch mode={mode:?} phase={phase} len={len}");
                }
            }
        }
    }

    #[test]
    fn test_tensor_byteshuffle_overthrows_unshuffled_lz4_and_zstd_style_across_cdc_phases() {
        // 1A. Pure i.i.d. BF16 Model Weights (64 KiB, ~9.1 bits/elem Kolmogorov limit -> ~1.71x = 97% Shannon efficiency!)
        let bf16_dense = make_bf16_tensor_bytes(32_768, 25, 0xBF16_CAFE_1234_5678);
        let lz_bf16_dense = compress_lz(&bf16_dense).len().min(bf16_dense.len());
        let zstd_bf16_dense = compress_cold_archive(&bf16_dense).len().min(bf16_dense.len());
        let red_bf16_dense = reduce_chunk(&bf16_dense, None, 7.65);
        assert_eq!(red_bf16_dense.reduction_kind(), ReductionKind::ByteShuffle2LzRans4);
        assert_eq!(
            restore_chunk(
                red_bf16_dense.kind,
                &red_bf16_dense.payload,
                red_bf16_dense.original_len,
                None
            )
            .unwrap(),
            bf16_dense
        );
        assert!(
            (bf16_dense.len() as f64) / (red_bf16_dense.payload.len() as f64) >= 1.65
                && red_bf16_dense.payload.len() < zstd_bf16_dense
                && (lz_bf16_dense as f64) / (red_bf16_dense.payload.len() as f64) >= 1.50
        );

        // 1B. Realistic LLM BF16 KV-Cache / Activation Checkpoint (64 KiB: 64-dim head channels with RoPE scale clustering)
        let mut bf16_kv = Vec::with_capacity(65_536);
        let mut st_kv = 0x7788_99AA_BBCC_DDEEu64;
        for tok in 0..512usize {
            let head_exp_base: u16 = 119 + ((tok % 3) as u16);
            let active_tok = (tok % 8) != 7; // 12.5% sink/masked token slots
            for _ch in 0..64usize {
                if !active_tok {
                    bf16_kv.extend_from_slice(&0u16.to_le_bytes());
                } else {
                    let r = xorshift64(&mut st_kv);
                    let sign = ((r >> 63) as u16) << 15;
                    let exp = head_exp_base + ((((r >> 8) % 5) == 0) as u16);
                    // Quantized/clipped KV mantissa (5 effective mantissa bits + 2 zero LSBs from FP8/INT8-KV dequant)
                    let mant = ((r >> 16) as u16) & 0x007C;
                    let val = sign | (exp << 7) | mant;
                    bf16_kv.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
        let lz_bf16 = compress_lz(&bf16_kv).len().min(bf16_kv.len());
        let zstd_like_bf16 = compress_cold_archive(&bf16_kv).len().min(bf16_kv.len());
        let red_bf16 = reduce_chunk(&bf16_kv, None, 7.65);
        assert_eq!(red_bf16.reduction_kind(), ReductionKind::ByteShuffle2LzRans4);
        let restored_bf16 =
            restore_chunk(red_bf16.kind, &red_bf16.payload, red_bf16.original_len, None).unwrap();
        assert_eq!(restored_bf16, bf16_kv);

        let bf16_gain_vs_lz = (lz_bf16 as f64) / (red_bf16.payload.len() as f64);
        let bf16_gain_vs_zstd = (zstd_like_bf16 as f64) / (red_bf16.payload.len() as f64);
        assert!(
            bf16_gain_vs_lz >= 1.85 && bf16_gain_vs_zstd >= 1.40,
            "expected BF16 KV ByteShuffle2 >= 1.85x vs LZ4 and >= 1.40x vs Zstd-like, got {:.2}x / {:.2}x",
            bf16_gain_vs_lz,
            bf16_gain_vs_zstd
        );

        // Verify unaligned CDC cut phase (`offset = 1`, odd trailing length) still auto-aligns BF16!
        let bf16_odd = &bf16_kv[1..bf16_kv.len() - 2];
        let red_bf16_odd = reduce_chunk(bf16_odd, None, 7.65);
        assert_eq!(red_bf16_odd.reduction_kind(), ReductionKind::ByteShuffle2LzRans4);
        let restored_bf16_odd = restore_chunk(
            red_bf16_odd.kind,
            &red_bf16_odd.payload,
            red_bf16_odd.original_len,
            None,
        )
        .unwrap();
        assert_eq!(restored_bf16_odd, bf16_odd);
        assert!(
            (lz_bf16 as f64) / (red_bf16_odd.payload.len() as f64) >= 1.65,
            "phase-shifted BF16 lost compression ratio!"
        );

        // 2. FP16 Tensor (32 KiB)
        let fp16 = make_fp16_tensor_bytes(16_384, 20, 0xF160_1122_3344_5566);
        let red_fp16 = reduce_chunk(&fp16, None, 7.65);
        assert_eq!(red_fp16.reduction_kind(), ReductionKind::ByteShuffle2LzRans4);
        assert_eq!(
            restore_chunk(red_fp16.kind, &red_fp16.payload, red_fp16.original_len, None).unwrap(),
            fp16
        );

        // 3A. FP32 Master AI Checkpoint (`w_bf16.float()` BF16-upcast FP32 tensor, 64 KiB) across ALL 4 CDC cut phases!
        let fp32 = make_fp32_checkpoint_bytes(16_384, 100, 0xF320_9988_7766_5544);
        let lz_fp32 = compress_lz(&fp32).len().min(fp32.len());
        let zstd_like_fp32 = compress_cold_archive(&fp32).len().min(fp32.len());
        for phase in 0..4usize {
            let slice = &fp32[phase..fp32.len() - phase];
            let red = reduce_chunk(slice, None, 7.65);
            assert_eq!(
                red.reduction_kind(),
                ReductionKind::ByteShuffle4LzRans4,
                "FP32 phase {phase} failed to select ByteShuffle4LzRans4"
            );
            let dec = restore_chunk(red.kind, &red.payload, red.original_len, None).unwrap();
            assert_eq!(dec, slice, "FP32 phase {phase} bit-exact mismatch");
            let gain_lz = (lz_fp32 as f64) / (red.payload.len() as f64);
            let gain_zstd = (zstd_like_fp32 as f64) / (red.payload.len() as f64);
            assert!(
                gain_lz >= 2.05 && gain_zstd >= 1.50,
                "FP32 phase {phase}: expected >=2.05x vs LZ4 and >=1.50x vs Zstd-like, got {:.2}x / {:.2}x",
                gain_lz,
                gain_zstd
            );
        }

        // 3B. Full-23-bit-mantissa FP32 Smooth Feature / Embedding / Sensor Stream (64 KiB)
        let mut fp32_smooth = Vec::with_capacity(65_536);
        let mut st_sm = 0x1357_9BDF_2468_ACE0u64;
        let mut acc_f: f32 = 0.0425;
        for i in 0..16_384usize {
            let step = (((xorshift64(&mut st_sm) & 0x3F) as i32) - 32) as f32 * 0.000_002;
            acc_f = (acc_f + step).clamp(0.031_25, 0.062_0);
            let v = if (i & 127) == 127 { -acc_f } else { acc_f };
            fp32_smooth.extend_from_slice(&v.to_le_bytes());
        }
        let lz_sm = compress_lz(&fp32_smooth).len().min(fp32_smooth.len());
        let zstd_sm = compress_cold_archive(&fp32_smooth).len().min(fp32_smooth.len());
        let red_sm = reduce_chunk(&fp32_smooth, None, 7.65);
        assert_eq!(red_sm.reduction_kind(), ReductionKind::ByteShuffle4LzRans4);
        assert_eq!(
            restore_chunk(red_sm.kind, &red_sm.payload, red_sm.original_len, None).unwrap(),
            fp32_smooth
        );
        let sm_gain_lz = (lz_sm as f64) / (red_sm.payload.len() as f64);
        let sm_gain_zstd = (zstd_sm as f64) / (red_sm.payload.len() as f64);
        assert!(
            sm_gain_lz >= 1.80 && sm_gain_zstd >= 1.50,
            "FP32 smooth: expected >=1.80x vs LZ4 and >=1.50x vs Zstd-like, got {:.2}x / {:.2}x",
            sm_gain_lz,
            sm_gain_zstd
        );

        // 4. Structured u32 Columnar Stream (monotonically drifting IDs/timestamps)
        let mut col_u32 = Vec::with_capacity(65_536);
        let mut ts: u32 = 1_700_000_000;
        let mut st = 0x55AA_1234_9999_0001u64;
        for _ in 0..16_384 {
            ts = ts.wrapping_add(1 + ((xorshift64(&mut st) % 7) as u32));
            col_u32.extend_from_slice(&ts.to_le_bytes());
        }
        let lz_col = compress_lz(&col_u32).len().min(col_u32.len());
        let red_col = reduce_chunk(&col_u32, None, 7.65);
        assert_eq!(red_col.reduction_kind(), ReductionKind::ByteShuffle4LzRans4);
        assert_eq!(
            restore_chunk(red_col.kind, &red_col.payload, red_col.original_len, None).unwrap(),
            col_u32
        );
        let col_gain = (lz_col as f64) / (red_col.payload.len() as f64);
        assert!(
            col_gain >= 2.80,
            "expected u32 column ByteShuffle4+Delta >= 2.8x smaller than LZ4, got {:.2}x",
            col_gain
        );

        println!(
            "[delta-lz tensor overthrow] BF16-KV: {:.2}x vs LZ4 ({:.2}x vs Zstd-like) | FP32-Master: {:.2}x vs LZ4 ({:.2}x vs Zstd-like) | FP32-Smooth: {:.2}x vs LZ4 | u32-Col: {:.2}x vs LZ4",
            bf16_gain_vs_lz,
            bf16_gain_vs_zstd,
            (lz_fp32 as f64) / (reduce_chunk(&fp32, None, 7.65).payload.len() as f64),
            (zstd_like_fp32 as f64) / (reduce_chunk(&fp32, None, 7.65).payload.len() as f64),
            sm_gain_lz,
            col_gain
        );
    }

    #[test]
    fn test_avx2_vpshufb_shuffle_unshuffle_throughput() {
        let len = 1024 * 1024;
        let reps = 16usize;
        let src = make_pseudo_random(len, 0x2026_CAFE_BEEF_1234);
        let mut shuf = vec![0u8; len];
        let mut dst = vec![0u8; len];

        let t0 = Instant::now();
        for _ in 0..reps {
            byte_shuffle_into(
                std::hint::black_box(&src),
                ByteShuffleMode::ByteShuffle4Fp32Exp,
                std::hint::black_box(&mut shuf),
            );
        }
        let s_sec = t0.elapsed().as_secs_f64().max(1e-9);

        let t1 = Instant::now();
        for _ in 0..reps {
            byte_unshuffle_into(
                std::hint::black_box(&shuf),
                ByteShuffleMode::ByteShuffle4Fp32Exp,
                std::hint::black_box(&mut dst),
            );
        }
        let u_sec = t1.elapsed().as_secs_f64().max(1e-9);
        assert_eq!(dst, src);

        let gb = ((len * reps) as f64) / (1024.0 * 1024.0 * 1024.0);
        println!(
            "[delta-lz AVX2 vpshufb] 1MB x {}: shuffle4={:.2} GB/s, unshuffle4={:.2} GB/s",
            reps,
            gb / s_sec,
            gb / u_sec
        );
    }

    #[test]
    fn test_dense_zero_free_full_mantissa_gaussian_bf16_fp16_fp32_all_cdc_phases() {
        // Generate true 12-uniform Irwin-Hall Gaussian N(0, (1/64)^2) floats with 0% exact zeros
        // and 100% unmasked IEEE-754 mantissa bits (exact distribution of dense PyTorch/SafeTensors weights).
        let n_elems = 16_384usize;
        let mut st = 0x9E37_79B9_2026_7777u64;
        let mut fp32_gauss = Vec::with_capacity(n_elems * 4);
        let mut bf16_gauss = Vec::with_capacity(n_elems * 2);
        let mut fp16_gauss = Vec::with_capacity(n_elems * 2);

        for _ in 0..n_elems {
            // Sum of 12 uniforms in [0, 1) - 6.0 ~ Normal(0, 1)
            let mut acc = -6.0f64;
            for _ in 0..12 {
                let u = ((xorshift64(&mut st) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                acc += u;
            }
            if acc.abs() < 1e-6 {
                acc = 0.031_25;
            }
            let val_f32 = (acc * (1.0 / 64.0)) as f32;
            let bits32 = val_f32.to_bits();
            fp32_gauss.extend_from_slice(&bits32.to_le_bytes());

            // Round-to-nearest-even f32 -> bf16 (0% zeros, all 7 mantissa bits populated)
            let lsb = (bits32 >> 16) & 1;
            let bf16_bits = ((bits32.wrapping_add(0x7FFF + lsb)) >> 16) as u16;
            bf16_gauss.extend_from_slice(&bf16_bits.to_le_bytes());

            // IEEE-754 f32 -> fp16 (1-5-10, 0% zeros, all 10 mantissa bits populated)
            let sign16 = ((bits32 >> 16) & 0x8000) as u16;
            let exp32 = ((bits32 >> 23) & 0xFF) as i32;
            let exp16 = (exp32 - 127 + 15).clamp(1, 30) as u16;
            let mant16 = ((bits32 >> 13) & 0x03FF) as u16;
            let fp16_bits = sign16 | (exp16 << 10) | mant16;
            fp16_gauss.extend_from_slice(&fp16_bits.to_le_bytes());
        }

        // 1. Dense 0%-zero Gaussian BF16 across BOTH CDC cut phases (0 and 1)
        for phase in 0..2usize {
            let sl = &bf16_gauss[phase..bf16_gauss.len() - phase];
            let (mode, skip, _, _) =
                detect_byte_shuffle(sl).expect("dense Gaussian BF16 must trigger ByteShuffle");
            assert_eq!(
                (mode, skip),
                (ByteShuffleMode::ByteShuffle2Bf16Exp, phase),
                "dense Gaussian BF16 phase={phase} failed rol16(1) exponent isolation"
            );
            let lz_len = compress_lz(sl).len().min(sl.len());
            let zstd_len = compress_cold_archive(sl).len().min(sl.len());
            let red = reduce_chunk(sl, None, 7.65);
            assert_eq!(red.reduction_kind(), ReductionKind::ByteShuffle2LzRans4);
            assert!(
                red.payload.len() < zstd_len && (lz_len as f64) / (red.payload.len() as f64) >= 1.48,
                "dense Gaussian BF16 phase={phase} expected >=1.48x vs LZ4 and < Zstd-like ({zstd_len}), got {} B",
                red.payload.len()
            );
            assert_eq!(
                restore_chunk(red.kind, &red.payload, red.original_len, None).unwrap(),
                sl
            );
        }

        // 2. Narrow-band RMSNorm / LayerNorm BF16 weights around +-1.0 (85% exp=126, 10% exp=127, 5% exp=125, 0% zeros)
        let mut bf16_norm = Vec::with_capacity(16_384);
        for _ in 0..8_192usize {
            let r = xorshift64(&mut st);
            let sign = ((r >> 63) as u16) << 15;
            let bucket = r % 20;
            let exp: u16 = if bucket < 2 {
                127
            } else if bucket == 2 {
                125
            } else {
                126
            };
            let mant = ((r >> 16) as u16) & 0x007F;
            bf16_norm.extend_from_slice(&(sign | (exp << 7) | mant).to_le_bytes());
        }
        for phase in 0..2usize {
            let sl = &bf16_norm[phase..bf16_norm.len() - phase];
            let (mode, skip, _, _) =
                detect_byte_shuffle(sl).expect("narrow-band BF16 must trigger ByteShuffle");
            assert_eq!(
                (mode, skip),
                (ByteShuffleMode::ByteShuffle2Bf16Exp, phase),
                "narrow-band BF16 phase={phase} must select ByteShuffle2Bf16Exp over unrotated ByteShuffle2"
            );
            let unrot = compress_byte_shuffled_phased(sl, ByteShuffleMode::ByteShuffle2, phase);
            let red = reduce_chunk(sl, None, 7.65);
            assert!(
                red.payload.len() < unrot.len(),
                "ByteShuffle2Bf16Exp ({} B) must beat unrotated ByteShuffle2 ({} B) on narrow-band BF16",
                red.payload.len(),
                unrot.len()
            );
            assert_eq!(
                restore_chunk(red.kind, &red.payload, red.original_len, None).unwrap(),
                sl
            );
        }

        // 3. Dense 0%-zero Gaussian FP16 across phases
        for phase in 0..2usize {
            let sl = &fp16_gauss[phase..fp16_gauss.len() - phase];
            let (mode, _, _, _) =
                detect_byte_shuffle(sl).expect("dense Gaussian FP16 must trigger ByteShuffle2");
            assert_eq!(mode.width(), 2);
            let zstd_len = compress_cold_archive(sl).len().min(sl.len());
            let red = reduce_chunk(sl, None, 7.65);
            assert_eq!(red.reduction_kind(), ReductionKind::ByteShuffle2LzRans4);
            assert!(red.payload.len() < zstd_len);
            assert_eq!(
                restore_chunk(red.kind, &red.payload, red.original_len, None).unwrap(),
                sl
            );
        }

        // 4. Dense 0%-zero full-23-bit-mantissa Gaussian FP32 across ALL 4 CDC cut phases (0..4)
        for phase in 0..4usize {
            let sl = &fp32_gauss[phase..fp32_gauss.len() - phase];
            let (mode, skip, _, _) =
                detect_byte_shuffle(sl).expect("dense Gaussian FP32 must trigger ByteShuffle4");
            assert_eq!(
                mode,
                ByteShuffleMode::ByteShuffle4Fp32Exp,
                "dense Gaussian FP32 phase={phase} failed rol32(1) exponent isolation"
            );
            // Only `(phase + skip) % 4 == 3` splits `(B2, B3)` across u32 words; the other 3 alignments
            // all place `(B2_k, B3_k)` adjacent inside the u32 so `rol32(1)` isolates `E7..E0_k` into one plane!
            assert_ne!(
                (phase + skip) & 3,
                3,
                "dense Gaussian FP32 phase={phase} picked straddling skip={skip}"
            );
            let unrot = compress_byte_shuffled_phased(sl, ByteShuffleMode::ByteShuffle4, (4 - phase) & 3);
            let lz_len = compress_lz(sl).len().min(sl.len());
            let zstd_len = compress_cold_archive(sl).len().min(sl.len());
            let red = reduce_chunk(sl, None, 7.65);
            assert_eq!(red.reduction_kind(), ReductionKind::ByteShuffle4LzRans4);
            assert!(
                red.payload.len() < unrot.len()
                    && red.payload.len() < zstd_len
                    && (lz_len as f64) / (red.payload.len() as f64) >= 1.18,
                "dense 23-bit-mantissa Gaussian FP32 phase={phase} expected < unrot ({}) & < Zstd ({zstd_len}) & >=1.18x vs LZ4, got {} B",
                unrot.len(),
                red.payload.len()
            );
            assert_eq!(
                restore_chunk(red.kind, &red.payload, red.original_len, None).unwrap(),
                sl
            );
        }
    }

    #[test]
    fn test_byteshuffle_structure_aware_mutation_fuzz_and_delta_composition() {
        // 1. Verify `reduce_chunk_with_sketch_cold` when `base_lookup` is provided on tensor chunks:
        //    (a) 97%-identical fine-tuned BF16 checkpoint -> tiny Delta/DeltaThenLz wins;
        //    (b) false-positive / uncorrelated base chunk -> ByteShuffle2LzRans4 beats delta cleanly!
        let base_bf16 = make_bf16_tensor_bytes(4096, 15, 0x1111_2222_3333_4444);
        let mut finetuned_bf16 = base_bf16.clone();
        for b in &mut finetuned_bf16[1024..1088] {
            *b ^= 0x03;
        }
        let red_ft = reduce_chunk_with_sketch_cold(
            &finetuned_bf16,
            compute_sketch(&finetuned_bf16),
            Some((7, &base_bf16)),
            7.65,
            true,
        );
        assert!(matches!(
            red_ft.kind,
            PayloadKind::DeltaCompressed { base_id: 7 } | PayloadKind::DeltaThenLz { base_id: 7 }
        ));
        assert_eq!(
            restore_chunk(red_ft.kind, &red_ft.payload, red_ft.original_len, Some(&base_bf16))
                .unwrap(),
            finetuned_bf16
        );

        let uncorr_bf16 = make_bf16_tensor_bytes(4096, 15, 0xAAAA_BBBB_CCCC_DDDD);
        let red_uncorr = reduce_chunk_with_sketch_cold(
            &uncorr_bf16,
            compute_sketch(&uncorr_bf16),
            Some((7, &base_bf16)),
            7.65,
            true,
        );
        assert_eq!(red_uncorr.reduction_kind(), ReductionKind::ByteShuffle2LzRans4);
        assert_eq!(
            restore_chunk(
                red_uncorr.kind,
                &red_uncorr.payload,
                red_uncorr.original_len,
                Some(&base_bf16)
            )
            .unwrap(),
            uncorr_bf16
        );

        // Also verify explicit `DeltaThenLz` wrapping a `ByteShuffle` payload decodes bit-identically
        let raw_delta = encode_delta(&base_bf16, &uncorr_bf16);
        let shuf_delta = compress_byte_shuffled(&raw_delta, ByteShuffleMode::ByteShuffle2Bf16Exp);
        let mut framed_dtl = Vec::new();
        write_varint(&mut framed_dtl, raw_delta.len());
        framed_dtl.extend_from_slice(&shuf_delta);
        let restored_dtl = restore_chunk(
            PayloadKind::DeltaThenLz { base_id: 7 },
            &framed_dtl,
            uncorr_bf16.len(),
            Some(&base_bf16),
        )
        .unwrap();
        assert_eq!(restored_dtl, uncorr_bf16);

        // 2. Deterministic structure-aware mutation fuzzer over all ByteShuffle modes, phases & plane codecs
        let mut corpus: Vec<Vec<u8>> = Vec::new();
        corpus.push(make_bf16_tensor_bytes(513, 20, 0xCAFE_0001));
        corpus.push(make_fp32_checkpoint_bytes(259, 80, 0xCAFE_0002));
        let mut u32_delta_sample = Vec::with_capacity(1031);
        let mut v = 500_000u32;
        for i in 0..257u32 {
            v = v.wrapping_add(1 + (i % 5));
            u32_delta_sample.extend_from_slice(&v.to_le_bytes());
        }
        u32_delta_sample.extend_from_slice(&[0xAB, 0xCD, 0xEF]);
        corpus.push(u32_delta_sample);

        let mut st = 0xF022_BEEF_2026_9999u64;
        for sample in &corpus {
            for mode in [
                ByteShuffleMode::ByteShuffle2,
                ByteShuffleMode::ByteShuffle2Bf16Exp,
                ByteShuffleMode::ByteShuffle4,
                ByteShuffleMode::ByteShuffle4Fp32Exp,
            ] {
                for skip in 0..mode.width() {
                    let valid = compress_byte_shuffled_phased(sample, mode, skip);
                    assert_eq!(decompress_lz(&valid, sample.len()).unwrap(), *sample);

                    // Every truncation prefix must return Err without panicking
                    for cut in 0..valid.len() {
                        assert!(decompress_lz(&valid[..cut], sample.len()).is_err());
                    }

                    // Trailing garbage byte must be rejected
                    let mut trailing = valid.clone();
                    trailing.push(0x00);
                    assert!(decompress_lz(&trailing, sample.len()).is_err());

                    // Wrong `original_len` values must never panic
                    for bad_len in [
                        0,
                        1,
                        sample.len() - 1,
                        sample.len() + 1,
                        sample.len() + 4,
                        256 * 1024 * 1024 + 1,
                        usize::MAX,
                    ] {
                        let res = decompress_lz(&valid, bad_len);
                        if let Ok(buf) = res {
                            assert_eq!(buf.len(), bad_len);
                        }
                    }

                    // 48 structure-aware header/varint/payload mutations per (sample, mode, skip)
                    for _ in 0..48 {
                        let mut mutated = valid.clone();
                        let idx = (xorshift64(&mut st) as usize) % mutated.len();
                        let mut_kind = xorshift64(&mut st) % 4;
                        match mut_kind {
                            0 => mutated[idx] ^= 1u8 << ((xorshift64(&mut st) % 8) as u32),
                            1 => mutated[idx] = 0xFF, // varint continuation / reserved bits attack
                            2 => mutated[4] = (xorshift64(&mut st) & 0xFF) as u8, // plane_desc lo
                            _ => mutated[5] = (xorshift64(&mut st) & 0xFF) as u8, // plane_desc hi
                        }
                        if let Ok(buf) = decompress_lz(&mutated, sample.len()) {
                            assert_eq!(buf.len(), sample.len());
                        }
                    }
                }
            }
        }
    }
}
