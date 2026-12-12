// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

/// Configuration for VectorCDC content-defined chunking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkConfig {
    pub min_size: usize,
    pub avg_size: usize,
    pub max_size: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            min_size: 4096,
            avg_size: 16384,
            max_size: 65536,
        }
    }
}

// 3-round 4-bit Nibble Feistel bijection tables: maps every byte 0..=255 1-to-1 onto 0..=255,
// eliminating distribution skew on ASCII/UTF-8/JSON/code while keeping constant runs flat.
const FEISTEL_F1: [u8; 16] = [
    0xD, 0x4, 0xB, 0x1, 0x8, 0xE, 0x2, 0xF, 0x6, 0xC, 0x3, 0x9, 0x0, 0xA, 0x7, 0x5,
];
const FEISTEL_F2: [u8; 16] = [
    0x7, 0xE, 0x3, 0x9, 0xC, 0x0, 0xA, 0x5, 0xF, 0x2, 0x8, 0xD, 0x4, 0xB, 0x1, 0x6,
];
const FEISTEL_F3: [u8; 16] = [
    0xB, 0x2, 0xF, 0x6, 0x1, 0xC, 0x9, 0x4, 0xE, 0x7, 0x0, 0xA, 0xD, 0x3, 0x5, 0x8,
];

const S_LUT: [u8; 256] = build_s_lut();

const fn feistel_s_const(b: u8) -> u8 {
    let lo0 = b & 0x0F;
    let hi0 = (b >> 4) & 0x0F;
    let hi1 = hi0 ^ FEISTEL_F1[lo0 as usize];
    let lo1 = lo0 ^ FEISTEL_F2[hi1 as usize];
    let hi2 = hi1 ^ FEISTEL_F3[lo1 as usize];
    (hi2 << 4) | lo1
}

const fn build_s_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = feistel_s_const(i as u8);
        i += 1;
    }
    lut
}

// Exact discrete probability numerator sum_{v=1}^{255} v^8 for strict local maximum over 8 i.i.d. Uniform(0..255) neighbors.
const P_MAX_8_NUM: u128 = compute_p_max_8_num();
const P_MAX_8_DEN: f64 = 4_722_366_482_869_645_213_696.0; // 256.0^9

const fn compute_p_max_8_num() -> u128 {
    let mut sum: u128 = 0;
    let mut v: u128 = 1;
    while v < 256 {
        let v2 = v * v;
        let v4 = v2 * v2;
        let v8 = v4 * v4;
        sum += v8;
        v += 1;
    }
    sum
}

const FLANK_MARGIN: usize = 32;

#[derive(Debug, Clone, Copy)]
struct CutParams {
    threshold32: u32,
    use_pregate16: bool,
}

#[inline]
fn compute_cut_params(cfg: &ChunkConfig) -> Option<CutParams> {
    let min_size = cfg.min_size.max(1);
    if min_size < FLANK_MARGIN {
        return None;
    }
    let expected_scan = cfg.avg_size.saturating_sub(min_size).max(1);
    if expected_scan < 64 {
        return None;
    }
    let p_max8 = (P_MAX_8_NUM as f64) / P_MAX_8_DEN;
    let use_pregate16 = expected_scan >= 512;
    let p_simd = if use_pregate16 { p_max8 / 16.0 } else { p_max8 };
    let target_q = 1.0 / ((expected_scan as f64) * p_simd);
    let t = (target_q * 4_294_967_296.0).round().clamp(1.0, 4_294_967_295.0) as u32;
    Some(CutParams {
        threshold32: t,
        use_pregate16,
    })
}

/// Disjoint flanking Gear-window 32-bit hash over `[pos - 29 .. pos - 5)` and `[pos + 6 .. pos + 30)`.
/// Completely disjoint from the local-extremum & pre-gate core `[pos - 5 ..= pos + 5]`.
#[inline(always)]
unsafe fn gear_flank_u32(ptr: *const u8, pos: usize) -> u32 {
    let l0 = u64::from_le_bytes(*(ptr.add(pos - 29) as *const [u8; 8]));
    let l1 = u64::from_le_bytes(*(ptr.add(pos - 21) as *const [u8; 8]));
    let l2 = u64::from_le_bytes(*(ptr.add(pos - 13) as *const [u8; 8]));
    let r0 = u64::from_le_bytes(*(ptr.add(pos + 6) as *const [u8; 8]));
    let r1 = u64::from_le_bytes(*(ptr.add(pos + 14) as *const [u8; 8]));
    let r2 = u64::from_le_bytes(*(ptr.add(pos + 22) as *const [u8; 8]));

    let mut h = l0.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ l1.rotate_left(17).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ l2.rotate_left(31).wrapping_mul(0x94D0_49BB_1331_11EB);
    let g = r0.wrapping_mul(0xD6E8_FEB8_6659_FD93)
        ^ r1.rotate_left(23).wrapping_mul(0xA5A3_564E_27F8_862D)
        ^ r2.rotate_left(41).wrapping_mul(0xE703_7ED1_A0B4_28DB);
    h = (h ^ g).wrapping_add(0x517C_C1B7_2722_0A95);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h >> 32) as u32
}

#[inline]
fn find_cut_scalar_small(
    data: &[u8],
    scan_start: usize,
    scan_end: usize,
    expected_scan: usize,
) -> Option<usize> {
    let threshold = (4_294_967_296u64 / (expected_scan.max(1) as u64)).clamp(1, u32::MAX as u64) as u32;
    let mut i = scan_start;
    while i < scan_end {
        let s0 = S_LUT[data[i] as usize];
        let s1 = S_LUT[data[i + 1] as usize];
        if s0 != s1 {
            let v = ((s0 as u64) << 8 | (s1 as u64) | ((data[i + 2] as u64) << 16))
                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mix = ((v ^ (v >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 32) as u32;
            if mix < threshold {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

#[inline]
fn find_cut_scalar(
    data: &[u8],
    scan_start: usize,
    scan_end: usize,
    params: CutParams,
) -> Option<usize> {
    let ptr = data.as_ptr();
    let mut i = scan_start;
    while i < scan_end {
        let sc = S_LUT[data[i] as usize];
        if params.use_pregate16 {
            let sm5 = S_LUT[data[i - 5] as usize];
            let sp5 = S_LUT[data[i + 5] as usize];
            if ((sm5.wrapping_add(sp5) ^ 0xA5) & 0xF0) != 0 {
                i += 1;
                continue;
            }
        }
        let neigh = S_LUT[data[i - 4] as usize]
            .max(S_LUT[data[i - 3] as usize])
            .max(S_LUT[data[i - 2] as usize])
            .max(S_LUT[data[i - 1] as usize])
            .max(S_LUT[data[i + 1] as usize])
            .max(S_LUT[data[i + 2] as usize])
            .max(S_LUT[data[i + 3] as usize])
            .max(S_LUT[data[i + 4] as usize]);
        if sc > neigh {
            let h = unsafe { gear_flank_u32(ptr, i) };
            if h < params.threshold32 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn feistel_s_avx2(
    v: std::arch::x86_64::__m256i,
    f1: std::arch::x86_64::__m256i,
    f2: std::arch::x86_64::__m256i,
    f3: std::arch::x86_64::__m256i,
    mask_0f: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let lo0 = _mm256_and_si256(v, mask_0f);
    let hi0 = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
    let hi1 = _mm256_xor_si256(hi0, _mm256_shuffle_epi8(f1, lo0));
    let lo1 = _mm256_xor_si256(lo0, _mm256_shuffle_epi8(f2, hi1));
    let hi2 = _mm256_xor_si256(hi1, _mm256_shuffle_epi8(f3, lo1));
    _mm256_or_si256(_mm256_slli_epi16(hi2, 4), lo1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_cut_avx2(
    data: &[u8],
    scan_start: usize,
    scan_end: usize,
    params: CutParams,
) -> Option<usize> {
    use std::arch::x86_64::*;

    let ptr = data.as_ptr();
    let mut i = scan_start;

    if i >= 32 && i + 32 <= scan_end && i + 64 <= data.len() {
        let f1_128 = _mm_loadu_si128(FEISTEL_F1.as_ptr() as *const __m128i);
        let f2_128 = _mm_loadu_si128(FEISTEL_F2.as_ptr() as *const __m128i);
        let f3_128 = _mm_loadu_si128(FEISTEL_F3.as_ptr() as *const __m128i);
        let f1 = _mm256_broadcastsi128_si256(f1_128);
        let f2 = _mm256_broadcastsi128_si256(f2_128);
        let f3 = _mm256_broadcastsi128_si256(f3_128);
        let mask_0f = _mm256_set1_epi8(0x0F);
        let vec_a5 = _mm256_set1_epi8(0xA5u8 as i8);
        let vec_f0 = _mm256_set1_epi8(0xF0u8 as i8);
        let zero = _mm256_setzero_si256();

        // 100% in-register sliding YMM pipeline (0 stack stores, 0 store-forwarding stalls!):
        let mut v_prev = feistel_s_avx2(
            _mm256_loadu_si256(ptr.add(i - 32) as *const __m256i),
            f1,
            f2,
            f3,
            mask_0f,
        );
        let mut v_cur = feistel_s_avx2(
            _mm256_loadu_si256(ptr.add(i) as *const __m256i),
            f1,
            f2,
            f3,
            mask_0f,
        );

        while i + 32 <= scan_end && i + 64 <= data.len() {
            let v_next = feistel_s_avx2(
                _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i),
                f1,
                f2,
                f3,
                mask_0f,
            );

            let v_left = _mm256_permute2x128_si256(v_prev, v_cur, 0x21);
            let v_right = _mm256_permute2x128_si256(v_cur, v_next, 0x21);

            let l0 = _mm256_max_epu8(
                _mm256_alignr_epi8(v_cur, v_left, 12),
                _mm256_alignr_epi8(v_cur, v_left, 13),
            );
            let l1 = _mm256_max_epu8(
                _mm256_alignr_epi8(v_cur, v_left, 14),
                _mm256_alignr_epi8(v_cur, v_left, 15),
            );
            let r0 = _mm256_max_epu8(
                _mm256_alignr_epi8(v_right, v_cur, 1),
                _mm256_alignr_epi8(v_right, v_cur, 2),
            );
            let r1 = _mm256_max_epu8(
                _mm256_alignr_epi8(v_right, v_cur, 3),
                _mm256_alignr_epi8(v_right, v_cur, 4),
            );
            let neigh8 = _mm256_max_epu8(_mm256_max_epu8(l0, l1), _mm256_max_epu8(r0, r1));
            let not_gt = _mm256_cmpeq_epi8(_mm256_subs_epu8(v_cur, neigh8), zero);

            let mut mask = if params.use_pregate16 {
                let s_m5 = _mm256_alignr_epi8(v_cur, v_left, 11);
                let s_p5 = _mm256_alignr_epi8(v_right, v_cur, 5);
                let pg = _mm256_and_si256(
                    _mm256_xor_si256(_mm256_add_epi8(s_m5, s_p5), vec_a5),
                    vec_f0,
                );
                let pg_ok = _mm256_cmpeq_epi8(pg, zero);
                _mm256_movemask_epi8(_mm256_andnot_si256(not_gt, pg_ok)) as u32
            } else {
                (!_mm256_movemask_epi8(not_gt)) as u32
            };

            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                let pos = i + bit;
                if gear_flank_u32(ptr, pos) < params.threshold32 {
                    return Some(pos);
                }
                mask &= mask - 1;
            }

            v_prev = v_cur;
            v_cur = v_next;
            i += 32;
        }
    }

    if i < scan_end {
        return find_cut_scalar(data, i, scan_end, params);
    }

    None
}

/// Computes chunk cut offsets (end index of each chunk) using the scalar implementation.
pub fn chunk_boundaries_scalar(data: &[u8], cfg: &ChunkConfig) -> Vec<usize> {
    if data.is_empty() {
        return Vec::new();
    }
    let min_size = cfg.min_size.max(1);
    let max_size = cfg.max_size.max(min_size);
    let params = compute_cut_params(cfg);
    let expected_scan = cfg.avg_size.saturating_sub(min_size).max(1);

    let mut cuts = Vec::with_capacity(data.len() / cfg.avg_size.max(1) + 1);
    let mut start = 0usize;

    while start < data.len() {
        let limit = (start + max_size).min(data.len());
        let scan_start = start + min_size;

        let cut = match params {
            Some(p) => {
                let scan_end = limit.min(data.len().saturating_sub(FLANK_MARGIN));
                if scan_start < scan_end {
                    find_cut_scalar(data, scan_start, scan_end, p).unwrap_or(limit)
                } else {
                    limit
                }
            }
            None => {
                let scan_end = limit.min(data.len().saturating_sub(2));
                if scan_start < scan_end {
                    find_cut_scalar_small(data, scan_start, scan_end, expected_scan).unwrap_or(limit)
                } else {
                    limit
                }
            }
        };

        cuts.push(cut);
        start = cut;
    }

    cuts
}

/// Computes chunk cut offsets (end index of each chunk) using AVX2 when available,
/// falling back to the bit-identical scalar implementation.
pub fn chunk_boundaries_avx2_or_scalar(data: &[u8], cfg: &ChunkConfig) -> Vec<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { chunk_boundaries_avx2_impl(data, cfg) };
        }
    }
    chunk_boundaries_scalar(data, cfg)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn chunk_boundaries_avx2_impl(data: &[u8], cfg: &ChunkConfig) -> Vec<usize> {
    if data.is_empty() {
        return Vec::new();
    }
    let min_size = cfg.min_size.max(1);
    let max_size = cfg.max_size.max(min_size);
    let params = compute_cut_params(cfg);
    let expected_scan = cfg.avg_size.saturating_sub(min_size).max(1);

    let mut cuts = Vec::with_capacity(data.len() / cfg.avg_size.max(1) + 1);
    let mut start = 0usize;

    while start < data.len() {
        let limit = (start + max_size).min(data.len());
        let scan_start = start + min_size;

        let cut = match params {
            Some(p) => {
                let scan_end = limit.min(data.len().saturating_sub(FLANK_MARGIN));
                if scan_start < scan_end {
                    find_cut_avx2(data, scan_start, scan_end, p).unwrap_or(limit)
                } else {
                    limit
                }
            }
            None => {
                let scan_end = limit.min(data.len().saturating_sub(2));
                if scan_start < scan_end {
                    find_cut_scalar_small(data, scan_start, scan_end, expected_scan).unwrap_or(limit)
                } else {
                    limit
                }
            }
        };

        cuts.push(cut);
        start = cut;
    }

    cuts
}
