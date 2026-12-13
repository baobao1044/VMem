// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Adaptive Variable-Width PFOR (`hyperram_varpfor`): Hybrid Sub-Byte Homomorphic `vpsadbw` +
//! 8-Lane Transposed SIMD Bit-Packing Kernels (`edition = "2021"`, pure `std`).
//!
//! Candidate widths `b in {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32}`:
//! - `b == 0`: Constant block (0 payload bytes; O(1) `sum_u64`, `count_ge`, `count_between`).
//! - `b in {1, 2, 4, 8}`: Linear sub-byte / byte layout processed directly in compressed form via
//!   AVX2 `_mm256_sad_epu8` (`vpsadbw`) and `_mm256_shuffle_epi8` (`vpshufb`) nibble/crumb LUTs
//!   with ZERO 32-bit reconstruction.
//! - `b in {3, 5, 6, 7, 10, 12, 16, 32}`: 8-lane transposed SIMD bit-packing (`in_block = 8*t + lane`
//!   stored inside 32-bit AVX2 `lane`), unpacked in-register via compile-time `_mm256_srli_epi32` /
//!   `_mm256_srlv_epi32` with ZERO cross-lane permutes.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Block length in elements (1024 tuples = 128 x 8 AVX2 32-bit lanes).
pub const VARPFOR_BLOCK_LEN: usize = 1024;

/// Candidate bit-widths evaluated by the Minimum-Cost Optimal Bit-Width Selector.
pub const CANDIDATE_WIDTHS: [u8; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32];

/// Maximum value representable in a `bw`-bit packed slot (`2^bw - 1`, or `0` for `bw == 0`,
/// `u32::MAX` for `bw == 32`).
#[inline]
pub const fn max_packed_value(bw: u8) -> u32 {
    if bw == 0 {
        0
    } else if bw >= 32 {
        u32::MAX
    } else {
        (1u32 << bw) - 1
    }
}

/// Packed payload byte size for one 1024-tuple block at bit-width `bw` (`128 * bw` bytes).
#[inline]
pub const fn packed_block_bytes(bw: u8) -> usize {
    128 * (bw as usize)
}

/// Microarchitectural ALU decode/unpack cost bias (in byte-equivalent units) for width `bw`.
///
/// Favors zero-payload `Constant` (`0`) and hardware-aligned byte/word homomorphic kernels
/// (`8, 16, 32` -> `0`; sub-byte `1, 2, 4` -> `4`) when an unaligned bit-packed candidate
/// saves fewer bytes than its bit-stitching + patch overhead.
#[inline]
pub const fn alu_cost_bias(bw: u8) -> usize {
    match bw {
        0 | 8 | 16 | 32 => 0,
        1 | 2 | 4 => 4,
        6 | 12 => 16,
        3 | 5 | 7 | 10 => 24,
        _ => 32,
    }
}

/// Minimum-Cost Optimal Bit-Width Selector across `CANDIDATE_WIDTHS`:
/// `b* = argmin_b (packed_bytes(b) + exception_patch_bytes(b) + alu_cost_bias(b))`
/// where each sparse additive patch `(u16_idx, u32_extra_delta)` costs `2 + 4 = 6` bytes.
///
/// Note: `b == 0` is strictly reserved for `Constant` blocks (`max_delta == 0`, 0 payload bytes,
/// 0 exceptions, O(1) queries).
///
/// Returns `(base, max_delta, best_bw, exc_count)`.
pub fn select_optimal_width(chunk: &[u32]) -> (u32, u32, u8, usize) {
    debug_assert!(!chunk.is_empty() && chunk.len() <= VARPFOR_BLOCK_LEN);
    let mut min_v = u32::MAX;
    let mut max_v = 0u32;
    for &v in chunk {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    let max_delta = max_v - min_v;
    if max_delta == 0 {
        return (min_v, 0, 0, 0);
    }

    let mut hist = [0usize; 33];
    for &v in chunk {
        let d = v - min_v;
        let req = if d == 0 {
            0
        } else {
            (32 - d.leading_zeros()) as usize
        };
        hist[req] += 1;
    }

    // Prefix / suffix exception count: `exc_above[b]` = number of elements requiring > `b` bits.
    let mut exc_above = [0usize; 33];
    let mut running = 0usize;
    for b in (0..=32).rev() {
        exc_above[b] = running;
        running += hist[b];
    }

    let mut best_bw = 32u8;
    let mut best_exc = 0usize;
    let mut best_cost = packed_block_bytes(32) + alu_cost_bias(32);
    // Standard PFOR outlier density guard (<= 12.5% of chunk tuples, preventing pathological
    // scalar patch explosion on short tail blocks).
    let max_exc = (chunk.len() >> 3).max(2);

    // Evaluate every non-zero candidate width in CANDIDATE_WIDTHS (skipping 0 since max_delta > 0).
    for &bw in &CANDIDATE_WIDTHS[1..] {
        let exc = exc_above[bw as usize];
        if exc > max_exc {
            continue;
        }
        let patch_bytes = 6 * exc;
        let cost = packed_block_bytes(bw) + patch_bytes + alu_cost_bias(bw);
        if cost < best_cost {
            best_cost = cost;
            best_bw = bw;
            best_exc = exc;
        }
    }

    (min_v, max_delta, best_bw, best_exc)
}

// ============================================================================
// Block Packing & Random-Access Slot Extraction
// ============================================================================

/// Packs 1024 saturated slot values `slots[0..1024]` (`0` in tail padding `blen..1024`) into `out`.
pub fn pack_block_1024(slots: &[u32; VARPFOR_BLOCK_LEN], bw: u8, out: &mut [u8]) {
    assert_eq!(out.len(), packed_block_bytes(bw));
    match bw {
        0 => {}
        1 => {
            for j in 0..128 {
                let base = j * 8;
                let mut byte = 0u8;
                for k in 0..8 {
                    byte |= ((slots[base + k] & 1) as u8) << k;
                }
                out[j] = byte;
            }
        }
        2 => {
            for j in 0..256 {
                let base = j * 4;
                out[j] = ((slots[base] & 3) as u8)
                    | (((slots[base + 1] & 3) as u8) << 2)
                    | (((slots[base + 2] & 3) as u8) << 4)
                    | (((slots[base + 3] & 3) as u8) << 6);
            }
        }
        4 => {
            for j in 0..512 {
                let base = j * 2;
                out[j] = ((slots[base] & 0x0F) as u8) | (((slots[base + 1] & 0x0F) as u8) << 4);
            }
        }
        8 => {
            for j in 0..1024 {
                out[j] = (slots[j] & 0xFF) as u8;
            }
        }
        32 => {
            for (i, &v) in slots.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        3 | 5 | 6 | 7 | 10 | 12 | 16 => {
            out.fill(0);
            let mask = (1u32 << bw) - 1;
            let bw_usize = bw as usize;
            for t in 0..128 {
                let bit_pos = t * bw_usize;
                let w_idx = bit_pos >> 5;
                let shift = bit_pos & 31;
                for lane in 0..8 {
                    let v = slots[t * 8 + lane] & mask;
                    let off0 = w_idx * 32 + lane * 4;
                    let w0 = u32::from_le_bytes([
                        out[off0],
                        out[off0 + 1],
                        out[off0 + 2],
                        out[off0 + 3],
                    ]) | (v << shift);
                    out[off0..off0 + 4].copy_from_slice(&w0.to_le_bytes());

                    if shift + bw_usize > 32 {
                        let off1 = off0 + 32;
                        let w1 = u32::from_le_bytes([
                            out[off1],
                            out[off1 + 1],
                            out[off1 + 2],
                            out[off1 + 3],
                        ]) | (v >> (32 - shift));
                        out[off1..off1 + 4].copy_from_slice(&w1.to_le_bytes());
                    }
                }
            }
        }
        _ => panic!("unsupported VarWidthPforColumn bit-width {}", bw),
    }
}

/// Extracts a single packed slot value `s_i` (`in_block in 0..1024`) in O(1).
#[inline]
pub fn get_packed_slot(block: &[u8], bw: u8, in_block: usize) -> u32 {
    match bw {
        0 => 0,
        1 => ((block[in_block >> 3] >> (in_block & 7)) & 1) as u32,
        2 => ((block[in_block >> 2] >> ((in_block & 3) << 1)) & 3) as u32,
        4 => ((block[in_block >> 1] >> ((in_block & 1) << 2)) & 0x0F) as u32,
        8 => block[in_block] as u32,
        32 => {
            let off = in_block * 4;
            u32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]])
        }
        _ => {
            let t = in_block >> 3;
            let lane = in_block & 7;
            let bit_pos = t * (bw as usize);
            let w_idx = bit_pos >> 5;
            let shift = bit_pos & 31;
            let mask = (1u32 << bw) - 1;
            let off0 = w_idx * 32 + lane * 4;
            let w0 = u32::from_le_bytes([
                block[off0],
                block[off0 + 1],
                block[off0 + 2],
                block[off0 + 3],
            ]);
            if shift + (bw as usize) <= 32 {
                (w0 >> shift) & mask
            } else {
                let off1 = off0 + 32;
                let w1 = u32::from_le_bytes([
                    block[off1],
                    block[off1 + 1],
                    block[off1 + 2],
                    block[off1 + 3],
                ]);
                ((w0 >> shift) | (w1 << (32 - shift))) & mask
            }
        }
    }
}

// ============================================================================
// Scalar Reference Block Kernels
// ============================================================================

pub fn sum_block_scalar(block: &[u8], bw: u8) -> u64 {
    if bw == 0 {
        return 0;
    }
    let mut s = 0u64;
    for i in 0..VARPFOR_BLOCK_LEN {
        s += get_packed_slot(block, bw, i) as u64;
    }
    s
}

pub fn count_ge_block_scalar(block: &[u8], bw: u8, target: u32) -> usize {
    if bw == 0 {
        return 0;
    }
    let mut c = 0usize;
    for i in 0..VARPFOR_BLOCK_LEN {
        if get_packed_slot(block, bw, i) >= target {
            c += 1;
        }
    }
    c
}

pub fn count_between_block_scalar(block: &[u8], bw: u8, d_lo: u32, d_hi: u32) -> usize {
    if bw == 0 {
        return 0;
    }
    let mut c = 0usize;
    for i in 0..VARPFOR_BLOCK_LEN {
        let v = get_packed_slot(block, bw, i);
        if v >= d_lo && v <= d_hi {
            c += 1;
        }
    }
    c
}

// ============================================================================
// Fast Hybrid AVX2 Block Kernels
// ============================================================================

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn hsum_u64_avx2(v: __m256i) -> u64 {
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi64(lo, hi);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    _mm_cvtsi128_si64(_mm_add_epi64(sum128, hi64)) as u64
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn broadcast_lut16(lut: [u8; 16]) -> __m256i {
    let lane = _mm_loadu_si128(lut.as_ptr() as *const __m128i);
    _mm256_broadcastsi128_si256(lane)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn popcnt_128b_avx2(ptr: *const u8) -> u64 {
    let zero = _mm256_setzero_si256();
    let mask_0f = _mm256_set1_epi8(0x0F);
    let lut = broadcast_lut16([0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4]);
    let mut bacc = zero;
    for w in 0..4 {
        let v = _mm256_loadu_si256(ptr.add(w * 32) as *const __m256i);
        let lo = _mm256_and_si256(v, mask_0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
        bacc = _mm256_add_epi8(
            bacc,
            _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi)),
        );
    }
    hsum_u64_avx2(_mm256_sad_epu8(bacc, zero))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn unpack_sum_8lane_const<const BW: usize, const PERIOD: usize>(ptr: *const u8) -> u64 {
    let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);
    let mask = _mm256_set1_epi32(((1u32 << BW) - 1) as i32);
    let mut acc32 = _mm256_setzero_si256();
    let groups = 128 / PERIOD;
    let words_per_group = (PERIOD * BW) / 32;

    for g in 0..groups {
        let base_ptr = ptr.add(g * words_per_group * 32);
        let mut cur_w = usize::MAX;
        let mut w0 = _mm256_setzero_si256();
        for sub in 0..PERIOD {
            let bit_pos = sub * BW;
            let w_idx = bit_pos >> 5;
            let shift = bit_pos & 31;
            if w_idx != cur_w {
                w0 = _mm256_loadu_si256(base_ptr.add(w_idx * 32) as *const __m256i);
                cur_w = w_idx;
            }
            let val = if shift + BW <= 32 {
                let s = _mm256_srl_epi32(w0, _mm_cvtsi32_si128(shift as i32));
                _mm256_and_si256(s, mask)
            } else {
                let w1 = _mm256_loadu_si256(base_ptr.add((w_idx + 1) * 32) as *const __m256i);
                let lo = _mm256_srl_epi32(w0, _mm_cvtsi32_si128(shift as i32));
                let hi = _mm256_sll_epi32(w1, _mm_cvtsi32_si128((32 - shift) as i32));
                w0 = w1;
                cur_w = w_idx + 1;
                _mm256_and_si256(_mm256_or_si256(lo, hi), mask)
            };
            acc32 = _mm256_add_epi32(acc32, val);
        }
    }

    let sum64 = _mm256_add_epi64(
        _mm256_and_si256(acc32, mask_lo32),
        _mm256_srli_epi64(acc32, 32),
    );
    hsum_u64_avx2(sum64)
}

/// Fast Hybrid AVX2 block `sum_u64` across all candidate bit-widths.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn sum_block_avx2(ptr: *const u8, bw: u8) -> u64 {
    let zero = _mm256_setzero_si256();
    let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);

    match bw {
        0 => 0,
        // 1-bit sub-byte homomorphic popcount + vpsadbw (4 YMM loads, 0 unpacking!)
        1 => popcnt_128b_avx2(ptr),
        // 2-bit sub-byte homomorphic nibble-pair sum LUT + 1 single vpsadbw (8 YMM loads!)
        2 => {
            let mask_0f = _mm256_set1_epi8(0x0F);
            let mut lut_arr = [0u8; 16];
            for n in 0..16usize {
                lut_arr[n] = ((n & 3) + (n >> 2)) as u8;
            }
            let lut = broadcast_lut16(lut_arr);
            let mut bacc = zero;
            for w in 0..8 {
                let v = _mm256_loadu_si256(ptr.add(w * 32) as *const __m256i);
                let lo = _mm256_and_si256(v, mask_0f);
                let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
                bacc = _mm256_add_epi8(
                    bacc,
                    _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi)),
                );
            }
            hsum_u64_avx2(_mm256_sad_epu8(bacc, zero))
        }
        // 4-bit sub-byte homomorphic nibble sum: 8 vectors batched per vpsadbw (max 8*30 = 240 <= 255!)
        4 => {
            let mask_0f = _mm256_set1_epi8(0x0F);
            let mut acc64 = zero;
            for batch in 0..2 {
                let mut bacc = zero;
                for step in 0..8 {
                    let v = _mm256_loadu_si256(ptr.add((batch * 8 + step) * 32) as *const __m256i);
                    let pair = _mm256_add_epi8(
                        _mm256_and_si256(v, mask_0f),
                        _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f),
                    );
                    bacc = _mm256_add_epi8(bacc, pair);
                }
                acc64 = _mm256_add_epi64(acc64, _mm256_sad_epu8(bacc, zero));
            }
            hsum_u64_avx2(acc64)
        }
        // 8-bit byte homomorphic 4x-unrolled vpsadbw
        8 => {
            let mut acc0 = zero;
            let mut acc1 = zero;
            let mut acc2 = zero;
            let mut acc3 = zero;
            for w in (0..32).step_by(4) {
                let v0 = _mm256_loadu_si256(ptr.add(w * 32) as *const __m256i);
                let v1 = _mm256_loadu_si256(ptr.add((w + 1) * 32) as *const __m256i);
                let v2 = _mm256_loadu_si256(ptr.add((w + 2) * 32) as *const __m256i);
                let v3 = _mm256_loadu_si256(ptr.add((w + 3) * 32) as *const __m256i);
                acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(v0, zero));
                acc1 = _mm256_add_epi64(acc1, _mm256_sad_epu8(v1, zero));
                acc2 = _mm256_add_epi64(acc2, _mm256_sad_epu8(v2, zero));
                acc3 = _mm256_add_epi64(acc3, _mm256_sad_epu8(v3, zero));
            }
            hsum_u64_avx2(_mm256_add_epi64(
                _mm256_add_epi64(acc0, acc1),
                _mm256_add_epi64(acc2, acc3),
            ))
        }
        // 6-bit dedicated immediate `_mm256_srli_epi32` kernel (16 tuples per 3 YMM words, Dist C hot path!)
        6 => {
            let mask6 = _mm256_set1_epi32(0x3F);
            let mut acc32 = zero;
            for grp in 0..8 {
                let p = ptr.add(grp * 3 * 32);
                let w0 = _mm256_loadu_si256(p as *const __m256i);
                let w1 = _mm256_loadu_si256(p.add(32) as *const __m256i);
                let w2 = _mm256_loadu_si256(p.add(64) as *const __m256i);

                let d0 = _mm256_and_si256(w0, mask6);
                let d1 = _mm256_and_si256(_mm256_srli_epi32(w0, 6), mask6);
                let d2 = _mm256_and_si256(_mm256_srli_epi32(w0, 12), mask6);
                let d3 = _mm256_and_si256(_mm256_srli_epi32(w0, 18), mask6);
                let d4 = _mm256_and_si256(_mm256_srli_epi32(w0, 24), mask6);
                let d5 = _mm256_and_si256(
                    _mm256_or_si256(_mm256_srli_epi32(w0, 30), _mm256_slli_epi32(w1, 2)),
                    mask6,
                );
                let d6 = _mm256_and_si256(_mm256_srli_epi32(w1, 4), mask6);
                let d7 = _mm256_and_si256(_mm256_srli_epi32(w1, 10), mask6);
                let d8 = _mm256_and_si256(_mm256_srli_epi32(w1, 16), mask6);
                let d9 = _mm256_and_si256(_mm256_srli_epi32(w1, 22), mask6);
                let d10 = _mm256_and_si256(
                    _mm256_or_si256(_mm256_srli_epi32(w1, 28), _mm256_slli_epi32(w2, 4)),
                    mask6,
                );
                let d11 = _mm256_and_si256(_mm256_srli_epi32(w2, 2), mask6);
                let d12 = _mm256_and_si256(_mm256_srli_epi32(w2, 8), mask6);
                let d13 = _mm256_and_si256(_mm256_srli_epi32(w2, 14), mask6);
                let d14 = _mm256_and_si256(_mm256_srli_epi32(w2, 20), mask6);
                let d15 = _mm256_srli_epi32(w2, 26);

                let s0 = _mm256_add_epi32(_mm256_add_epi32(d0, d1), _mm256_add_epi32(d2, d3));
                let s1 = _mm256_add_epi32(_mm256_add_epi32(d4, d5), _mm256_add_epi32(d6, d7));
                let s2 = _mm256_add_epi32(_mm256_add_epi32(d8, d9), _mm256_add_epi32(d10, d11));
                let s3 = _mm256_add_epi32(_mm256_add_epi32(d12, d13), _mm256_add_epi32(d14, d15));
                acc32 = _mm256_add_epi32(
                    acc32,
                    _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)),
                );
            }
            let sum64 = _mm256_add_epi64(
                _mm256_and_si256(acc32, mask_lo32),
                _mm256_srli_epi64(acc32, 32),
            );
            hsum_u64_avx2(sum64)
        }
        // 12-bit dedicated immediate `_mm256_srli_epi32` kernel (8 tuples per 3 YMM words)
        12 => {
            let mask12 = _mm256_set1_epi32(0x0FFF);
            let mut acc32 = zero;
            for grp in 0..16 {
                let p = ptr.add(grp * 3 * 32);
                let w0 = _mm256_loadu_si256(p as *const __m256i);
                let w1 = _mm256_loadu_si256(p.add(32) as *const __m256i);
                let w2 = _mm256_loadu_si256(p.add(64) as *const __m256i);

                let d0 = _mm256_and_si256(w0, mask12);
                let d1 = _mm256_and_si256(_mm256_srli_epi32(w0, 12), mask12);
                let d2 = _mm256_and_si256(
                    _mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_slli_epi32(w1, 8)),
                    mask12,
                );
                let d3 = _mm256_and_si256(_mm256_srli_epi32(w1, 4), mask12);
                let d4 = _mm256_and_si256(_mm256_srli_epi32(w1, 16), mask12);
                let d5 = _mm256_and_si256(
                    _mm256_or_si256(_mm256_srli_epi32(w1, 28), _mm256_slli_epi32(w2, 4)),
                    mask12,
                );
                let d6 = _mm256_and_si256(_mm256_srli_epi32(w2, 8), mask12);
                let d7 = _mm256_srli_epi32(w2, 20);

                let s0 = _mm256_add_epi32(_mm256_add_epi32(d0, d1), _mm256_add_epi32(d2, d3));
                let s1 = _mm256_add_epi32(_mm256_add_epi32(d4, d5), _mm256_add_epi32(d6, d7));
                acc32 = _mm256_add_epi32(acc32, _mm256_add_epi32(s0, s1));
            }
            let sum64 = _mm256_add_epi64(
                _mm256_and_si256(acc32, mask_lo32),
                _mm256_srli_epi64(acc32, 32),
            );
            hsum_u64_avx2(sum64)
        }
        16 => {
            let mask_u16 = _mm256_set1_epi32(0x0000_FFFF);
            let mut acc0 = zero;
            let mut acc1 = zero;
            for w in (0..64).step_by(2) {
                let v0 = _mm256_loadu_si256(ptr.add(w * 32) as *const __m256i);
                let v1 = _mm256_loadu_si256(ptr.add((w + 1) * 32) as *const __m256i);
                acc0 = _mm256_add_epi32(
                    acc0,
                    _mm256_add_epi32(_mm256_and_si256(v0, mask_u16), _mm256_srli_epi32(v0, 16)),
                );
                acc1 = _mm256_add_epi32(
                    acc1,
                    _mm256_add_epi32(_mm256_and_si256(v1, mask_u16), _mm256_srli_epi32(v1, 16)),
                );
            }
            let acc = _mm256_add_epi32(acc0, acc1);
            let sum64 = _mm256_add_epi64(
                _mm256_and_si256(acc, mask_lo32),
                _mm256_srli_epi64(acc, 32),
            );
            hsum_u64_avx2(sum64)
        }
        32 => {
            let mut acc64 = zero;
            for t in 0..128 {
                let v = _mm256_loadu_si256(ptr.add(t * 32) as *const __m256i);
                acc64 = _mm256_add_epi64(
                    acc64,
                    _mm256_add_epi64(_mm256_and_si256(v, mask_lo32), _mm256_srli_epi64(v, 32)),
                );
            }
            hsum_u64_avx2(acc64)
        }
        3 => unpack_sum_8lane_const::<3, 32>(ptr),
        5 => unpack_sum_8lane_const::<5, 32>(ptr),
        7 => unpack_sum_8lane_const::<7, 32>(ptr),
        10 => unpack_sum_8lane_const::<10, 16>(ptr),
        _ => unreachable!(),
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn unpack_count_range_8lane_const<const BW: usize, const PERIOD: usize>(
    ptr: *const u8,
    d_lo: u32,
    d_hi: u32,
) -> usize {
    let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);
    let mask = _mm256_set1_epi32(((1u32 << BW) - 1) as i32);
    let v_lo = _mm256_set1_epi32(d_lo as i32);
    let v_span = _mm256_set1_epi32(d_hi.wrapping_sub(d_lo) as i32);
    let mut cnt32 = _mm256_setzero_si256();
    let groups = 128 / PERIOD;
    let words_per_group = (PERIOD * BW) / 32;

    for g in 0..groups {
        let base_ptr = ptr.add(g * words_per_group * 32);
        let mut cur_w = usize::MAX;
        let mut w0 = _mm256_setzero_si256();
        for sub in 0..PERIOD {
            let bit_pos = sub * BW;
            let w_idx = bit_pos >> 5;
            let shift = bit_pos & 31;
            if w_idx != cur_w {
                w0 = _mm256_loadu_si256(base_ptr.add(w_idx * 32) as *const __m256i);
                cur_w = w_idx;
            }
            let val = if shift + BW <= 32 {
                let s = _mm256_srl_epi32(w0, _mm_cvtsi32_si128(shift as i32));
                _mm256_and_si256(s, mask)
            } else {
                let w1 = _mm256_loadu_si256(base_ptr.add((w_idx + 1) * 32) as *const __m256i);
                let lo = _mm256_srl_epi32(w0, _mm_cvtsi32_si128(shift as i32));
                let hi = _mm256_sll_epi32(w1, _mm_cvtsi32_si128((32 - shift) as i32));
                w0 = w1;
                cur_w = w_idx + 1;
                _mm256_and_si256(_mm256_or_si256(lo, hi), mask)
            };
            let shifted = _mm256_sub_epi32(val, v_lo);
            let in_rng = _mm256_cmpeq_epi32(_mm256_max_epu32(shifted, v_span), v_span);
            cnt32 = _mm256_sub_epi32(cnt32, in_rng);
        }
    }

    let sum64 = _mm256_add_epi64(
        _mm256_and_si256(cnt32, mask_lo32),
        _mm256_srli_epi64(cnt32, 32),
    );
    hsum_u64_avx2(sum64) as usize
}

/// Fast Hybrid AVX2 block `count_between` (`d_lo <= s_i <= d_hi` across all 1024 slots).
/// Also used for `count_ge(T)` by passing `d_lo = T, d_hi = max_packed_value(bw)`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn count_range_block_avx2(ptr: *const u8, bw: u8, d_lo: u32, d_hi: u32) -> usize {
    let zero = _mm256_setzero_si256();
    let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);

    match bw {
        0 => 0,
        1 => {
            let ones = popcnt_128b_avx2(ptr) as usize;
            match (d_lo, d_hi) {
                (0, 0) => VARPFOR_BLOCK_LEN - ones,
                (1, 1) => ones,
                (0, _) => VARPFOR_BLOCK_LEN,
                _ => 0,
            }
        }
        2 => {
            let mask_0f = _mm256_set1_epi8(0x0F);
            let mut lut_arr = [0u8; 16];
            for n in 0..16u32 {
                let e0 = n & 3;
                let e1 = n >> 2;
                let c0 = (e0 >= d_lo && e0 <= d_hi) as u8;
                let c1 = (e1 >= d_lo && e1 <= d_hi) as u8;
                lut_arr[n as usize] = c0 + c1;
            }
            let lut = broadcast_lut16(lut_arr);
            let mut bacc = zero;
            for w in 0..8 {
                let v = _mm256_loadu_si256(ptr.add(w * 32) as *const __m256i);
                let lo = _mm256_and_si256(v, mask_0f);
                let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
                bacc = _mm256_add_epi8(
                    bacc,
                    _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi)),
                );
            }
            hsum_u64_avx2(_mm256_sad_epu8(bacc, zero)) as usize
        }
        4 => {
            let mask_0f = _mm256_set1_epi8(0x0F);
            let mut lut_arr = [0u8; 16];
            for k in 0..16u32 {
                lut_arr[k as usize] = (k >= d_lo && k <= d_hi) as u8;
            }
            let lut = broadcast_lut16(lut_arr);
            let mut bacc = zero;
            // Max per-byte sum across 16 vectors is 16 * 2 = 32 <= 255 -> 1 single vpsadbw!
            for w in 0..16 {
                let v = _mm256_loadu_si256(ptr.add(w * 32) as *const __m256i);
                let lo = _mm256_and_si256(v, mask_0f);
                let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
                bacc = _mm256_add_epi8(
                    bacc,
                    _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi)),
                );
            }
            hsum_u64_avx2(_mm256_sad_epu8(bacc, zero)) as usize
        }
        8 => {
            let v_lo = _mm256_set1_epi8(d_lo as u8 as i8);
            let v_span = _mm256_set1_epi8((d_hi - d_lo) as u8 as i8);
            let mut total = zero;
            for batch in 0..4 {
                let mut bacc = zero;
                for step in 0..8 {
                    let v = _mm256_loadu_si256(ptr.add((batch * 8 + step) * 32) as *const __m256i);
                    let shifted = _mm256_sub_epi8(v, v_lo);
                    let in_rng = _mm256_cmpeq_epi8(_mm256_max_epu8(shifted, v_span), v_span);
                    bacc = _mm256_sub_epi8(bacc, in_rng);
                }
                total = _mm256_add_epi64(total, _mm256_sad_epu8(bacc, zero));
            }
            hsum_u64_avx2(total) as usize
        }
        6 => unpack_count_range_8lane_const::<6, 16>(ptr, d_lo, d_hi),
        12 => unpack_count_range_8lane_const::<12, 8>(ptr, d_lo, d_hi),
        16 => unpack_count_range_8lane_const::<16, 2>(ptr, d_lo, d_hi),
        32 => {
            let v_lo = _mm256_set1_epi32(d_lo as i32);
            let v_span = _mm256_set1_epi32(d_hi.wrapping_sub(d_lo) as i32);
            let mut cnt32 = zero;
            for t in 0..128 {
                let v = _mm256_loadu_si256(ptr.add(t * 32) as *const __m256i);
                let shifted = _mm256_sub_epi32(v, v_lo);
                let in_rng = _mm256_cmpeq_epi32(_mm256_max_epu32(shifted, v_span), v_span);
                cnt32 = _mm256_sub_epi32(cnt32, in_rng);
            }
            let sum64 = _mm256_add_epi64(
                _mm256_and_si256(cnt32, mask_lo32),
                _mm256_srli_epi64(cnt32, 32),
            );
            hsum_u64_avx2(sum64) as usize
        }
        3 => unpack_count_range_8lane_const::<3, 32>(ptr, d_lo, d_hi),
        5 => unpack_count_range_8lane_const::<5, 32>(ptr, d_lo, d_hi),
        7 => unpack_count_range_8lane_const::<7, 32>(ptr, d_lo, d_hi),
        10 => unpack_count_range_8lane_const::<10, 16>(ptr, d_lo, d_hi),
        _ => unreachable!(),
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn unpack_count_ge_8lane_const<const BW: usize, const PERIOD: usize>(
    ptr: *const u8,
    target: u32,
) -> usize {
    let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);
    let mask = _mm256_set1_epi32(((1u32 << BW) - 1) as i32);
    let v_tm1 = _mm256_set1_epi32((target - 1) as i32);
    let mut cnt32 = _mm256_setzero_si256();
    let groups = 128 / PERIOD;
    let words_per_group = (PERIOD * BW) / 32;

    for g in 0..groups {
        let base_ptr = ptr.add(g * words_per_group * 32);
        let mut cur_w = usize::MAX;
        let mut w0 = _mm256_setzero_si256();
        for sub in 0..PERIOD {
            let bit_pos = sub * BW;
            let w_idx = bit_pos >> 5;
            let shift = bit_pos & 31;
            if w_idx != cur_w {
                w0 = _mm256_loadu_si256(base_ptr.add(w_idx * 32) as *const __m256i);
                cur_w = w_idx;
            }
            let val = if shift + BW <= 32 {
                let s = _mm256_srl_epi32(w0, _mm_cvtsi32_si128(shift as i32));
                _mm256_and_si256(s, mask)
            } else {
                let w1 = _mm256_loadu_si256(base_ptr.add((w_idx + 1) * 32) as *const __m256i);
                let lo = _mm256_srl_epi32(w0, _mm_cvtsi32_si128(shift as i32));
                let hi = _mm256_sll_epi32(w1, _mm_cvtsi32_si128((32 - shift) as i32));
                w0 = w1;
                cur_w = w_idx + 1;
                _mm256_and_si256(_mm256_or_si256(lo, hi), mask)
            };
            // Single-instruction signed compare since `0 <= val < 2^31` and `0 <= target - 1 < 2^31`!
            cnt32 = _mm256_sub_epi32(cnt32, _mm256_cmpgt_epi32(val, v_tm1));
        }
    }

    let sum64 = _mm256_add_epi64(
        _mm256_and_si256(cnt32, mask_lo32),
        _mm256_srli_epi64(cnt32, 32),
    );
    hsum_u64_avx2(sum64) as usize
}

/// Dedicated one-sided AVX2 `count_ge` (`s_i >= target` across all 1024 slots):
/// - Eliminates per-block 16-byte LUT construction and Port-5 `vpshufb` saturation on `bw == 4`
///   via multi-port `_mm256_cmpgt_epi8(nibble, target - 1)`.
/// - Uses dedicated immediate-shift `_mm256_srli_epi32` + 1-op `_mm256_cmpgt_epi32` for `bw = 6, 12, 16`
///   (cutting predicate instruction count 3x vs two-sided `count_range_block_avx2`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn count_ge_block_avx2(ptr: *const u8, bw: u8, target: u32) -> usize {
    if target == 0 {
        return VARPFOR_BLOCK_LEN;
    }
    let max_v = max_packed_value(bw);
    if target > max_v {
        return 0;
    }
    let zero = _mm256_setzero_si256();
    let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);

    match bw {
        0 => 0,
        1 => popcnt_128b_avx2(ptr) as usize,
        2 => count_range_block_avx2(ptr, 2, target, 3),
        4 => {
            let mask_0f = _mm256_set1_epi8(0x0F);
            let v_tm1 = _mm256_set1_epi8((target - 1) as i8);
            let mut bacc0 = zero;
            let mut bacc1 = zero;
            for w in (0..16).step_by(2) {
                let v0 = _mm256_loadu_si256(ptr.add(w * 32) as *const __m256i);
                let v1 = _mm256_loadu_si256(ptr.add((w + 1) * 32) as *const __m256i);
                let lo0 = _mm256_and_si256(v0, mask_0f);
                let hi0 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask_0f);
                let lo1 = _mm256_and_si256(v1, mask_0f);
                let hi1 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask_0f);
                bacc0 = _mm256_sub_epi8(
                    _mm256_sub_epi8(bacc0, _mm256_cmpgt_epi8(lo0, v_tm1)),
                    _mm256_cmpgt_epi8(hi0, v_tm1),
                );
                bacc1 = _mm256_sub_epi8(
                    _mm256_sub_epi8(bacc1, _mm256_cmpgt_epi8(lo1, v_tm1)),
                    _mm256_cmpgt_epi8(hi1, v_tm1),
                );
            }
            hsum_u64_avx2(_mm256_sad_epu8(_mm256_add_epi8(bacc0, bacc1), zero)) as usize
        }
        8 => {
            let v_t = _mm256_set1_epi8(target as u8 as i8);
            let mut total = zero;
            for batch in 0..4 {
                let mut bacc = zero;
                for step in 0..8 {
                    let v = _mm256_loadu_si256(ptr.add((batch * 8 + step) * 32) as *const __m256i);
                    let ge = _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_t), v);
                    bacc = _mm256_sub_epi8(bacc, ge);
                }
                total = _mm256_add_epi64(total, _mm256_sad_epu8(bacc, zero));
            }
            hsum_u64_avx2(total) as usize
        }
        6 => {
            // 16 tuples x 6 bits = 96 bits = 3 YMM words (8 groups of 3 YMM words = 24 YMM words = 768 B)
            let mask6 = _mm256_set1_epi32(0x3F);
            let v_tm1 = _mm256_set1_epi32((target - 1) as i32);
            let mut cnt = zero;
            for grp in 0..8 {
                let p = ptr.add(grp * 3 * 32);
                let w0 = _mm256_loadu_si256(p as *const __m256i);
                let w1 = _mm256_loadu_si256(p.add(32) as *const __m256i);
                let w2 = _mm256_loadu_si256(p.add(64) as *const __m256i);

                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(w0, mask6), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w0, 6), mask6), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w0, 12), mask6), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w0, 18), mask6), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w0, 24), mask6), v_tm1));
                let s5 = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi32(w0, 30), _mm256_slli_epi32(w1, 2)), mask6);
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(s5, v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w1, 4), mask6), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w1, 10), mask6), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w1, 16), mask6), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w1, 22), mask6), v_tm1));
                let s10 = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi32(w1, 28), _mm256_slli_epi32(w2, 4)), mask6);
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(s10, v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w2, 2), mask6), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w2, 8), mask6), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w2, 14), mask6), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w2, 20), mask6), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_srli_epi32(w2, 26), v_tm1));
            }
            let sum64 = _mm256_add_epi64(_mm256_and_si256(cnt, mask_lo32), _mm256_srli_epi64(cnt, 32));
            hsum_u64_avx2(sum64) as usize
        }
        12 => {
            let mask12 = _mm256_set1_epi32(0x0FFF);
            let v_tm1 = _mm256_set1_epi32((target - 1) as i32);
            let mut cnt = zero;
            for grp in 0..16 {
                let p = ptr.add(grp * 3 * 32);
                let w0 = _mm256_loadu_si256(p as *const __m256i);
                let w1 = _mm256_loadu_si256(p.add(32) as *const __m256i);
                let w2 = _mm256_loadu_si256(p.add(64) as *const __m256i);

                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(w0, mask12), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w0, 12), mask12), v_tm1));
                let d2 = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_slli_epi32(w1, 8)), mask12);
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(d2, v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w1, 4), mask12), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w1, 16), mask12), v_tm1));
                let d5 = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi32(w1, 28), _mm256_slli_epi32(w2, 4)), mask12);
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(d5, v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_and_si256(_mm256_srli_epi32(w2, 8), mask12), v_tm1));
                cnt = _mm256_sub_epi32(cnt, _mm256_cmpgt_epi32(_mm256_srli_epi32(w2, 20), v_tm1));
            }
            let sum64 = _mm256_add_epi64(_mm256_and_si256(cnt, mask_lo32), _mm256_srli_epi64(cnt, 32));
            hsum_u64_avx2(sum64) as usize
        }
        16 => {
            let mask16 = _mm256_set1_epi32(0x0000_FFFF);
            let v_tm1 = _mm256_set1_epi32((target - 1) as i32);
            let mut cnt0 = zero;
            let mut cnt1 = zero;
            for w in (0..64).step_by(2) {
                let v0 = _mm256_loadu_si256(ptr.add(w * 32) as *const __m256i);
                let v1 = _mm256_loadu_si256(ptr.add((w + 1) * 32) as *const __m256i);
                cnt0 = _mm256_sub_epi32(cnt0, _mm256_cmpgt_epi32(_mm256_and_si256(v0, mask16), v_tm1));
                cnt0 = _mm256_sub_epi32(cnt0, _mm256_cmpgt_epi32(_mm256_srli_epi32(v0, 16), v_tm1));
                cnt1 = _mm256_sub_epi32(cnt1, _mm256_cmpgt_epi32(_mm256_and_si256(v1, mask16), v_tm1));
                cnt1 = _mm256_sub_epi32(cnt1, _mm256_cmpgt_epi32(_mm256_srli_epi32(v1, 16), v_tm1));
            }
            let cnt = _mm256_add_epi32(cnt0, cnt1);
            let sum64 = _mm256_add_epi64(_mm256_and_si256(cnt, mask_lo32), _mm256_srli_epi64(cnt, 32));
            hsum_u64_avx2(sum64) as usize
        }
        32 => count_range_block_avx2(ptr, 32, target, u32::MAX),
        3 => unpack_count_ge_8lane_const::<3, 32>(ptr, target),
        5 => unpack_count_ge_8lane_const::<5, 32>(ptr, target),
        7 => unpack_count_ge_8lane_const::<7, 32>(ptr, target),
        10 => unpack_count_ge_8lane_const::<10, 16>(ptr, target),
        _ => unreachable!(),
    }
}

// ============================================================================
// Fast L1d 1024-Tuple Block Unpackers (`base + s_i` across all 13 widths)
// ============================================================================

/// Unpacks all 1024 packed slots of a block, adding `base` (`out[i] = base.wrapping_add(s_i)`).
pub fn unpack_slots_1024_scalar(
    block: &[u8],
    bw: u8,
    base: u32,
    out: &mut [u32; VARPFOR_BLOCK_LEN],
) {
    if bw == 0 {
        out.fill(base);
        return;
    }
    for i in 0..VARPFOR_BLOCK_LEN {
        out[i] = base.wrapping_add(get_packed_slot(block, bw, i));
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn unpack_8lane_to_u32_const<const BW: usize, const PERIOD: usize>(
    ptr: *const u8,
    base: u32,
    dst: *mut u32,
) {
    let vbase = _mm256_set1_epi32(base as i32);
    let mask = _mm256_set1_epi32(((1u32 << BW) - 1) as i32);
    let groups = 128 / PERIOD;
    let words_per_group = (PERIOD * BW) / 32;

    for g in 0..groups {
        let base_ptr = ptr.add(g * words_per_group * 32);
        let out_grp = dst.add(g * PERIOD * 8);
        let mut cur_w = usize::MAX;
        let mut w0 = _mm256_setzero_si256();
        for sub in 0..PERIOD {
            let bit_pos = sub * BW;
            let w_idx = bit_pos >> 5;
            let shift = bit_pos & 31;
            if w_idx != cur_w {
                w0 = _mm256_loadu_si256(base_ptr.add(w_idx * 32) as *const __m256i);
                cur_w = w_idx;
            }
            let val = if shift + BW <= 32 {
                let s = _mm256_srl_epi32(w0, _mm_cvtsi32_si128(shift as i32));
                _mm256_and_si256(s, mask)
            } else {
                let w1 = _mm256_loadu_si256(base_ptr.add((w_idx + 1) * 32) as *const __m256i);
                let lo = _mm256_srl_epi32(w0, _mm_cvtsi32_si128(shift as i32));
                let hi = _mm256_sll_epi32(w1, _mm_cvtsi32_si128((32 - shift) as i32));
                w0 = w1;
                cur_w = w_idx + 1;
                _mm256_and_si256(_mm256_or_si256(lo, hi), mask)
            };
            _mm256_storeu_si256(
                out_grp.add(sub * 8) as *mut __m256i,
                _mm256_add_epi32(vbase, val),
            );
        }
    }
}

/// Fast AVX2 1024-tuple block unpacker (`out[i] = base.wrapping_add(s_i)`) across all 13 candidate widths.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn unpack_slots_1024_avx2(
    ptr: *const u8,
    bw: u8,
    base: u32,
    out: &mut [u32; VARPFOR_BLOCK_LEN],
) {
    let dst = out.as_mut_ptr();
    let vbase = _mm256_set1_epi32(base as i32);

    match bw {
        0 => {
            for t in 0..128 {
                _mm256_storeu_si256(dst.add(t * 8) as *mut __m256i, vbase);
            }
        }
        1 => {
            let bit_masks = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            for j in 0..128 {
                let b = *ptr.add(j) as i32;
                let vb = _mm256_set1_epi32(b);
                let eq = _mm256_cmpeq_epi32(_mm256_and_si256(vb, bit_masks), bit_masks);
                let bit01 = _mm256_srli_epi32(eq, 31);
                _mm256_storeu_si256(
                    dst.add(j * 8) as *mut __m256i,
                    _mm256_add_epi32(vbase, bit01),
                );
            }
        }
        2 => {
            let shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
            let m3 = _mm256_set1_epi32(3);
            for j in 0..128 {
                let pair = u16::from_le_bytes([*ptr.add(j * 2), *ptr.add(j * 2 + 1)]) as i32;
                let vp = _mm256_set1_epi32(pair);
                let s = _mm256_and_si256(_mm256_srlv_epi32(vp, shifts), m3);
                _mm256_storeu_si256(dst.add(j * 8) as *mut __m256i, _mm256_add_epi32(vbase, s));
            }
        }
        4 => {
            let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
            let m15 = _mm256_set1_epi32(0x0F);
            for j in 0..128 {
                let p = ptr.add(j * 4);
                let w = u32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)]) as i32;
                let vw = _mm256_set1_epi32(w);
                let s = _mm256_and_si256(_mm256_srlv_epi32(vw, shifts), m15);
                _mm256_storeu_si256(dst.add(j * 8) as *mut __m256i, _mm256_add_epi32(vbase, s));
            }
        }
        8 => {
            for j in 0..128 {
                let bytes8 = _mm_loadl_epi64(ptr.add(j * 8) as *const __m128i);
                let s = _mm256_cvtepu8_epi32(bytes8);
                _mm256_storeu_si256(dst.add(j * 8) as *mut __m256i, _mm256_add_epi32(vbase, s));
            }
        }
        32 => {
            for t in 0..128 {
                let v = _mm256_loadu_si256(ptr.add(t * 32) as *const __m256i);
                _mm256_storeu_si256(dst.add(t * 8) as *mut __m256i, _mm256_add_epi32(vbase, v));
            }
        }
        3 => unpack_8lane_to_u32_const::<3, 32>(ptr, base, dst),
        5 => unpack_8lane_to_u32_const::<5, 32>(ptr, base, dst),
        6 => unpack_8lane_to_u32_const::<6, 16>(ptr, base, dst),
        7 => unpack_8lane_to_u32_const::<7, 32>(ptr, base, dst),
        10 => unpack_8lane_to_u32_const::<10, 16>(ptr, base, dst),
        12 => unpack_8lane_to_u32_const::<12, 8>(ptr, base, dst),
        16 => unpack_8lane_to_u32_const::<16, 2>(ptr, base, dst),
        _ => unreachable!(),
    }
}

// =========================================================================================
// 128-Bit SSE2 Compressed-Domain Kernels for Non-AVX2 x86_64 CPUs (Baseline on all x86_64!)
// =========================================================================================

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn hsum_u64_sse2(v: __m128i) -> u64 {
    let mut lanes = [0u64; 2];
    _mm_storeu_si128(lanes.as_mut_ptr() as *mut __m128i, v);
    lanes[0].wrapping_add(lanes[1])
}

/// 128-bit SSE2 homomorphic compressed-domain block sum (`bw in {2, 4, 8, 16, 32}` in XMM registers,
/// falling back to `sum_block_scalar` for odd widths). Works on 100% of 64-bit `x86_64` CPUs without AVX2!
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
#[inline]
pub unsafe fn sum_block_sse2(slice: &[u8], bw: u8) -> u64 {
    let ptr = slice.as_ptr();
    let zero = _mm_setzero_si128();
    match bw {
        0 => 0,
        2 => {
            let m03 = _mm_set1_epi8(0x03);
            let mut acc = zero;
            // 256 bytes = 16 x 16-byte XMM vectors
            for w in 0..16 {
                let v = _mm_loadu_si128(ptr.add(w * 16) as *const __m128i);
                let c0 = _mm_and_si128(v, m03);
                let c1 = _mm_and_si128(_mm_srli_epi16(v, 2), m03);
                let c2 = _mm_and_si128(_mm_srli_epi16(v, 4), m03);
                let c3 = _mm_and_si128(_mm_srli_epi16(v, 6), m03);
                let s01 = _mm_add_epi8(c0, c1);
                let s23 = _mm_add_epi8(c2, c3);
                acc = _mm_add_epi64(acc, _mm_sad_epu8(_mm_add_epi8(s01, s23), zero));
            }
            hsum_u64_sse2(acc)
        }
        4 => {
            let m0f = _mm_set1_epi8(0x0F);
            let mut acc0 = zero;
            let mut acc1 = zero;
            // 512 bytes = 32 x 16-byte XMM vectors
            for w in (0..32).step_by(2) {
                let v0 = _mm_loadu_si128(ptr.add(w * 16) as *const __m128i);
                let v1 = _mm_loadu_si128(ptr.add((w + 1) * 16) as *const __m128i);
                let s0 = _mm_add_epi8(_mm_and_si128(v0, m0f), _mm_and_si128(_mm_srli_epi16(v0, 4), m0f));
                let s1 = _mm_add_epi8(_mm_and_si128(v1, m0f), _mm_and_si128(_mm_srli_epi16(v1, 4), m0f));
                acc0 = _mm_add_epi64(acc0, _mm_sad_epu8(s0, zero));
                acc1 = _mm_add_epi64(acc1, _mm_sad_epu8(s1, zero));
            }
            hsum_u64_sse2(_mm_add_epi64(acc0, acc1))
        }
        8 => {
            let mut acc0 = zero;
            let mut acc1 = zero;
            // 1024 bytes = 64 x 16-byte XMM vectors
            for w in (0..64).step_by(2) {
                let v0 = _mm_loadu_si128(ptr.add(w * 16) as *const __m128i);
                let v1 = _mm_loadu_si128(ptr.add((w + 1) * 16) as *const __m128i);
                acc0 = _mm_add_epi64(acc0, _mm_sad_epu8(v0, zero));
                acc1 = _mm_add_epi64(acc1, _mm_sad_epu8(v1, zero));
            }
            hsum_u64_sse2(_mm_add_epi64(acc0, acc1))
        }
        32 => {
            let mask_u32 = _mm_set_epi32(0, -1, 0, -1);
            let mut acc0 = zero;
            let mut acc1 = zero;
            for w in (0..256).step_by(2) {
                let v0 = _mm_loadu_si128(ptr.add(w * 16) as *const __m128i);
                let v1 = _mm_loadu_si128(ptr.add((w + 1) * 16) as *const __m128i);
                acc0 = _mm_add_epi64(
                    acc0,
                    _mm_add_epi64(_mm_and_si128(v0, mask_u32), _mm_srli_epi64(v0, 32)),
                );
                acc1 = _mm_add_epi64(
                    acc1,
                    _mm_add_epi64(_mm_and_si128(v1, mask_u32), _mm_srli_epi64(v1, 32)),
                );
            }
            hsum_u64_sse2(_mm_add_epi64(acc0, acc1))
        }
        3 => unpack_sum_8lane_sse2::<3, 32>(ptr),
        5 => unpack_sum_8lane_sse2::<5, 32>(ptr),
        6 => unpack_sum_8lane_sse2::<6, 16>(ptr),
        7 => unpack_sum_8lane_sse2::<7, 32>(ptr),
        10 => unpack_sum_8lane_sse2::<10, 16>(ptr),
        12 => unpack_sum_8lane_sse2::<12, 8>(ptr),
        16 => unpack_sum_8lane_sse2::<16, 2>(ptr),
        _ => sum_block_scalar(slice, bw),
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn unpack_sum_8lane_sse2<const BW: usize, const PERIOD: usize>(ptr: *const u8) -> u64 {
    let mask_u32 = _mm_set_epi32(0, -1, 0, -1);
    let mask = _mm_set1_epi32(((1u32 << BW) - 1) as i32);
    let mut sum_lo = _mm_setzero_si128();
    let mut sum_hi = _mm_setzero_si128();
    let groups = 128 / PERIOD;
    let words_per_group = (PERIOD * BW) / 32;

    for g in 0..groups {
        let base_ptr = ptr.add(g * words_per_group * 32);
        let mut cur_w = usize::MAX;
        let mut w0_a = _mm_setzero_si128();
        let mut w0_b = _mm_setzero_si128();
        let mut acc32_a = _mm_setzero_si128();
        let mut acc32_b = _mm_setzero_si128();
        for sub in 0..PERIOD {
            let bit_pos = sub * BW;
            let w_idx = bit_pos >> 5;
            let shift = bit_pos & 31;
            if w_idx != cur_w {
                w0_a = _mm_loadu_si128(base_ptr.add(w_idx * 32) as *const __m128i);
                w0_b = _mm_loadu_si128(base_ptr.add(w_idx * 32 + 16) as *const __m128i);
                cur_w = w_idx;
            }
            let sh_v = _mm_cvtsi32_si128(shift as i32);
            let (va, vb) = if shift + BW <= 32 {
                (
                    _mm_and_si128(_mm_srl_epi32(w0_a, sh_v), mask),
                    _mm_and_si128(_mm_srl_epi32(w0_b, sh_v), mask),
                )
            } else {
                let w1_a = _mm_loadu_si128(base_ptr.add((w_idx + 1) * 32) as *const __m128i);
                let w1_b = _mm_loadu_si128(base_ptr.add((w_idx + 1) * 32 + 16) as *const __m128i);
                let sh_hi = _mm_cvtsi32_si128((32 - shift) as i32);
                let a = _mm_and_si128(
                    _mm_or_si128(_mm_srl_epi32(w0_a, sh_v), _mm_sll_epi32(w1_a, sh_hi)),
                    mask,
                );
                let b = _mm_and_si128(
                    _mm_or_si128(_mm_srl_epi32(w0_b, sh_v), _mm_sll_epi32(w1_b, sh_hi)),
                    mask,
                );
                w0_a = w1_a;
                w0_b = w1_b;
                cur_w = w_idx + 1;
                (a, b)
            };
            acc32_a = _mm_add_epi32(acc32_a, va);
            acc32_b = _mm_add_epi32(acc32_b, vb);
        }
        sum_lo = _mm_add_epi64(
            sum_lo,
            _mm_add_epi64(_mm_and_si128(acc32_a, mask_u32), _mm_srli_epi64(acc32_a, 32)),
        );
        sum_hi = _mm_add_epi64(
            sum_hi,
            _mm_add_epi64(_mm_and_si128(acc32_b, mask_u32), _mm_srli_epi64(acc32_b, 32)),
        );
    }
    hsum_u64_sse2(_mm_add_epi64(sum_lo, sum_hi))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn unpack_count_ge_8lane_sse2<const BW: usize, const PERIOD: usize>(
    ptr: *const u8,
    target: u32,
) -> usize {
    let mask_u32 = _mm_set_epi32(0, -1, 0, -1);
    let mask = _mm_set1_epi32(((1u32 << BW) - 1) as i32);
    let v_tm1 = _mm_set1_epi32((target - 1) as i32);
    let mut cnt_a = _mm_setzero_si128();
    let mut cnt_b = _mm_setzero_si128();
    let groups = 128 / PERIOD;
    let words_per_group = (PERIOD * BW) / 32;

    for g in 0..groups {
        let base_ptr = ptr.add(g * words_per_group * 32);
        let mut cur_w = usize::MAX;
        let mut w0_a = _mm_setzero_si128();
        let mut w0_b = _mm_setzero_si128();
        for sub in 0..PERIOD {
            let bit_pos = sub * BW;
            let w_idx = bit_pos >> 5;
            let shift = bit_pos & 31;
            if w_idx != cur_w {
                w0_a = _mm_loadu_si128(base_ptr.add(w_idx * 32) as *const __m128i);
                w0_b = _mm_loadu_si128(base_ptr.add(w_idx * 32 + 16) as *const __m128i);
                cur_w = w_idx;
            }
            let sh_v = _mm_cvtsi32_si128(shift as i32);
            let (va, vb) = if shift + BW <= 32 {
                (
                    _mm_and_si128(_mm_srl_epi32(w0_a, sh_v), mask),
                    _mm_and_si128(_mm_srl_epi32(w0_b, sh_v), mask),
                )
            } else {
                let w1_a = _mm_loadu_si128(base_ptr.add((w_idx + 1) * 32) as *const __m128i);
                let w1_b = _mm_loadu_si128(base_ptr.add((w_idx + 1) * 32 + 16) as *const __m128i);
                let sh_hi = _mm_cvtsi32_si128((32 - shift) as i32);
                let a = _mm_and_si128(
                    _mm_or_si128(_mm_srl_epi32(w0_a, sh_v), _mm_sll_epi32(w1_a, sh_hi)),
                    mask,
                );
                let b = _mm_and_si128(
                    _mm_or_si128(_mm_srl_epi32(w0_b, sh_v), _mm_sll_epi32(w1_b, sh_hi)),
                    mask,
                );
                w0_a = w1_a;
                w0_b = w1_b;
                cur_w = w_idx + 1;
                (a, b)
            };
            cnt_a = _mm_sub_epi32(cnt_a, _mm_cmpgt_epi32(va, v_tm1));
            cnt_b = _mm_sub_epi32(cnt_b, _mm_cmpgt_epi32(vb, v_tm1));
        }
    }
    let cnt32 = _mm_add_epi32(cnt_a, cnt_b);
    let sum64 = _mm_add_epi64(_mm_and_si128(cnt32, mask_u32), _mm_srli_epi64(cnt32, 32));
    hsum_u64_sse2(sum64) as usize
}

/// 128-bit SSE2 compressed-domain `count_ge` (`s_i >= target` across all 1024 slots) for non-AVX2 CPUs.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
#[inline]
pub unsafe fn count_ge_block_sse2(slice: &[u8], bw: u8, target: u32) -> usize {
    if target == 0 {
        return VARPFOR_BLOCK_LEN;
    }
    let max_v = max_packed_value(bw);
    if target > max_v {
        return 0;
    }
    let ptr = slice.as_ptr();
    let zero = _mm_setzero_si128();
    match bw {
        0 => 0,
        1 => {
            // target == 1 (since target > 0 and target <= max_v == 1): popcount 128 bytes via 4-bit SSE2 nibble sum
            let m0f = _mm_set1_epi8(0x0F);
            let m33 = _mm_set1_epi8(0x33);
            let m55 = _mm_set1_epi8(0x55);
            let mut acc = zero;
            for w in 0..8 {
                let mut v = _mm_loadu_si128(ptr.add(w * 16) as *const __m128i);
                v = _mm_sub_epi8(v, _mm_and_si128(_mm_srli_epi16(v, 1), m55));
                v = _mm_add_epi8(_mm_and_si128(v, m33), _mm_and_si128(_mm_srli_epi16(v, 2), m33));
                v = _mm_and_si128(_mm_add_epi8(v, _mm_srli_epi16(v, 4)), m0f);
                acc = _mm_add_epi64(acc, _mm_sad_epu8(v, zero));
            }
            hsum_u64_sse2(acc) as usize
        }
        2 => {
            // 256 bytes = 16 x 16-byte XMM vectors (4 crumbs of 0..=3 per byte)
            let m03 = _mm_set1_epi8(0x03);
            let v_tm1 = _mm_set1_epi8((target - 1) as i8);
            let mut bacc = zero;
            for w in 0..16 {
                let v = _mm_loadu_si128(ptr.add(w * 16) as *const __m128i);
                let c0 = _mm_and_si128(v, m03);
                let c1 = _mm_and_si128(_mm_srli_epi16(v, 2), m03);
                let c2 = _mm_and_si128(_mm_srli_epi16(v, 4), m03);
                let c3 = _mm_and_si128(_mm_srli_epi16(v, 6), m03);
                bacc = _mm_sub_epi8(bacc, _mm_cmpgt_epi8(c0, v_tm1));
                bacc = _mm_sub_epi8(bacc, _mm_cmpgt_epi8(c1, v_tm1));
                bacc = _mm_sub_epi8(bacc, _mm_cmpgt_epi8(c2, v_tm1));
                bacc = _mm_sub_epi8(bacc, _mm_cmpgt_epi8(c3, v_tm1));
            }
            hsum_u64_sse2(_mm_sad_epu8(bacc, zero)) as usize
        }
        4 => {
            // Nibbles are 0..=15 (non-negative signed i8!), so `_mm_cmpgt_epi8(nib, target - 1)` is exact!
            let m0f = _mm_set1_epi8(0x0F);
            let v_tm1 = _mm_set1_epi8((target - 1) as i8);
            let mut bacc0 = zero;
            let mut bacc1 = zero;
            for w in (0..32).step_by(2) {
                let v0 = _mm_loadu_si128(ptr.add(w * 16) as *const __m128i);
                let v1 = _mm_loadu_si128(ptr.add((w + 1) * 16) as *const __m128i);
                let lo0 = _mm_and_si128(v0, m0f);
                let hi0 = _mm_and_si128(_mm_srli_epi16(v0, 4), m0f);
                let lo1 = _mm_and_si128(v1, m0f);
                let hi1 = _mm_and_si128(_mm_srli_epi16(v1, 4), m0f);
                bacc0 = _mm_sub_epi8(bacc0, _mm_cmpgt_epi8(lo0, v_tm1));
                bacc0 = _mm_sub_epi8(bacc0, _mm_cmpgt_epi8(hi0, v_tm1));
                bacc1 = _mm_sub_epi8(bacc1, _mm_cmpgt_epi8(lo1, v_tm1));
                bacc1 = _mm_sub_epi8(bacc1, _mm_cmpgt_epi8(hi1, v_tm1));
            }
            let sum = _mm_add_epi64(_mm_sad_epu8(bacc0, zero), _mm_sad_epu8(bacc1, zero));
            hsum_u64_sse2(sum) as usize
        }
        8 => {
            // Unsigned byte compare in pure SSE2 via `x ^ 0x80 > (target - 1) ^ 0x80`
            let sign_b = _mm_set1_epi8(-128i8);
            let v_tm1 = _mm_set1_epi8(((target - 1) as u8 ^ 0x80) as i8);
            let mut bacc0 = zero;
            let mut bacc1 = zero;
            for w in (0..64).step_by(2) {
                let v0 = _mm_xor_si128(_mm_loadu_si128(ptr.add(w * 16) as *const __m128i), sign_b);
                let v1 = _mm_xor_si128(
                    _mm_loadu_si128(ptr.add((w + 1) * 16) as *const __m128i),
                    sign_b,
                );
                bacc0 = _mm_sub_epi8(bacc0, _mm_cmpgt_epi8(v0, v_tm1));
                bacc1 = _mm_sub_epi8(bacc1, _mm_cmpgt_epi8(v1, v_tm1));
            }
            let sum = _mm_add_epi64(_mm_sad_epu8(bacc0, zero), _mm_sad_epu8(bacc1, zero));
            hsum_u64_sse2(sum) as usize
        }
        3 => unpack_count_ge_8lane_sse2::<3, 32>(ptr, target),
        5 => unpack_count_ge_8lane_sse2::<5, 32>(ptr, target),
        6 => unpack_count_ge_8lane_sse2::<6, 16>(ptr, target),
        7 => unpack_count_ge_8lane_sse2::<7, 32>(ptr, target),
        10 => unpack_count_ge_8lane_sse2::<10, 16>(ptr, target),
        12 => unpack_count_ge_8lane_sse2::<12, 8>(ptr, target),
        16 => unpack_count_ge_8lane_sse2::<16, 2>(ptr, target),
        32 => {
            let mask_u32 = _mm_set_epi32(0, -1, 0, -1);
            let sign_flip = _mm_set1_epi32(i32::MIN);
            let v_tm1 = _mm_set1_epi32(((target - 1) ^ 0x8000_0000) as i32);
            let mut cnt_a = zero;
            let mut cnt_b = zero;
            for w in (0..256).step_by(2) {
                let v0 = _mm_xor_si128(_mm_loadu_si128(ptr.add(w * 16) as *const __m128i), sign_flip);
                let v1 = _mm_xor_si128(
                    _mm_loadu_si128(ptr.add((w + 1) * 16) as *const __m128i),
                    sign_flip,
                );
                cnt_a = _mm_sub_epi32(cnt_a, _mm_cmpgt_epi32(v0, v_tm1));
                cnt_b = _mm_sub_epi32(cnt_b, _mm_cmpgt_epi32(v1, v_tm1));
            }
            let c32 = _mm_add_epi32(cnt_a, cnt_b);
            let sum64 = _mm_add_epi64(_mm_and_si128(c32, mask_u32), _mm_srli_epi64(c32, 32));
            hsum_u64_sse2(sum64) as usize
        }
        _ => count_ge_block_scalar(slice, bw, target),
    }
}

/// 128-bit SSE2 `count_ge` over an arbitrary `&[u32]` slice for non-AVX2 CPUs.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
#[inline]
pub unsafe fn count_ge_u32_slice_sse2(slice: &[u32], thr: u32) -> usize {
    if thr == 0 {
        return slice.len();
    }
    let sign_flip = _mm_set1_epi32(i32::MIN);
    let v_tm1 = _mm_set1_epi32(((thr - 1) ^ 0x8000_0000) as i32);
    let mask_u32 = _mm_set_epi32(0, -1, 0, -1);
    let mut cnt = _mm_setzero_si128();
    let chunks = slice.len() / 4;
    let ptr = slice.as_ptr();
    for c in 0..chunks {
        let v = _mm_xor_si128(_mm_loadu_si128(ptr.add(c * 4) as *const __m128i), sign_flip);
        cnt = _mm_sub_epi32(cnt, _mm_cmpgt_epi32(v, v_tm1));
    }
    let sum64 = _mm_add_epi64(_mm_and_si128(cnt, mask_u32), _mm_srli_epi64(cnt, 32));
    let mut total = hsum_u64_sse2(sum64) as usize;
    for &x in &slice[chunks * 4..] {
        if x >= thr {
            total += 1;
        }
    }
    total
}
