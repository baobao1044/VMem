// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Layer 1D: Fast AVX2 Base-Delta-Immediate (BDI) 64-Byte Cache-Line & 4 KB Page Codec Helpers
//! (with `ZeroMask8` Null-Adjacent Pointer Compression).
//!
//! Solves the classic BDI pointer+NULL fallback (`0x7FF...` adjacent to `0x0000_0000_0000_0000`)
//! using an 8-bit `nonzero_mask` in modes `ZeroMask8Delta1` (`20 B`) and `ZeroMask8Delta2` (`28 B`),
//! preserving `O(1)` branch-minimal single-word random reads without `popcnt` and 4-byte payload
//! alignment (`(word_offset << 3) | tag`).
//!
//! Every function dispatches to AVX2 at runtime via `std::is_x86_feature_detected!("avx2")` and
//! guarantees 100% bit-identical output against its scalar reference implementation.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const BDI_PAGE_BYTES: usize = 4096;
pub const BDI_LINE_BYTES: usize = 64;
pub const BDI_LINES_PER_PAGE: usize = BDI_PAGE_BYTES / BDI_LINE_BYTES;
pub const BDI_DIR_BYTES: usize = BDI_LINES_PER_PAGE * 2; // 128 bytes

/// 3-bit (`0..=7`) lossless BDI cache-line encoding tag (4-byte aligned payload sizes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BdiSimdMode {
    /// All 64 bytes are zero (`0` payload bytes).
    Zero = 0,
    /// 8 identical non-zero `u64` words (`8` payload bytes).
    RepeatU64 = 1,
    /// `u64` base + 8 signed `i8` wrapping deltas (`16` payload bytes).
    Base8Delta1 = 2,
    /// `u32` base + 16 signed `i8` wrapping deltas (`20` payload bytes).
    Base4Delta1 = 3,
    /// `u64` base + 8 signed `i16` wrapping deltas (`24` payload bytes).
    Base8Delta2 = 4,
    /// Uncompressed 64-byte cache line (`64` payload bytes).
    Raw64 = 5,
    /// `u64` base + 8 signed `i8` deltas + 1-byte `nonzero_mask` + 3B pad (`20` payload bytes).
    ZeroMask8Delta1 = 6,
    /// `u64` base + 8 signed `i16` deltas + 1-byte `nonzero_mask` + 3B pad (`28` payload bytes).
    ZeroMask8Delta2 = 7,
}

impl BdiSimdMode {
    #[inline]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Zero),
            1 => Some(Self::RepeatU64),
            2 => Some(Self::Base8Delta1),
            3 => Some(Self::Base4Delta1),
            4 => Some(Self::Base8Delta2),
            5 => Some(Self::Raw64),
            6 => Some(Self::ZeroMask8Delta1),
            7 => Some(Self::ZeroMask8Delta2),
            _ => None,
        }
    }

    #[inline]
    pub const fn payload_bytes(self) -> usize {
        match self {
            Self::Zero => 0,
            Self::RepeatU64 => 8,
            Self::Base8Delta1 => 16,
            Self::Base4Delta1 => 20,
            Self::Base8Delta2 => 24,
            Self::Raw64 => 64,
            Self::ZeroMask8Delta1 => 20,
            Self::ZeroMask8Delta2 => 28,
        }
    }
}

/// Computes the 8-bit mask where bit `k` (`0..8`) is `1` iff 64-bit word `k` in `line` is non-zero.
#[inline]
pub fn bdi_nonzero_mask8(line: &[u8; BDI_LINE_BYTES]) -> u8 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at runtime.
            return unsafe { bdi_nonzero_mask8_avx2(line) };
        }
    }
    bdi_nonzero_mask8_scalar(line)
}

#[inline]
pub(crate) fn bdi_nonzero_mask8_scalar(line: &[u8; BDI_LINE_BYTES]) -> u8 {
    let mut mask = 0u8;
    for k in 0..8 {
        let w = u64::from_le_bytes(line[k * 8..k * 8 + 8].try_into().unwrap());
        if w != 0 {
            mask |= 1u8 << k;
        }
    }
    mask
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn bdi_nonzero_mask8_avx2(line: &[u8; BDI_LINE_BYTES]) -> u8 {
    let ptr = line.as_ptr() as *const __m256i;
    let zero = _mm256_setzero_si256();
    let v0 = _mm256_loadu_si256(ptr);
    let v1 = _mm256_loadu_si256(ptr.add(1));
    let z0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v0, zero))) as u8;
    let z1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v1, zero))) as u8;
    !(z0 | (z1 << 4))
}

/// Classifies and encodes a 64-byte cache line into `out_payload[..len]`, returning `(mode, len)`.
#[inline]
pub fn bdi_encode_line(
    line: &[u8; BDI_LINE_BYTES],
    out_payload: &mut [u8; BDI_LINE_BYTES],
) -> (BdiSimdMode, usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at runtime.
            return unsafe { bdi_encode_line_avx2(line, out_payload) };
        }
    }
    bdi_encode_line_scalar(line, out_payload)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn bdi_encode_line_avx2(
    line: &[u8; BDI_LINE_BYTES],
    out_payload: &mut [u8; BDI_LINE_BYTES],
) -> (BdiSimdMode, usize) {
    let ptr = line.as_ptr() as *const __m256i;
    let v0 = _mm256_loadu_si256(ptr);
    let v1 = _mm256_loadu_si256(ptr.add(1));
    let vor = _mm256_or_si256(v0, v1);
    if _mm256_testz_si256(vor, vor) != 0 {
        return (BdiSimdMode::Zero, 0);
    }

    let w0_vec = _mm256_broadcastq_epi64(_mm256_castsi256_si128(v0));
    let eq_diff = _mm256_or_si256(_mm256_xor_si256(v0, w0_vec), _mm256_xor_si256(v1, w0_vec));
    if _mm256_testz_si256(eq_diff, eq_diff) != 0 {
        out_payload[..8].copy_from_slice(&line[..8]);
        return (BdiSimdMode::RepeatU64, 8);
    }

    let zero = _mm256_setzero_si256();
    let z0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v0, zero))) as u8;
    let z1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v1, zero))) as u8;
    let nz_mask = !(z0 | (z1 << 4));

    let mut w = [0u64; 8];
    _mm256_storeu_si256(w.as_mut_ptr() as *mut __m256i, v0);
    _mm256_storeu_si256((w.as_mut_ptr() as *mut __m256i).add(1), v1);

    encode_words_with_nz_mask(&w, nz_mask, line, out_payload)
}

pub(crate) fn bdi_encode_line_scalar(
    line: &[u8; BDI_LINE_BYTES],
    out_payload: &mut [u8; BDI_LINE_BYTES],
) -> (BdiSimdMode, usize) {
    let mut w = [0u64; 8];
    let mut nz_mask = 0u8;
    for k in 0..8 {
        let word = u64::from_le_bytes(line[k * 8..k * 8 + 8].try_into().unwrap());
        w[k] = word;
        if word != 0 {
            nz_mask |= 1u8 << k;
        }
    }
    if nz_mask == 0 {
        return (BdiSimdMode::Zero, 0);
    }
    let w0 = w[0];
    if (w[1] == w0)
        & (w[2] == w0)
        & (w[3] == w0)
        & (w[4] == w0)
        & (w[5] == w0)
        & (w[6] == w0)
        & (w[7] == w0)
    {
        out_payload[..8].copy_from_slice(&w0.to_le_bytes());
        return (BdiSimdMode::RepeatU64, 8);
    }

    encode_words_with_nz_mask(&w, nz_mask, line, out_payload)
}

#[inline]
fn encode_words_with_nz_mask(
    w: &[u64; 8],
    nz_mask: u8,
    line: &[u8; BDI_LINE_BYTES],
    out: &mut [u8; BDI_LINE_BYTES],
) -> (BdiSimdMode, usize) {
    let w0 = w[0];
    let mut rel8 = [0i64; 8];
    let mut min8 = 0i64;
    let mut max8 = 0i64;
    let mut fits_i16_all = true;
    for k in 1..8 {
        let r = w[k].wrapping_sub(w0) as i64;
        if !(-65535..=65535).contains(&r) {
            fits_i16_all = false;
            break;
        }
        rel8[k] = r;
        if r < min8 {
            min8 = r;
        }
        if r > max8 {
            max8 = r;
        }
    }

    // 1. Base8Delta1 = 16 B (strictly smallest non-repeat mode)
    if fits_i16_all && (max8 - min8) <= 255 {
        let shift = if min8 >= -128 && max8 <= 127 {
            0
        } else {
            min8 + 128
        };
        let base = w0.wrapping_add(shift as u64);
        out[..8].copy_from_slice(&base.to_le_bytes());
        for k in 0..8 {
            out[8 + k] = ((rel8[k] - shift) as i8) as u8;
        }
        return (BdiSimdMode::Base8Delta1, 16);
    }

    // 2. If mixed zero + non-zero u64 words (`0 < nz_mask < 0xFF`), test ZeroMask8Delta1 = 20 B
    //    before Base4Delta1 (captures 64-bit pointers interleaved with NULLs in 20 B!).
    let mut zm_fits_i16 = false;
    let mut zm_anchor = 0u64;
    let mut zm_rel = [0i64; 8];
    let mut zm_min = 0i64;
    let mut zm_max = 0i64;
    if nz_mask != 0xFF {
        let first_nz = nz_mask.trailing_zeros() as usize;
        zm_anchor = w[first_nz];
        zm_fits_i16 = true;
        for k in (first_nz + 1)..8 {
            if (nz_mask & (1u8 << k)) == 0 {
                continue;
            }
            let r = w[k].wrapping_sub(zm_anchor) as i64;
            if !(-65535..=65535).contains(&r) {
                zm_fits_i16 = false;
                break;
            }
            zm_rel[k] = r;
            if r < zm_min {
                zm_min = r;
            }
            if r > zm_max {
                zm_max = r;
            }
        }
        if zm_fits_i16 && (zm_max - zm_min) <= 255 {
            let shift = if zm_min >= -128 && zm_max <= 127 {
                0
            } else {
                zm_min + 128
            };
            let base = zm_anchor.wrapping_add(shift as u64);
            out[..8].copy_from_slice(&base.to_le_bytes());
            for k in 0..8 {
                out[8 + k] = if (nz_mask & (1u8 << k)) != 0 {
                    ((zm_rel[k] - shift) as i8) as u8
                } else {
                    0
                };
            }
            out[16] = nz_mask;
            out[17] = 0;
            out[18] = 0;
            out[19] = 0;
            return (BdiSimdMode::ZeroMask8Delta1, 20);
        }
    }

    // 3. Base4Delta1 = 20 B
    let u0 = w0 as u32;
    let mut rel4 = [0i64; 16];
    let mut min4 = 0i64;
    let mut max4 = 0i64;
    let mut fits_u32_d1 = true;
    for k in 0..8 {
        let lo = w[k] as u32;
        let hi = (w[k] >> 32) as u32;
        let r_lo = (lo.wrapping_sub(u0) as i32) as i64;
        let r_hi = (hi.wrapping_sub(u0) as i32) as i64;
        if !(-255..=255).contains(&r_lo) || !(-255..=255).contains(&r_hi) {
            fits_u32_d1 = false;
            break;
        }
        rel4[k * 2] = r_lo;
        rel4[k * 2 + 1] = r_hi;
        if r_lo < min4 {
            min4 = r_lo;
        }
        if r_lo > max4 {
            max4 = r_lo;
        }
        if r_hi < min4 {
            min4 = r_hi;
        }
        if r_hi > max4 {
            max4 = r_hi;
        }
    }
    if fits_u32_d1 && (max4 - min4) <= 255 {
        let shift = if min4 >= -128 && max4 <= 127 {
            0
        } else {
            min4 + 128
        };
        let base = u0.wrapping_add(shift as i32 as u32);
        out[..4].copy_from_slice(&base.to_le_bytes());
        for j in 0..16 {
            out[4 + j] = ((rel4[j] - shift) as i8) as u8;
        }
        return (BdiSimdMode::Base4Delta1, 20);
    }

    // 4. Base8Delta2 = 24 B
    if fits_i16_all && (max8 - min8) <= 65535 {
        let shift = if min8 >= -32768 && max8 <= 32767 {
            0
        } else {
            min8 + 32768
        };
        let base = w0.wrapping_add(shift as u64);
        out[..8].copy_from_slice(&base.to_le_bytes());
        for k in 0..8 {
            let db = ((rel8[k] - shift) as i16).to_le_bytes();
            out[8 + k * 2] = db[0];
            out[8 + k * 2 + 1] = db[1];
        }
        return (BdiSimdMode::Base8Delta2, 24);
    }

    // 5. ZeroMask8Delta2 = 28 B (64-bit pointers interleaved with NULLs across +-32 KiB heap!)
    if zm_fits_i16 && (zm_max - zm_min) <= 65535 {
        let shift = if zm_min >= -32768 && zm_max <= 32767 {
            0
        } else {
            zm_min + 32768
        };
        let base = zm_anchor.wrapping_add(shift as u64);
        out[..8].copy_from_slice(&base.to_le_bytes());
        for k in 0..8 {
            let d = if (nz_mask & (1u8 << k)) != 0 {
                (zm_rel[k] - shift) as i16
            } else {
                0i16
            };
            let db = d.to_le_bytes();
            out[8 + k * 2] = db[0];
            out[8 + k * 2 + 1] = db[1];
        }
        out[24] = nz_mask;
        out[25] = 0;
        out[26] = 0;
        out[27] = 0;
        return (BdiSimdMode::ZeroMask8Delta2, 28);
    }

    // 6. Raw64 = 64 B
    out.copy_from_slice(line);
    (BdiSimdMode::Raw64, BDI_LINE_BYTES)
}

/// Decodes a single BDI cache line into `out_line` via AVX2 (with bit-identical scalar fallback).
#[inline]
pub fn bdi_decode_line(
    mode: BdiSimdMode,
    payload: &[u8],
    out_line: &mut [u8; BDI_LINE_BYTES],
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at runtime.
            unsafe {
                bdi_decode_line_avx2(mode, payload, out_line);
            }
            return;
        }
    }
    bdi_decode_line_scalar(mode, payload, out_line);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn bdi_decode_line_avx2(
    mode: BdiSimdMode,
    payload: &[u8],
    out_line: &mut [u8; BDI_LINE_BYTES],
) {
    assert!(payload.len() >= mode.payload_bytes());
    let dst = out_line.as_mut_ptr() as *mut __m256i;
    match mode {
        BdiSimdMode::Zero => {
            let z = _mm256_setzero_si256();
            _mm256_storeu_si256(dst, z);
            _mm256_storeu_si256(dst.add(1), z);
        }
        BdiSimdMode::RepeatU64 => {
            let base = u64::from_le_bytes(payload[..8].try_into().unwrap()) as i64;
            let v = _mm256_set1_epi64x(base);
            _mm256_storeu_si256(dst, v);
            _mm256_storeu_si256(dst.add(1), v);
        }
        BdiSimdMode::Base8Delta1 => {
            let base = u64::from_le_bytes(payload[..8].try_into().unwrap()) as i64;
            let vbase = _mm256_set1_epi64x(base);
            let d64 = u64::from_le_bytes(payload[8..16].try_into().unwrap()) as i64;
            let x = _mm_cvtsi64_si128(d64);
            let d0 = _mm256_cvtepi8_epi64(x);
            let d1 = _mm256_cvtepi8_epi64(_mm_srli_si128(x, 4));
            _mm256_storeu_si256(dst, _mm256_add_epi64(vbase, d0));
            _mm256_storeu_si256(dst.add(1), _mm256_add_epi64(vbase, d1));
        }
        BdiSimdMode::Base4Delta1 => {
            let base = u32::from_le_bytes(payload[..4].try_into().unwrap()) as i32;
            let vbase = _mm256_set1_epi32(base);
            let x = _mm_loadu_si128(payload[4..20].as_ptr() as *const __m128i);
            let d0 = _mm256_cvtepi8_epi32(x);
            let d1 = _mm256_cvtepi8_epi32(_mm_srli_si128(x, 8));
            _mm256_storeu_si256(dst, _mm256_add_epi32(vbase, d0));
            _mm256_storeu_si256(dst.add(1), _mm256_add_epi32(vbase, d1));
        }
        BdiSimdMode::Base8Delta2 => {
            let base = u64::from_le_bytes(payload[..8].try_into().unwrap()) as i64;
            let vbase = _mm256_set1_epi64x(base);
            let x = _mm_loadu_si128(payload[8..24].as_ptr() as *const __m128i);
            let d0 = _mm256_cvtepi16_epi64(x);
            let d1 = _mm256_cvtepi16_epi64(_mm_srli_si128(x, 8));
            _mm256_storeu_si256(dst, _mm256_add_epi64(vbase, d0));
            _mm256_storeu_si256(dst.add(1), _mm256_add_epi64(vbase, d1));
        }
        BdiSimdMode::ZeroMask8Delta1 => {
            let base = u64::from_le_bytes(payload[..8].try_into().unwrap()) as i64;
            let vbase = _mm256_set1_epi64x(base);
            let d64 = u64::from_le_bytes(payload[8..16].try_into().unwrap()) as i64;
            let x = _mm_cvtsi64_si128(d64);
            let w0 = _mm256_add_epi64(vbase, _mm256_cvtepi8_epi64(x));
            let w1 = _mm256_add_epi64(vbase, _mm256_cvtepi8_epi64(_mm_srli_si128(x, 4)));
            let nz = payload[16];
            let m0 = expand_nibble_mask_epi64(nz & 0x0F);
            let m1 = expand_nibble_mask_epi64(nz >> 4);
            _mm256_storeu_si256(dst, _mm256_and_si256(w0, m0));
            _mm256_storeu_si256(dst.add(1), _mm256_and_si256(w1, m1));
        }
        BdiSimdMode::ZeroMask8Delta2 => {
            let base = u64::from_le_bytes(payload[..8].try_into().unwrap()) as i64;
            let vbase = _mm256_set1_epi64x(base);
            let x = _mm_loadu_si128(payload[8..24].as_ptr() as *const __m128i);
            let w0 = _mm256_add_epi64(vbase, _mm256_cvtepi16_epi64(x));
            let w1 = _mm256_add_epi64(vbase, _mm256_cvtepi16_epi64(_mm_srli_si128(x, 8)));
            let nz = payload[24];
            let m0 = expand_nibble_mask_epi64(nz & 0x0F);
            let m1 = expand_nibble_mask_epi64(nz >> 4);
            _mm256_storeu_si256(dst, _mm256_and_si256(w0, m0));
            _mm256_storeu_si256(dst.add(1), _mm256_and_si256(w1, m1));
        }
        BdiSimdMode::Raw64 => {
            let src = payload.as_ptr() as *const __m256i;
            _mm256_storeu_si256(dst, _mm256_loadu_si256(src));
            _mm256_storeu_si256(dst.add(1), _mm256_loadu_si256(src.add(1)));
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn expand_nibble_mask_epi64(nib: u8) -> __m256i {
    let v = _mm256_set1_epi64x(nib as i64);
    let bits = _mm256_set_epi64x(8, 4, 2, 1);
    _mm256_cmpeq_epi64(_mm256_and_si256(v, bits), bits)
}

pub(crate) fn bdi_decode_line_scalar(
    mode: BdiSimdMode,
    payload: &[u8],
    out_line: &mut [u8; BDI_LINE_BYTES],
) {
    assert!(payload.len() >= mode.payload_bytes());
    for k in 0..8 {
        let w = bdi_read_u64_line(mode, payload, k);
        out_line[k * 8..k * 8 + 8].copy_from_slice(&w.to_le_bytes());
    }
}

/// O(1) random extraction of a single `u64` word (`lane in 0..8`) without `popcnt` or full-line decode.
#[inline]
pub fn bdi_read_u64_line(mode: BdiSimdMode, payload: &[u8], lane: usize) -> u64 {
    assert!(lane < 8, "BDI cache-line u64 lane must be in 0..8");
    match mode {
        BdiSimdMode::Zero => 0,
        BdiSimdMode::RepeatU64 => u64::from_le_bytes(payload[..8].try_into().unwrap()),
        BdiSimdMode::Base8Delta1 => {
            let base = u64::from_le_bytes(payload[..8].try_into().unwrap());
            let d = (payload[8 + lane] as i8) as i64;
            base.wrapping_add(d as u64)
        }
        BdiSimdMode::Base4Delta1 => {
            let base = u32::from_le_bytes(payload[..4].try_into().unwrap());
            let d_lo = (payload[4 + lane * 2] as i8) as i32;
            let d_hi = (payload[4 + lane * 2 + 1] as i8) as i32;
            let lo = base.wrapping_add(d_lo as u32) as u64;
            let hi = base.wrapping_add(d_hi as u32) as u64;
            lo | (hi << 32)
        }
        BdiSimdMode::Base8Delta2 => {
            let base = u64::from_le_bytes(payload[..8].try_into().unwrap());
            let d = i16::from_le_bytes([payload[8 + lane * 2], payload[8 + lane * 2 + 1]]) as i64;
            base.wrapping_add(d as u64)
        }
        BdiSimdMode::ZeroMask8Delta1 => {
            let nz = payload[16];
            if (nz & (1u8 << lane)) == 0 {
                0
            } else {
                let base = u64::from_le_bytes(payload[..8].try_into().unwrap());
                let d = (payload[8 + lane] as i8) as i64;
                base.wrapping_add(d as u64)
            }
        }
        BdiSimdMode::ZeroMask8Delta2 => {
            let nz = payload[24];
            if (nz & (1u8 << lane)) == 0 {
                0
            } else {
                let base = u64::from_le_bytes(payload[..8].try_into().unwrap());
                let d =
                    i16::from_le_bytes([payload[8 + lane * 2], payload[8 + lane * 2 + 1]]) as i64;
                base.wrapping_add(d as u64)
            }
        }
        BdiSimdMode::Raw64 => {
            let s = lane * 8;
            u64::from_le_bytes(payload[s..s + 8].try_into().unwrap())
        }
    }
}

/// Zero-allocation AVX2 4096-byte page BDI encoder into caller-provided `out_buf` (`128 + 4096 = 4224` B).
/// Returns `Some(compressed_len)` iff `compressed_len < 4096`, or `None` if incompressible.
pub fn bdi_encode_page_fast(
    page: &[u8; BDI_PAGE_BYTES],
    out_buf: &mut [u8; BDI_DIR_BYTES + BDI_PAGE_BYTES],
) -> Option<usize> {
    let mut write_pos = BDI_DIR_BYTES;
    let mut scratch = [0u8; BDI_LINE_BYTES];

    for line_idx in 0..BDI_LINES_PER_PAGE {
        let line: &[u8; BDI_LINE_BYTES] = page
            [line_idx * BDI_LINE_BYTES..(line_idx + 1) * BDI_LINE_BYTES]
            .try_into()
            .unwrap();
        let (mode, plen) = bdi_encode_line(line, &mut scratch);
        if write_pos + plen >= BDI_PAGE_BYTES {
            return None;
        }
        let payload_offset = write_pos - BDI_DIR_BYTES;
        debug_assert_eq!(payload_offset & 3, 0);
        let entry = (((payload_offset >> 2) as u16) << 3) | (mode as u16);
        let eb = entry.to_le_bytes();
        out_buf[line_idx * 2] = eb[0];
        out_buf[line_idx * 2 + 1] = eb[1];
        if plen > 0 {
            out_buf[write_pos..write_pos + plen].copy_from_slice(&scratch[..plen]);
            write_pos += plen;
        }
    }
    Some(write_pos)
}

/// Decodes a `bdi_encode_page_fast` buffer directly into `out_page` via AVX2.
pub fn bdi_decode_page_fast(encoded: &[u8], out_page: &mut [u8; BDI_PAGE_BYTES]) {
    assert!(encoded.len() >= BDI_DIR_BYTES);
    for line_idx in 0..BDI_LINES_PER_PAGE {
        let entry = u16::from_le_bytes([encoded[line_idx * 2], encoded[line_idx * 2 + 1]]);
        let mode = BdiSimdMode::from_tag((entry & 0x07) as u8).expect("invalid BdiSimdMode tag");
        let off = BDI_DIR_BYTES + (((entry >> 3) as usize) << 2);
        let plen = mode.payload_bytes();
        let out_line: &mut [u8; BDI_LINE_BYTES] = (&mut out_page
            [line_idx * BDI_LINE_BYTES..(line_idx + 1) * BDI_LINE_BYTES])
            .try_into()
            .unwrap();
        bdi_decode_line(mode, &encoded[off..off + plen], out_line);
    }
}
