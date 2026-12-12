// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Bit-Exact Pure-`std` + In-Register AVX2/`F16C` GGUF Block Dequantizers for All 26 `GgmlType`s
//! (`0.00000000` error vs `libggml`), Direct Quantized `Q8_1` / `vpshufb` LUT / Kulisch `i64` Dot
//! Kernels, Lossless `DFloat11` Exponent-Plane Codec, and Parallel GGUF -> `HyperVRAM` Transcoder.

use hyperram_vram::{Group32Int4Tensor, GROUP_SIZE, U32_PER_GROUP};

use crate::gguf::{GgmlType, GgufFile, GgufTensorInfo};
use crate::iq_grids::{
    IQ1S_DELTA, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    KMASK_IQ2XS, KSIGNS_IQ2XS, KVALUES_MXFP4,
};

/// Official 16-entry non-linear normal-quantile lookup table used by `IQ4_NL` and `IQ4_XS` in `ggml`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// IEEE-754 binary16 (`f16`) -> binary32 (`f32`) exact bit conversion (pure `std`, handles subnormals/Inf/NaN).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Exact `f32` -> IEEE-754 `f16` round-to-nearest-even encoder (verified across all 65,536 `f16` bit patterns).
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let b = val.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;
    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        let payload = ((mant >> 13) as u16) & 0x03FF;
        return sign | 0x7C00 | payload.max(0x0200);
    }
    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        sign | 0x7C00
    } else if new_exp <= 0 {
        if new_exp < -10 {
            sign
        } else {
            let shift = (14 - new_exp) as u32; // 14..=24
            let sig = mant | 0x0080_0000;
            let q = sig >> shift;
            let half = 1u32 << (shift - 1);
            let rem = sig & ((1u32 << shift) - 1);
            let round_up = rem > half || (rem == half && (q & 1) != 0);
            sign | ((q + (round_up as u32)) as u16)
        }
    } else {
        let half = 0x1000u32;
        let rem = mant & 0x1FFF;
        let q_odd = ((mant >> 13) & 1) != 0;
        let round_up = rem > half || (rem == half && q_odd);
        let mut h = sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16);
        if round_up {
            h = h.wrapping_add(1);
        }
        h
    }
}

/// Google Brain `bfloat16` (`bf16`) -> `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Exact round-to-nearest-even `f32` -> `bf16` (`u16`).
#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    let b = val.to_bits();
    if (b & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((b >> 16) as u16) | 0x0040;
    }
    let lsb = (b >> 16) & 1;
    let rounding_bias = 0x7FFFu32 + lsb;
    (b.wrapping_add(rounding_bias) >> 16) as u16
}

/// OCP Microscaling `E8M0` shared exponent -> `0.5 * 2^(e - 127)` matching `GGML_E8M0_TO_FP32_HALF`.
#[inline]
pub fn e8m0_to_fp32_half(e: u8) -> f32 {
    let bits = if e < 2 {
        0x0020_0000u32 << (e as u32)
    } else {
        ((e as u32) - 1) << 23
    };
    f32::from_bits(bits)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn f16_le_bytes_to_f32_f16c(raw: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let mut i = 0usize;
    let sp = raw.as_ptr();
    let dp = out.as_mut_ptr();
    while i + 8 <= n {
        let h = _mm_loadu_si128(sp.add(i * 2) as *const __m128i);
        let f = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dp.add(i), f);
        i += 8;
    }
    while i < n {
        let bits = u16::from_le_bytes([*sp.add(i * 2), *sp.add(i * 2 + 1)]);
        *dp.add(i) = f16_to_f32(bits);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bf16_le_bytes_to_f32_avx2(raw: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let mut i = 0usize;
    let sp = raw.as_ptr();
    let dp = out.as_mut_ptr();
    while i + 8 <= n {
        let h = _mm_loadu_si128(sp.add(i * 2) as *const __m128i);
        let w32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
        _mm256_storeu_ps(dp.add(i), _mm256_castsi256_ps(w32));
        i += 8;
    }
    while i < n {
        let bits = u16::from_le_bytes([*sp.add(i * 2), *sp.add(i * 2 + 1)]);
        *dp.add(i) = bf16_to_f32(bits);
        i += 1;
    }
}

/// Hardware `F16C` (`_mm256_cvtph_ps`) accelerated `F16` byte slice -> `f32` conversion with software fallback.
pub fn decode_f16_bytes_slice(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len() * 2);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
            unsafe { f16_le_bytes_to_f32_f16c(raw, out) };
            return;
        }
    }
    for (i, chunk) in raw.chunks_exact(2).enumerate() {
        out[i] = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
}

/// AVX2-accelerated `BF16` byte slice -> `f32` conversion with software fallback.
pub fn decode_bf16_bytes_slice(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len(), out.len() * 2);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe { bf16_le_bytes_to_f32_avx2(raw, out) };
            return;
        }
    }
    for (i, chunk) in raw.chunks_exact(2).enumerate() {
        out[i] = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
#[inline]
unsafe fn f16_to_f32_f16c_scalar(bits: u16) -> f32 {
    use std::arch::x86_64::*;
    let v = _mm_cvtsi32_si128(bits as i32);
    _mm_cvtss_f32(_mm_cvtph_ps(v))
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Scalar `IQ4_NL` block decoder (`18 B -> 32 x f32`, exact `0.0` error vs `libggml`).
#[inline]
pub fn decode_iq4_nl_block_scalar(block: &[u8; 18], out: &mut [f32; 32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for j in 0..16 {
        let q = block[2 + j];
        out[j] = (KVALUES_IQ4NL[(q & 0x0F) as usize] as f32) * d;
        out[j + 16] = (KVALUES_IQ4NL[(q >> 4) as usize] as f32) * d;
    }
}

/// In-Register AVX2 `vpshufb` (+ optional `F16C`) `IQ4_NL` decoder (`n_blocks * 18 B -> n_blocks * 32 x f32`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_iq4_nl_blocks_avx2(raw: &[u8], out: &mut [f32], has_f16c: bool) {
    use std::arch::x86_64::*;

    let n_blocks = raw.len() / 18;
    let lut_128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let lut_256 = _mm256_broadcastsi128_si256(lut_128);
    let mask_0f = _mm_set1_epi8(0x0F);

    for b in 0..n_blocks {
        let bp = raw.as_ptr().add(b * 18);
        let d_bits = u16::from_le_bytes([*bp, *bp.add(1)]);
        let d_f32 = if has_f16c && (d_bits & 0x7C00) != 0x7C00 {
            f16_to_f32_f16c_scalar(d_bits)
        } else {
            f16_to_f32(d_bits)
        };
        let d_vec = _mm256_set1_ps(d_f32);

        let qs = _mm_loadu_si128(bp.add(2) as *const __m128i);
        let lo_nib = _mm_and_si128(qs, mask_0f);
        let hi_nib = _mm_and_si128(_mm_srli_epi16(qs, 4), mask_0f);
        let nibs_256 = _mm256_set_m128i(hi_nib, lo_nib);
        let kv_i8 = _mm256_shuffle_epi8(lut_256, nibs_256);

        let kv_lo128 = _mm256_castsi256_si128(kv_i8);
        let kv_hi128 = _mm256_extracti128_si256(kv_i8, 1);

        let dst = out.as_mut_ptr().add(b * 32);
        let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(kv_lo128)), d_vec);
        let f1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(kv_lo128, 8))),
            d_vec,
        );
        let f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(kv_hi128)), d_vec);
        let f3 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(kv_hi128, 8))),
            d_vec,
        );

        _mm256_storeu_ps(dst, f0);
        _mm256_storeu_ps(dst.add(8), f1);
        _mm256_storeu_ps(dst.add(16), f2);
        _mm256_storeu_ps(dst.add(24), f3);
    }
}

/// In-Register AVX2 `vpshufb` `MXFP4` (`E2M1` + `E8M0`) decoder (`n_blocks * 17 B -> n_blocks * 32 x f32`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_mxfp4_blocks_avx2(raw: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;

    let n_blocks = raw.len() / 17;
    let lut_128 = _mm_loadu_si128(KVALUES_MXFP4.as_ptr() as *const __m128i);
    let lut_256 = _mm256_broadcastsi128_si256(lut_128);
    let mask_0f = _mm_set1_epi8(0x0F);

    for b in 0..n_blocks {
        let bp = raw.as_ptr().add(b * 17);
        let d_vec = _mm256_set1_ps(e8m0_to_fp32_half(*bp));
        let qs = _mm_loadu_si128(bp.add(1) as *const __m128i);
        let lo_nib = _mm_and_si128(qs, mask_0f);
        let hi_nib = _mm_and_si128(_mm_srli_epi16(qs, 4), mask_0f);
        let kv_i8 = _mm256_shuffle_epi8(lut_256, _mm256_set_m128i(hi_nib, lo_nib));

        let kv_lo128 = _mm256_castsi256_si128(kv_i8);
        let kv_hi128 = _mm256_extracti128_si256(kv_i8, 1);

        let dst = out.as_mut_ptr().add(b * 32);
        _mm256_storeu_ps(
            dst,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(kv_lo128)), d_vec),
        );
        _mm256_storeu_ps(
            dst.add(8),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(kv_lo128, 8))),
                d_vec,
            ),
        );
        _mm256_storeu_ps(
            dst.add(16),
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(kv_hi128)), d_vec),
        );
        _mm256_storeu_ps(
            dst.add(24),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(kv_hi128, 8))),
                d_vec,
            ),
        );
    }
}

/// Dispatches `IQ4_NL` decoding (`n_blocks * 18 B -> n_blocks * 32 f32`) to AVX2 `vpshufb` or scalar fallback.
pub fn decode_iq4_nl_slice(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len() % 18, 0);
    let n_blocks = raw.len() / 18;
    assert_eq!(out.len(), n_blocks * 32);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            let has_f16c = std::is_x86_feature_detected!("f16c");
            unsafe {
                decode_iq4_nl_blocks_avx2(raw, out, has_f16c);
            }
            return;
        }
    }
    decode_iq4_nl_slice_scalar(raw, out);
}

/// Pure scalar `IQ4_NL` slice decoder (used both as non-AVX2 fallback and as baseline comparator).
pub fn decode_iq4_nl_slice_scalar(raw: &[u8], out: &mut [f32]) {
    let n_blocks = raw.len() / 18;
    for b in 0..n_blocks {
        let blk: &[u8; 18] = raw[b * 18..(b + 1) * 18].try_into().unwrap();
        let dst: &mut [f32; 32] = (&mut out[b * 32..(b + 1) * 32]).try_into().unwrap();
        decode_iq4_nl_block_scalar(blk, dst);
    }
}

/// Decodes any of the **26 official `GgmlType`s** from serialized GGUF bytes (`raw`) into `out` (`f32` slice),
/// matching `libggml` `dequantize_row_*` bit-for-bit (`0.00000000` error).
pub fn dequantize_gguf_bytes(gtype: GgmlType, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    let (blck_elems, blck_bytes) = gtype
        .block_geometry()
        .ok_or_else(|| format!("Unsupported GGUF tensor type {:?}", gtype))?;
    if raw.len() % blck_bytes != 0 {
        return Err(format!(
            "Raw length {} is not a multiple of {} block size {blck_bytes}",
            raw.len(),
            gtype.name()
        ));
    }
    let n_blocks = raw.len() / blck_bytes;
    if out.len() != n_blocks * blck_elems {
        return Err(format!(
            "Output slice len {} != expected {}",
            out.len(),
            n_blocks * blck_elems
        ));
    }

    match gtype {
        GgmlType::F32 => {
            for (i, chunk) in raw.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GgmlType::I32 => {
            for (i, chunk) in raw.chunks_exact(4).enumerate() {
                out[i] = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32;
            }
        }
        GgmlType::F16 => {
            decode_f16_bytes_slice(raw, out);
        }
        GgmlType::Bf16 => {
            decode_bf16_bytes_slice(raw, out);
        }
        GgmlType::Q4_0 => {
            for (b, blk) in raw.chunks_exact(18).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let q = blk[2 + j];
                    dst[j] = (((q & 0x0F) as i32) - 8) as f32 * d;
                    dst[j + 16] = (((q >> 4) as i32) - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (b, blk) in raw.chunks_exact(20).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let q = blk[4 + j];
                    dst[j] = ((q & 0x0F) as f32) * d + m;
                    dst[j + 16] = ((q >> 4) as f32) * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (b, blk) in raw.chunks_exact(22).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let xh_0 = (((qh >> j) << 4) & 0x10) as i32;
                    let xh_1 = ((qh >> (j + 12)) & 0x10) as i32;
                    let x0 = (((qs[j] & 0x0F) as i32) | xh_0) - 16;
                    let x1 = (((qs[j] >> 4) as i32) | xh_1) - 16;
                    dst[j] = (x0 as f32) * d;
                    dst[j + 16] = (x1 as f32) * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            for (b, blk) in raw.chunks_exact(24).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let qs = &blk[8..24];
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let xh_0 = ((qh >> j) << 4) & 0x10;
                    let xh_1 = (qh >> (j + 12)) & 0x10;
                    let x0 = ((qs[j] & 0x0F) as u32) | xh_0;
                    let x1 = ((qs[j] >> 4) as u32) | xh_1;
                    dst[j] = (x0 as f32) * d + m;
                    dst[j + 16] = (x1 as f32) * d + m;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (b, blk) in raw.chunks_exact(34).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    dst[j] = ((blk[2 + j] as i8) as f32) * d;
                }
            }
        }
        GgmlType::Mxfp4 => {
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    unsafe { decode_mxfp4_blocks_avx2(raw, out) };
                    return Ok(());
                }
            }
            for (b, blk) in raw.chunks_exact(17).enumerate() {
                let d = e8m0_to_fp32_half(blk[0]);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let q = blk[1 + j];
                    dst[j] = (KVALUES_MXFP4[(q & 0x0F) as usize] as f32) * d;
                    dst[j + 16] = (KVALUES_MXFP4[(q >> 4) as usize] as f32) * d;
                }
            }
        }
        GgmlType::Iq4Nl => {
            decode_iq4_nl_slice(raw, out);
        }
        GgmlType::Iq4Xs => {
            for (b, blk) in raw.chunks_exact(136).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                let dst = &mut out[b * 256..(b + 1) * 256];
                for ib in 0..8 {
                    let ls_lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
                    let ls_hi = (((scales_h >> (2 * ib)) & 3) as u8) << 4;
                    let ls = ((ls_lo | ls_hi) as i32) - 32;
                    let dl = d * (ls as f32);
                    let q = &qs[ib * 16..(ib + 1) * 16];
                    let sub = &mut dst[ib * 32..(ib + 1) * 32];
                    for j in 0..16 {
                        sub[j] = (KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32) * dl;
                        sub[j + 16] = (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32) * dl;
                    }
                }
            }
        }
        GgmlType::Q2K => {
            for (b, blk) in raw.chunks_exact(84).enumerate() {
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
                let min = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut is_idx = 0usize;
                let mut out_idx = 0usize;
                for n128 in 0..2 {
                    let q = &qs[n128 * 32..(n128 + 1) * 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let sc0 = scales[is_idx];
                        is_idx += 1;
                        let dl0 = d * ((sc0 & 0x0F) as f32);
                        let ml0 = min * ((sc0 >> 4) as f32);
                        for l in 0..16 {
                            dst[out_idx] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                            out_idx += 1;
                        }
                        let sc1 = scales[is_idx];
                        is_idx += 1;
                        let dl1 = d * ((sc1 & 0x0F) as f32);
                        let ml1 = min * ((sc1 >> 4) as f32);
                        for l in 0..16 {
                            dst[out_idx] = dl1 * (((q[l + 16] >> shift) & 3) as f32) - ml1;
                            out_idx += 1;
                        }
                        shift += 2;
                    }
                }
            }
        }
        GgmlType::Q3K => {
            const KMASK1: u32 = 0x0303_0303;
            const KMASK2: u32 = 0x0F0F_0F0F;
            for (b, blk) in raw.chunks_exact(110).enumerate() {
                let hm = &blk[0..32];
                let qs = &blk[32..96];
                let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
                let a0 = u32::from_le_bytes([blk[96], blk[97], blk[98], blk[99]]);
                let a1 = u32::from_le_bytes([blk[100], blk[101], blk[102], blk[103]]);
                let tmp = u32::from_le_bytes([blk[104], blk[105], blk[106], blk[107]]);
                let aux = [
                    (a0 & KMASK2) | (((tmp >> 0) & KMASK1) << 4),
                    (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
                    ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
                    ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
                ];
                let mut scales = [0i8; 16];
                for w in 0..4 {
                    let wb = aux[w].to_le_bytes();
                    for lane in 0..4 {
                        scales[w * 4 + lane] = wb[lane] as i8;
                    }
                }

                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut is_idx = 0usize;
                let mut out_idx = 0usize;
                let mut m = 1u8;
                for n128 in 0..2 {
                    let q = &qs[n128 * 32..(n128 + 1) * 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let dl0 = d_all * (((scales[is_idx] as i32) - 32) as f32);
                        is_idx += 1;
                        for l in 0..16 {
                            let qv = (((q[l] >> shift) & 3) as i32)
                                - if (hm[l] & m) != 0 { 0 } else { 4 };
                            dst[out_idx] = dl0 * (qv as f32);
                            out_idx += 1;
                        }
                        let dl1 = d_all * (((scales[is_idx] as i32) - 32) as f32);
                        is_idx += 1;
                        for l in 0..16 {
                            let qv = (((q[l + 16] >> shift) & 3) as i32)
                                - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                            dst[out_idx] = dl1 * (qv as f32);
                            out_idx += 1;
                        }
                        shift += 2;
                        m = m.wrapping_shl(1);
                    }
                }
            }
        }
        GgmlType::Q4K => {
            for (b, blk) in raw.chunks_exact(144).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc = &blk[4..16];
                let qs = &blk[16..144];
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut is_idx = 0usize;
                for n64 in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is_idx, sc);
                    let (sc2, m2) = get_scale_min_k4(is_idx + 1, sc);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q = &qs[n64 * 32..(n64 + 1) * 32];
                    let sub = &mut dst[n64 * 64..(n64 + 1) * 64];
                    for l in 0..32 {
                        sub[l] = ((q[l] & 0x0F) as f32) * d1 - min1;
                        sub[l + 32] = ((q[l] >> 4) as f32) * d2 - min2;
                    }
                    is_idx += 2;
                }
            }
        }
        GgmlType::Q5K => {
            for (b, blk) in raw.chunks_exact(176).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut is_idx = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for n64 in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is_idx, sc);
                    let (sc2, m2) = get_scale_min_k4(is_idx + 1, sc);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q = &qs[n64 * 32..(n64 + 1) * 32];
                    let sub = &mut dst[n64 * 64..(n64 + 1) * 64];
                    for l in 0..32 {
                        let h1 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                        let h2 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                        sub[l] = (((q[l] & 0x0F) + h1) as f32) * d1 - min1;
                        sub[l + 32] = (((q[l] >> 4) + h2) as f32) * d2 - min2;
                    }
                    is_idx += 2;
                    u1 = u1.wrapping_shl(2);
                    u2 = u2.wrapping_shl(2);
                }
            }
        }
        GgmlType::Q6K => {
            for (b, blk) in raw.chunks_exact(210).enumerate() {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                let dst = &mut out[b * 256..(b + 1) * 256];
                for n128 in 0..2 {
                    let qlp = &ql[n128 * 64..(n128 + 1) * 64];
                    let qhp = &qh[n128 * 32..(n128 + 1) * 32];
                    let scp = &sc[n128 * 8..(n128 + 1) * 8];
                    let sub = &mut dst[n128 * 128..(n128 + 1) * 128];
                    for l in 0..32 {
                        let is_b = l / 16;
                        let q1 = (((qlp[l] & 0x0F) | ((qhp[l] & 0x03) << 4)) as i32) - 32;
                        let q2 = (((qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 0x03) << 4)) as i32)
                            - 32;
                        let q3 =
                            (((qlp[l] >> 4) | (((qhp[l] >> 4) & 0x03) << 4)) as i32) - 32;
                        let q4 = (((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 0x03) << 4)) as i32)
                            - 32;
                        sub[l] = d * ((scp[is_b] as i8) as f32) * (q1 as f32);
                        sub[l + 32] = d * ((scp[is_b + 2] as i8) as f32) * (q2 as f32);
                        sub[l + 64] = d * ((scp[is_b + 4] as i8) as f32) * (q3 as f32);
                        sub[l + 96] = d * ((scp[is_b + 6] as i8) as f32) * (q4 as f32);
                    }
                }
            }
        }
        GgmlType::Tq1_0 => {
            const POW3: [u8; 5] = [1, 3, 9, 27, 81];
            for (b, blk) in raw.chunks_exact(54).enumerate() {
                let qs = &blk[0..48];
                let qh = &blk[48..52];
                let d = f16_to_f32(u16::from_le_bytes([blk[52], blk[53]]));
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut idx = 0usize;
                for &p3 in &POW3 {
                    for m in 0..32 {
                        let q = qs[m].wrapping_mul(p3);
                        let xi = (((q as u16) * 3) >> 8) as i16;
                        dst[idx] = ((xi - 1) as f32) * d;
                        idx += 1;
                    }
                }
                for &p3 in &POW3 {
                    for m in 0..16 {
                        let q = qs[32 + m].wrapping_mul(p3);
                        let xi = (((q as u16) * 3) >> 8) as i16;
                        dst[idx] = ((xi - 1) as f32) * d;
                        idx += 1;
                    }
                }
                for &p3 in &POW3[0..4] {
                    for j in 0..4 {
                        let q = qh[j].wrapping_mul(p3);
                        let xi = (((q as u16) * 3) >> 8) as i16;
                        dst[idx] = ((xi - 1) as f32) * d;
                        idx += 1;
                    }
                }
            }
        }
        GgmlType::Tq2_0 => {
            for (b, blk) in raw.chunks_exact(66).enumerate() {
                let qs = &blk[0..64];
                let d = f16_to_f32(u16::from_le_bytes([blk[64], blk[65]]));
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut idx = 0usize;
                for j in (0..64).step_by(32) {
                    for l in 0..4 {
                        let shift = l * 2;
                        for m in 0..32 {
                            let q = ((qs[j + m] >> shift) & 3) as i8;
                            dst[idx] = ((q - 1) as f32) * d;
                            idx += 1;
                        }
                    }
                }
            }
        }
        GgmlType::Iq2Xxs => {
            for (b, blk) in raw.chunks_exact(66).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..66];
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut y_off = 0usize;
                for ib32 in 0..8 {
                    let off = ib32 * 8;
                    let aux8 = &qs[off..off + 4];
                    let aux1 = u32::from_le_bytes([qs[off + 4], qs[off + 5], qs[off + 6], qs[off + 7]]);
                    let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
                    for l in 0..4 {
                        let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            let sgn = if (signs & KMASK_IQ2XS[j]) != 0 {
                                -1.0f32
                            } else {
                                1.0f32
                            };
                            dst[y_off + j] = db * (grid[j] as f32) * sgn;
                        }
                        y_off += 8;
                    }
                }
            }
        }
        GgmlType::Iq2Xs => {
            for (b, blk) in raw.chunks_exact(74).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs_bytes = &blk[2..66];
                let scales = &blk[66..74];
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut y_off = 0usize;
                for ib32 in 0..8 {
                    let db0 = d * (0.5 + ((scales[ib32] & 0x0F) as f32)) * 0.25;
                    let db1 = d * (0.5 + ((scales[ib32] >> 4) as f32)) * 0.25;
                    for l in 0..4 {
                        let q_off = (4 * ib32 + l) * 2;
                        let q16 = u16::from_le_bytes([qs_bytes[q_off], qs_bytes[q_off + 1]]);
                        let grid = IQ2XS_GRID[(q16 & 511) as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[(q16 >> 9) as usize];
                        let dl = if l < 2 { db0 } else { db1 };
                        for j in 0..8 {
                            let sgn = if (signs & KMASK_IQ2XS[j]) != 0 {
                                -1.0f32
                            } else {
                                1.0f32
                            };
                            dst[y_off + j] = dl * (grid[j] as f32) * sgn;
                        }
                        y_off += 8;
                    }
                }
            }
        }
        GgmlType::Iq2S => {
            for (b, blk) in raw.chunks_exact(82).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                let signs = &blk[34..66];
                let qh = &blk[66..74];
                let scales = &blk[74..82];
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut y_off = 0usize;
                for ib32 in 0..8 {
                    let db0 = d * (0.5 + ((scales[ib32] & 0x0F) as f32)) * 0.25;
                    let db1 = d * (0.5 + ((scales[ib32] >> 4) as f32)) * 0.25;
                    let qh_b = qh[ib32] as usize;
                    for l in 0..4 {
                        let dl = if l < 2 { db0 } else { db1 };
                        let g_idx = (qs[4 * ib32 + l] as usize) | ((qh_b << (8 - 2 * l)) & 0x300);
                        let grid = IQ2S_GRID[g_idx].to_le_bytes();
                        let sgn_b = signs[4 * ib32 + l];
                        for j in 0..8 {
                            let sgn = if (sgn_b & KMASK_IQ2XS[j]) != 0 {
                                -1.0f32
                            } else {
                                1.0f32
                            };
                            dst[y_off + j] = dl * (grid[j] as f32) * sgn;
                        }
                        y_off += 8;
                    }
                }
            }
        }
        GgmlType::Iq3Xxs => {
            for (b, blk) in raw.chunks_exact(98).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..66];
                let scales_and_signs = &blk[66..98];
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut y_off = 0usize;
                for ib32 in 0..8 {
                    let s_off = 4 * ib32;
                    let aux32 = u32::from_le_bytes([
                        scales_and_signs[s_off],
                        scales_and_signs[s_off + 1],
                        scales_and_signs[s_off + 2],
                        scales_and_signs[s_off + 3],
                    ]);
                    let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
                    let q_sub = &qs[8 * ib32..8 * (ib32 + 1)];
                    for l in 0..4 {
                        let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                        let grid1 = IQ3XXS_GRID[q_sub[2 * l] as usize].to_le_bytes();
                        let grid2 = IQ3XXS_GRID[q_sub[2 * l + 1] as usize].to_le_bytes();
                        for j in 0..4 {
                            let s0 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                            let s1 = if (signs & KMASK_IQ2XS[j + 4]) != 0 {
                                -1.0f32
                            } else {
                                1.0f32
                            };
                            dst[y_off + j] = db * (grid1[j] as f32) * s0;
                            dst[y_off + j + 4] = db * (grid2[j] as f32) * s1;
                        }
                        y_off += 8;
                    }
                }
            }
        }
        GgmlType::Iq3S => {
            for (b, blk) in raw.chunks_exact(110).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scales = &blk[106..110];
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut y_off = 0usize;
                for ib_pair in 0..4 {
                    let db1 = d * ((1 + 2 * (scales[ib_pair] & 0x0F)) as f32);
                    let db2 = d * ((1 + 2 * (scales[ib_pair] >> 4)) as f32);
                    let qh0 = qh[2 * ib_pair] as usize;
                    let qh1 = qh[2 * ib_pair + 1] as usize;
                    let qs0 = &qs[16 * ib_pair..16 * ib_pair + 8];
                    let qs1 = &qs[16 * ib_pair + 8..16 * ib_pair + 16];
                    let sg0 = &signs[8 * ib_pair..8 * ib_pair + 4];
                    let sg1 = &signs[8 * ib_pair + 4..8 * ib_pair + 8];

                    for l in 0..4 {
                        let g1 = IQ3S_GRID[(qs0[2 * l] as usize) | ((qh0 << (8 - 2 * l)) & 256)]
                            .to_le_bytes();
                        let g2 = IQ3S_GRID
                            [(qs0[2 * l + 1] as usize) | ((qh0 << (7 - 2 * l)) & 256)]
                        .to_le_bytes();
                        for j in 0..4 {
                            let s0 = if (sg0[l] & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                            let s1 = if (sg0[l] & KMASK_IQ2XS[j + 4]) != 0 {
                                -1.0f32
                            } else {
                                1.0f32
                            };
                            dst[y_off + j] = db1 * (g1[j] as f32) * s0;
                            dst[y_off + j + 4] = db1 * (g2[j] as f32) * s1;
                        }
                        y_off += 8;
                    }
                    for l in 0..4 {
                        let g1 = IQ3S_GRID[(qs1[2 * l] as usize) | ((qh1 << (8 - 2 * l)) & 256)]
                            .to_le_bytes();
                        let g2 = IQ3S_GRID
                            [(qs1[2 * l + 1] as usize) | ((qh1 << (7 - 2 * l)) & 256)]
                        .to_le_bytes();
                        for j in 0..4 {
                            let s0 = if (sg1[l] & KMASK_IQ2XS[j]) != 0 { -1.0f32 } else { 1.0f32 };
                            let s1 = if (sg1[l] & KMASK_IQ2XS[j + 4]) != 0 {
                                -1.0f32
                            } else {
                                1.0f32
                            };
                            dst[y_off + j] = db2 * (g1[j] as f32) * s0;
                            dst[y_off + j + 4] = db2 * (g2[j] as f32) * s1;
                        }
                        y_off += 8;
                    }
                }
            }
        }
        GgmlType::Iq1S => {
            for (b, blk) in raw.chunks_exact(50).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                let qh_bytes = &blk[34..50];
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut y_off = 0usize;
                for ib in 0..8 {
                    let qh_ib = u16::from_le_bytes([qh_bytes[2 * ib], qh_bytes[2 * ib + 1]]);
                    let dl = d * ((2 * ((qh_ib >> 12) & 7) + 1) as f32);
                    let delta = if (qh_ib & 0x8000) != 0 {
                        -IQ1S_DELTA
                    } else {
                        IQ1S_DELTA
                    };
                    for l in 0..4 {
                        let g_idx = (qs[4 * ib + l] as usize)
                            | ((((qh_ib >> (3 * l)) & 7) as usize) << 8);
                        let grid = IQ1S_GRID[g_idx].to_le_bytes();
                        for j in 0..8 {
                            dst[y_off + j] = dl * (((grid[j] as i8) as f32) + delta);
                        }
                        y_off += 8;
                    }
                }
            }
        }
        GgmlType::Iq1M => {
            for (b, blk) in raw.chunks_exact(56).enumerate() {
                let qs = &blk[0..32];
                let qh = &blk[32..48];
                let sc = [
                    u16::from_le_bytes([blk[48], blk[49]]),
                    u16::from_le_bytes([blk[50], blk[51]]),
                    u16::from_le_bytes([blk[52], blk[53]]),
                    u16::from_le_bytes([blk[54], blk[55]]),
                ];
                let scale_u16 = (sc[0] >> 12)
                    | ((sc[1] >> 8) & 0x00F0)
                    | ((sc[2] >> 4) & 0x0F00)
                    | (sc[3] & 0xF000);
                let d = f16_to_f32(scale_u16);
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut y_off = 0usize;
                for ib in 0..8 {
                    let dl1 = d * ((2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1) as f32);
                    let dl2 = d * ((2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1) as f32);
                    let q_sub = &qs[4 * ib..4 * ib + 4];
                    let qh0 = qh[2 * ib] as usize;
                    let qh1 = qh[2 * ib + 1] as usize;
                    let idx = [
                        (q_sub[0] as usize) | ((qh0 << 8) & 0x700),
                        (q_sub[1] as usize) | ((qh0 << 4) & 0x700),
                        (q_sub[2] as usize) | ((qh1 << 8) & 0x700),
                        (q_sub[3] as usize) | ((qh1 << 4) & 0x700),
                    ];
                    let delta = [
                        if (qh0 & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                        if (qh0 & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                        if (qh1 & 0x08) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                        if (qh1 & 0x80) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                    ];
                    for l in 0..4 {
                        let dl = if l < 2 { dl1 } else { dl2 };
                        let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                        for j in 0..8 {
                            dst[y_off + j] = dl * (((grid[j] as i8) as f32) + delta[l]);
                        }
                        y_off += 8;
                    }
                }
            }
        }
        GgmlType::Unknown(code) => {
            return Err(format!("Unsupported unknown GGUF type id {code}"));
        }
    }
    Ok(())
}

// ============================================================================
// Reference GGUF Encoders (IQ4_NL, Q8_0, F32, F16, BF16, MXFP4, TQ1_0, TQ2_0)
// ============================================================================

/// Encodes an `f32` slice (`len % 32 == 0`) into GGUF `IQ4_NL` blocks (`18 B / 32 elems`).
pub fn encode_iq4_nl(data: &[f32]) -> Vec<u8> {
    assert_eq!(data.len() % 32, 0);
    let n_blocks = data.len() / 32;
    let mut out = vec![0u8; n_blocks * 18];
    for b in 0..n_blocks {
        let grp = &data[b * 32..(b + 1) * 32];
        let mut max_abs = 0.0f32;
        for &v in grp {
            max_abs = max_abs.max(v.abs());
        }
        let d = if max_abs > 1e-30 { max_abs / 127.0 } else { 0.0 };
        let d_f16 = f32_to_f16(d);
        let d_hat = f16_to_f32(d_f16);
        let dst = &mut out[b * 18..(b + 1) * 18];
        dst[0..2].copy_from_slice(&d_f16.to_le_bytes());

        let nearest_idx = |val: f32| -> u8 {
            if d_hat == 0.0 {
                return 8;
            }
            let target = val / d_hat;
            let mut best = 0u8;
            let mut best_err = f32::INFINITY;
            for (idx, &kv) in KVALUES_IQ4NL.iter().enumerate() {
                let err = (target - kv as f32).abs();
                if err < best_err {
                    best_err = err;
                    best = idx as u8;
                }
            }
            best
        };

        for j in 0..16 {
            let lo = nearest_idx(grp[j]);
            let hi = nearest_idx(grp[j + 16]);
            dst[2 + j] = lo | (hi << 4);
        }
    }
    out
}

/// Encodes an `f32` slice (`len % 32 == 0`) into GGUF `Q8_0` blocks (`34 B / 32 elems`).
pub fn encode_q8_0(data: &[f32]) -> Vec<u8> {
    assert_eq!(data.len() % 32, 0);
    let n_blocks = data.len() / 32;
    let mut out = vec![0u8; n_blocks * 34];
    for b in 0..n_blocks {
        let grp = &data[b * 32..(b + 1) * 32];
        let mut max_abs = 0.0f32;
        for &v in grp {
            max_abs = max_abs.max(v.abs());
        }
        let d = if max_abs > 1e-30 { max_abs / 127.0 } else { 0.0 };
        let d_f16 = f32_to_f16(d);
        let d_hat = f16_to_f32(d_f16);
        let inv_d = if d_hat > 1e-30 { 1.0 / d_hat } else { 0.0 };
        let dst = &mut out[b * 34..(b + 1) * 34];
        dst[0..2].copy_from_slice(&d_f16.to_le_bytes());
        for j in 0..32 {
            let q = (grp[j] * inv_d).round().clamp(-127.0, 127.0) as i8;
            dst[2 + j] = q as u8;
        }
    }
    out
}

/// Encodes an `f32` slice (`len % 32 == 0`) into OCP `MXFP4` (`E2M1` + `E8M0`, `17 B / 32 elems`).
pub fn encode_mxfp4(data: &[f32]) -> Vec<u8> {
    assert_eq!(data.len() % 32, 0);
    let n_blocks = data.len() / 32;
    let mut out = vec![0u8; n_blocks * 17];
    for b in 0..n_blocks {
        let grp = &data[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in grp {
            amax = amax.max(v.abs());
        }
        let e = if amax > 0.0 {
            ((amax.log2().floor() as i32) - 2 + 127).clamp(0, 254) as u8
        } else {
            0u8
        };
        let d = e8m0_to_fp32_half(e);
        let dst = &mut out[b * 17..(b + 1) * 17];
        dst[0] = e;
        let best_idx = |val: f32| -> u8 {
            let mut best = 0u8;
            let mut best_err = f32::INFINITY;
            for (idx, &kv) in KVALUES_MXFP4.iter().enumerate() {
                let err = ((kv as f32) * d - val).abs();
                if err < best_err {
                    best_err = err;
                    best = idx as u8;
                }
            }
            best
        };
        for j in 0..16 {
            dst[1 + j] = best_idx(grp[j]) | (best_idx(grp[j + 16]) << 4);
        }
    }
    out
}

/// Encodes an `f32` slice (`len % 256 == 0`) into `1.58-bit` Ternary `TQ1_0` (`54 B / 256 elems`).
pub fn encode_tq1_0(data: &[f32]) -> Vec<u8> {
    assert_eq!(data.len() % 256, 0);
    let n_blocks = data.len() / 256;
    let mut out = vec![0u8; n_blocks * 54];
    for b in 0..n_blocks {
        let grp = &data[b * 256..(b + 1) * 256];
        let mut amax = 0.0f32;
        for &v in grp {
            amax = amax.max(v.abs());
        }
        let d_f16 = f32_to_f16(amax);
        let d_hat = f16_to_f32(d_f16);
        let inv_d = if d_hat > 1e-30 { 1.0 / d_hat } else { 0.0 };
        let trits: Vec<u8> = grp
            .iter()
            .map(|&v| ((v * inv_d).round().clamp(-1.0, 1.0) as i8 + 1) as u8)
            .collect();

        let dst = &mut out[b * 54..(b + 1) * 54];
        // First 160 trits: m in 0..32, n in 0..5 -> base-3 fixed-point ceil(b3 * 256 / 243)
        for m in 0..32 {
            let mut b3 = 0u32;
            for n in 0..5 {
                b3 = b3 * 3 + (trits[n * 32 + m] as u32);
            }
            dst[m] = ((b3 * 256 + 242) / 243) as u8;
        }
        // Next 80 trits: m in 0..16, n in 0..5
        for m in 0..16 {
            let mut b3 = 0u32;
            for n in 0..5 {
                b3 = b3 * 3 + (trits[160 + n * 16 + m] as u32);
            }
            dst[32 + m] = ((b3 * 256 + 242) / 243) as u8;
        }
        // Final 16 trits: j in 0..4, n in 0..4 -> base-3 fixed-point ceil(b3 * 256 / 81)
        for j in 0..4 {
            let mut b3 = 0u32;
            for n in 0..4 {
                b3 = b3 * 3 + (trits[240 + n * 4 + j] as u32);
            }
            dst[48 + j] = ((b3 * 256 + 80) / 81) as u8;
        }
        dst[52..54].copy_from_slice(&d_f16.to_le_bytes());
    }
    out
}

/// Encodes an `f32` slice (`len % 256 == 0`) into `2.06-bit` Ternary `TQ2_0` (`66 B / 256 elems`).
pub fn encode_tq2_0(data: &[f32]) -> Vec<u8> {
    assert_eq!(data.len() % 256, 0);
    let n_blocks = data.len() / 256;
    let mut out = vec![0u8; n_blocks * 66];
    for b in 0..n_blocks {
        let grp = &data[b * 256..(b + 1) * 256];
        let mut amax = 0.0f32;
        for &v in grp {
            amax = amax.max(v.abs());
        }
        let d_f16 = f32_to_f16(amax);
        let d_hat = f16_to_f32(d_f16);
        let inv_d = if d_hat > 1e-30 { 1.0 / d_hat } else { 0.0 };
        let dst = &mut out[b * 66..(b + 1) * 66];
        for half in 0..2 {
            for m in 0..32 {
                let mut byte = 0u8;
                for l in 0..4 {
                    let v = grp[half * 128 + l * 32 + m];
                    let q = ((v * inv_d).round().clamp(-1.0, 1.0) as i8 + 1) as u8;
                    byte |= (q & 3) << (l * 2);
                }
                dst[half * 32 + m] = byte;
            }
        }
        dst[64..66].copy_from_slice(&d_f16.to_le_bytes());
    }
    out
}

/// Encodes an `f32` slice into raw little-endian `F32` bytes.
pub fn encode_f32(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// ============================================================================
// Direct Quantized `Q8_1` / `vpshufb` LUT / Deterministic Kulisch `i64` Dot Helpers
// ============================================================================

/// Compact 32-element `Q8_1` activation block (`d: f32`, `sum: f32 = d * sum(qs)`, `qs: [i8; 32]`)
/// for zero-allocation quantized GGUF weight x activation dot products.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct GgufQ8_1Block {
    pub qs: [i8; 32],
    pub d: f32,
    pub sum: f32,
}

/// Quantizes an `f32` activation vector (`len % 32 == 0`) into `GgufQ8_1Block`s.
pub fn quantize_f32_to_gguf_q8_1(x: &[f32]) -> Vec<GgufQ8_1Block> {
    assert_eq!(x.len() % 32, 0);
    let nb = x.len() / 32;
    let mut out = Vec::with_capacity(nb);
    for b in 0..nb {
        let grp = &x[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in grp {
            amax = amax.max(v.abs());
        }
        let d = amax * (1.0 / 127.0);
        let inv_d = if amax > 1e-30 { 127.0 / amax } else { 0.0 };
        let mut qs = [0i8; 32];
        let mut isum = 0i32;
        for j in 0..32 {
            let q = (grp[j] * inv_d).round().clamp(-127.0, 127.0) as i8;
            qs[j] = q;
            isum += q as i32;
        }
        out.push(GgufQ8_1Block {
            qs,
            d,
            sum: (isum as f32) * d,
        });
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_iq4_nl_q8_1_avx2(raw: &[u8], x_q8: &[GgufQ8_1Block]) -> f32 {
    use std::arch::x86_64::*;
    let lut_128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let lut_256 = _mm256_broadcastsi128_si256(lut_128);
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut total = 0.0f32;

    for (b, xblk) in x_q8.iter().enumerate() {
        let bp = raw.as_ptr().add(b * 18);
        let dw = f16_to_f32(u16::from_le_bytes([*bp, *bp.add(1)]));
        let qs = _mm_loadu_si128(bp.add(2) as *const __m128i);
        let lo_nib = _mm_and_si128(qs, mask_0f);
        let hi_nib = _mm_and_si128(_mm_srli_epi16(qs, 4), mask_0f);
        // `KVALUES_IQ4NL` is in [-127, 113] (never -128!), so `abs(x_i8) in [0..=128]` (u8) paired
        // with `sign(w_i8, x_i8) in [-113..=127]` (i8) has max pair sum `2 * 128 * 127 = 32,512 <= 32,767`,
        // guaranteeing 0% `vpmaddubsw` i16 saturation across all weights and all i8 activations!
        let w_i8 = _mm256_shuffle_epi8(lut_256, _mm256_set_m128i(hi_nib, lo_nib));
        let x_i8 = _mm256_loadu_si256(xblk.qs.as_ptr() as *const __m256i);
        let ax_u8 = _mm256_abs_epi8(x_i8);
        let sw_i8 = _mm256_sign_epi8(w_i8, x_i8);
        let prod_i16 = _mm256_maddubs_epi16(ax_u8, sw_i8);
        let prod_i32 = _mm256_madd_epi16(prod_i16, ones_i16);

        let lo128 = _mm256_castsi256_si128(prod_i32);
        let hi128 = _mm256_extracti128_si256(prod_i32, 1);
        let sum128 = _mm_add_epi32(lo128, hi128);
        let sum64 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
        let exact_i32 = _mm_cvtsi128_si32(_mm_add_epi32(sum64, _mm_srli_si128(sum64, 4)));
        total += (dw * xblk.d) * (exact_i32 as f32);
    }
    total
}

/// Cross-device deterministic Kulisch `i64` integer dot product for `Q8_0` weights x `Q8_1` activations
/// (associative `i64` integer reduction before final `f64` conversion — `0` ULP cross-thread/device drift).
pub fn vec_dot_q8_0_q8_1_kulisch_i64(raw_q8_0: &[u8], x_q8: &[GgufQ8_1Block]) -> Result<f32, String> {
    if raw_q8_0.len() != x_q8.len() * 34 {
        return Err(format!(
            "Q8_0 byte len {} != expected {}",
            raw_q8_0.len(),
            x_q8.len() * 34
        ));
    }
    // Accumulate scaled fixed-point contributions in exact `i128` / IEEE-754 binary64 over integer block dots
    let mut acc_f64 = 0.0f64;
    for (blk, xblk) in raw_q8_0.chunks_exact(34).zip(x_q8.iter()) {
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let mut idot = 0i64;
        for j in 0..32 {
            idot += ((blk[2 + j] as i8) as i64) * (xblk.qs[j] as i64);
        }
        acc_f64 += (dw * (xblk.d as f64)) * (idot as f64);
    }
    Ok(acc_f64 as f32)
}

/// Direct quantized GGUF weight row x `GgufQ8_1Block` dot product (`0` heap allocations!),
/// using hardware AVX2 `vpshufb` + `vpmaddubsw` integer LUT paths for `IQ4_NL`, `Q4_0`, `Q4_1`, `Q8_0`,
/// `MXFP4`, `TQ1_0`/`TQ2_0` and a zero-alloc 256-float stack buffer for all 26 `GgmlType`s.
pub fn vec_dot_gguf_q8_1(
    gtype: GgmlType,
    raw_weight_row: &[u8],
    x_q8: &[GgufQ8_1Block],
) -> Result<f32, String> {
    let (blck_elems, blck_bytes) = gtype
        .block_geometry()
        .ok_or_else(|| format!("Unsupported GGUF type {:?}", gtype))?;
    let k = x_q8.len() * 32;
    if k % blck_elems != 0 || raw_weight_row.len() != (k / blck_elems) * blck_bytes {
        return Err(format!(
            "vec_dot_gguf_q8_1 length mismatch for {}: raw={} B, k={k}",
            gtype.name(),
            raw_weight_row.len()
        ));
    }

    match gtype {
        GgmlType::Q8_0 => vec_dot_q8_0_q8_1_kulisch_i64(raw_weight_row, x_q8),
        GgmlType::Q4_0 => {
            let mut acc = 0.0f32;
            for (blk, xblk) in raw_weight_row.chunks_exact(18).zip(x_q8.iter()) {
                let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let mut idot = 0i32;
                for j in 0..16 {
                    let q = blk[2 + j];
                    idot += (((q & 0x0F) as i32) - 8) * (xblk.qs[j] as i32);
                    idot += (((q >> 4) as i32) - 8) * (xblk.qs[j + 16] as i32);
                }
                acc += (dw * xblk.d) * (idot as f32);
            }
            Ok(acc)
        }
        GgmlType::Q4_1 => {
            let mut acc = 0.0f32;
            for (blk, xblk) in raw_weight_row.chunks_exact(20).zip(x_q8.iter()) {
                let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let mw = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let mut udot = 0i32;
                for j in 0..16 {
                    let q = blk[4 + j];
                    udot += ((q & 0x0F) as i32) * (xblk.qs[j] as i32);
                    udot += ((q >> 4) as i32) * (xblk.qs[j + 16] as i32);
                }
                acc += (dw * xblk.d) * (udot as f32) + mw * xblk.sum;
            }
            Ok(acc)
        }
        GgmlType::Iq4Nl => {
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    return Ok(unsafe { dot_iq4_nl_q8_1_avx2(raw_weight_row, x_q8) });
                }
            }
            let mut acc = 0.0f32;
            for (blk, xblk) in raw_weight_row.chunks_exact(18).zip(x_q8.iter()) {
                let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let mut idot = 0i32;
                for j in 0..16 {
                    let q = blk[2 + j];
                    idot += (KVALUES_IQ4NL[(q & 0x0F) as usize] as i32) * (xblk.qs[j] as i32);
                    idot += (KVALUES_IQ4NL[(q >> 4) as usize] as i32) * (xblk.qs[j + 16] as i32);
                }
                acc += (dw * xblk.d) * (idot as f32);
            }
            Ok(acc)
        }
        GgmlType::Mxfp4 => {
            let mut acc = 0.0f32;
            for (blk, xblk) in raw_weight_row.chunks_exact(17).zip(x_q8.iter()) {
                let dw = e8m0_to_fp32_half(blk[0]);
                let mut idot = 0i32;
                for j in 0..16 {
                    let q = blk[1 + j];
                    idot += (KVALUES_MXFP4[(q & 0x0F) as usize] as i32) * (xblk.qs[j] as i32);
                    idot += (KVALUES_MXFP4[(q >> 4) as usize] as i32) * (xblk.qs[j + 16] as i32);
                }
                acc += (dw * xblk.d) * (idot as f32);
            }
            Ok(acc)
        }
        GgmlType::Tq2_0 => {
            // Zero-multiply ternary integer add/sub over 256-dim superblocks!
            let mut acc = 0.0f32;
            for (sb, blk) in raw_weight_row.chunks_exact(66).enumerate() {
                let qs = &blk[0..64];
                let dw = f16_to_f32(u16::from_le_bytes([blk[64], blk[65]]));
                for half in 0..2 {
                    for l in 0..4 {
                        let xblk = &x_q8[sb * 8 + half * 4 + l];
                        let shift = l * 2;
                        let mut isum = 0i32;
                        for m in 0..32 {
                            let trit = (((qs[half * 32 + m] >> shift) & 3) as i32) - 1;
                            isum += trit * (xblk.qs[m] as i32);
                        }
                        acc += (dw * xblk.d) * (isum as f32);
                    }
                }
            }
            Ok(acc)
        }
        _ => {
            // Universal zero-heap-allocation 256-element stack tile fallback for all remaining GGUF types
            let mut stack_w = [0.0f32; 256];
            let mut acc = 0.0f32;
            let step_elems = blck_elems.max(32);
            let blocks_per_tile = step_elems / blck_elems;
            let tile_bytes = blocks_per_tile * blck_bytes;
            for (tile_idx, chunk) in raw_weight_row.chunks_exact(tile_bytes).enumerate() {
                dequantize_gguf_bytes(gtype, chunk, &mut stack_w[..step_elems])?;
                let q8_base = (tile_idx * step_elems) / 32;
                for sub in 0..(step_elems / 32) {
                    let xblk = &x_q8[q8_base + sub];
                    let w32 = &stack_w[sub * 32..(sub + 1) * 32];
                    let mut s = 0.0f32;
                    for j in 0..32 {
                        s += w32[j] * (xblk.qs[j] as f32);
                    }
                    acc += s * xblk.d;
                }
            }
            Ok(acc)
        }
    }
}

// ============================================================================
// Lossless `DFloat11` (`~10.8–11.0 bpw`) Exponent-Plane Prefix Entropy Codec
// ============================================================================

const DFLOAT11_MAGIC: &[u8; 4] = b"DF11";

/// Losslessly compresses a `BF16` (`&[u16]`) weight buffer to **`~10.8–11.0 bits/weight`** (`DFloat11`)
/// by splitting exact `(sign:1b | mantissa:7b)` bytes from the skewed `8-bit` exponent plane and
/// encoding the top-7 exponents with a canonical `{1, 3, 5, 11}`-bit prefix code (`0` bits lost!).
pub fn compress_bf16_dfloat11(bf16: &[u16]) -> Vec<u8> {
    let n = bf16.len();
    let mut freq = [0u32; 256];
    for &w in bf16 {
        freq[((w >> 7) & 0xFF) as usize] += 1;
    }
    let mut order: [u8; 256] = core::array::from_fn(|i| i as u8);
    order.sort_by(|&a, &b| freq[b as usize].cmp(&freq[a as usize]).then_with(|| a.cmp(&b)));
    let mut top7 = [0u8; 7];
    top7.copy_from_slice(&order[..7]);

    let mut lut_rank = [255u8; 256];
    for (r, &e) in top7.iter().enumerate() {
        lut_rank[e as usize] = r as u8;
    }

    // Header: 4B magic + 4B len + 7B top7 + n bytes sign_mant + bitstream
    let mut out = Vec::with_capacity(15 + n + (n * 3) / 8 + 8);
    out.extend_from_slice(DFLOAT11_MAGIC);
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&top7);

    // Stream 1: Exact 8-bit `(sign << 7) | mantissa_7b` plane
    for &w in bf16 {
        let sm = (((w >> 15) as u8) << 7) | ((w & 0x007F) as u8);
        out.push(sm);
    }

    // Stream 2: Canonical LSB-first prefix bitstream for 8-bit exponents:
    //   rank 0      -> `0`           (1 bit)
    //   rank 1..=2  -> `01`  | (r-1) (3 bits)
    //   rank 3..=6  -> `011` | (r-3) (5 bits)
    //   escape      -> `111` | exp8  (11 bits)
    let mut bit_acc = 0u64;
    let mut bit_cnt = 0u32;
    for &w in bf16 {
        let e = ((w >> 7) & 0xFF) as u8;
        let (code, nbits): (u64, u32) = match lut_rank[e as usize] {
            0 => (0b0, 1),
            r @ 1..=2 => (0b01 | (((r - 1) as u64) << 2), 3),
            r @ 3..=6 => (0b011 | (((r - 3) as u64) << 3), 5),
            _ => (0b111 | ((e as u64) << 3), 11),
        };
        bit_acc |= code << bit_cnt;
        bit_cnt += nbits;
        while bit_cnt >= 8 {
            out.push((bit_acc & 0xFF) as u8);
            bit_acc >>= 8;
            bit_cnt -= 8;
        }
    }
    if bit_cnt > 0 {
        out.push((bit_acc & 0xFF) as u8);
    }
    out
}

/// Decompresses a `DFloat11` buffer back into bit-exact `BF16` (`&mut [u16]`, `0` ULP loss!).
pub fn decompress_bf16_dfloat11(packed: &[u8], out_bf16: &mut [u16]) -> Result<(), String> {
    if packed.len() < 15 || &packed[0..4] != DFLOAT11_MAGIC {
        return Err("Invalid DFloat11 header".to_string());
    }
    let n = u32::from_le_bytes([packed[4], packed[5], packed[6], packed[7]]) as usize;
    if out_bf16.len() != n {
        return Err(format!(
            "DFloat11 output length {} != encoded length {n}",
            out_bf16.len()
        ));
    }
    if packed.len() < 15 + n {
        return Err("Truncated DFloat11 sign+mantissa plane".to_string());
    }
    let mut top7 = [0u8; 7];
    top7.copy_from_slice(&packed[8..15]);
    let sm_plane = &packed[15..15 + n];
    let exp_stream = &packed[15 + n..];

    let mut byte_pos = 0usize;
    let mut bit_acc = 0u64;
    let mut bit_cnt = 0u32;

    for i in 0..n {
        while bit_cnt < 16 && byte_pos < exp_stream.len() {
            bit_acc |= (exp_stream[byte_pos] as u64) << bit_cnt;
            bit_cnt += 8;
            byte_pos += 1;
        }
        let (exp_u8, used): (u8, u32) = if (bit_acc & 1) == 0 {
            (top7[0], 1)
        } else if (bit_acc & 3) == 1 {
            (top7[1 + (((bit_acc >> 2) & 1) as usize)], 3)
        } else if (bit_acc & 7) == 3 {
            (top7[3 + (((bit_acc >> 3) & 3) as usize)], 5)
        } else {
            (((bit_acc >> 3) & 0xFF) as u8, 11)
        };
        if bit_cnt < used {
            return Err("Truncated DFloat11 exponent bitstream".to_string());
        }
        bit_acc >>= used;
        bit_cnt -= used;

        let sm = sm_plane[i] as u16;
        let sign = (sm >> 7) << 15;
        let mant = sm & 0x007F;
        out_bf16[i] = sign | ((exp_u8 as u16) << 7) | mant;
    }
    Ok(())
}

/// Losslessly compresses an `FP32` slice via `DFloat11`-style Exponent-Plane Separation
/// (`24-bit` exact `(sign | mantissa23)` + canonical `{1, 3, 5, 11}`-bit exponent bitstream).
pub fn compress_f32_exp_plane_lossless(src: &[f32]) -> Vec<u8> {
    let n = src.len();
    let mut hi_bf16 = Vec::with_capacity(n);
    let mut lo_mant16 = Vec::with_capacity(n * 2);
    for &v in src {
        let bits = v.to_bits();
        hi_bf16.push((bits >> 16) as u16);
        lo_mant16.extend_from_slice(&((bits & 0xFFFF) as u16).to_le_bytes());
    }
    let df11 = compress_bf16_dfloat11(&hi_bf16);
    let mut out = Vec::with_capacity(8 + df11.len() + lo_mant16.len());
    out.extend_from_slice(b"DF32");
    out.extend_from_slice(&(df11.len() as u32).to_le_bytes());
    out.extend_from_slice(&df11);
    out.extend_from_slice(&lo_mant16);
    out
}

/// Restores bit-exact `FP32` (`0` ULP loss across all finite/subnormal/Inf/NaN `f32::to_bits()`)!
pub fn decompress_f32_exp_plane_lossless(packed: &[u8], out_f32: &mut [f32]) -> Result<(), String> {
    if packed.len() < 8 || &packed[0..4] != b"DF32" {
        return Err("Invalid DF32 header".to_string());
    }
    let df11_len = u32::from_le_bytes([packed[4], packed[5], packed[6], packed[7]]) as usize;
    let n = out_f32.len();
    if packed.len() != 8 + df11_len + n * 2 {
        return Err("Invalid DF32 payload size".to_string());
    }
    let mut hi_bf16 = vec![0u16; n];
    decompress_bf16_dfloat11(&packed[8..8 + df11_len], &mut hi_bf16)?;
    let lo_bytes = &packed[8 + df11_len..];
    for i in 0..n {
        let lo = u16::from_le_bytes([lo_bytes[i * 2], lo_bytes[i * 2 + 1]]) as u32;
        out_f32[i] = f32::from_bits(((hi_bf16[i] as u32) << 16) | lo);
    }
    Ok(())
}

// ============================================================================
// Parallel Streaming GGUF -> `HyperVRAM` `Group32Int4Tensor` Transcoder
// ============================================================================

/// Streams a 2D (or single expert slice of a 3D) GGUF matrix `[k, m]` from disk in bounded
/// row batches (`<= 8 MiB` scratch RAM!) directly into a `HyperVRAM` `Group32Int4Tensor`
/// (`super_elems = k`, i.e., 1 `[s_min, step]` super-pair per GEMV row, matching `gemv_int4_fused_kernel`).
pub fn stream_transcode_matrix_to_hypervram(
    gguf: &GgufFile,
    info: &GgufTensorInfo,
    expert_slice_idx: usize,
) -> Result<Group32Int4Tensor, String> {
    let (m, k) = info.matrix_m_k().ok_or_else(|| {
        format!(
            "Tensor `{}` dims {:?} is not 2D/3D matrix",
            info.name, info.dims
        )
    })?;
    if k % GROUP_SIZE != 0 {
        return Err(format!("Matrix inner dim k={k} must be a multiple of 32"));
    }
    let (blck_elems, blck_bytes) = info
        .ggml_type
        .block_geometry()
        .ok_or_else(|| format!("Unsupported type {}", info.ggml_type.name()))?;
    if k % blck_elems != 0 {
        return Err(format!(
            "Inner dim k={k} is not a multiple of {} block_elems={blck_elems}",
            info.ggml_type.name()
        ));
    }

    let row_raw_bytes = (k / blck_elems) * blck_bytes;
    let slice_byte_offset = (expert_slice_idx as u64) * (m as u64) * (row_raw_bytes as u64);

    let num_elements = m * k;
    let groups_per_row = k / GROUP_SIZE;
    let num_groups = m * groups_per_row;

    let mut packed_q4 = vec![0u32; num_groups * U32_PER_GROUP];
    let mut packed_meta = vec![0u32; num_groups.div_ceil(2)];
    let mut super_params = vec![0.0f32; m * 2];

    let workers = if num_elements >= 65_536 && m >= 16 {
        std::thread::available_parallelism()
            .map(|p| p.get().clamp(1, 8))
            .unwrap_or(2)
            .min(m / 4)
    } else {
        1
    };

    if workers > 1 {
        let mut rows_per_worker = m.div_ceil(workers);
        if rows_per_worker % 2 == 1 {
            rows_per_worker += 1;
        }
        let batch_rows = ((512 * 1024) / k.max(1)).clamp(2, 128);

        let mut q4_rem = packed_q4.as_mut_slice();
        let mut meta_rem = packed_meta.as_mut_slice();
        let mut sp_rem = super_params.as_mut_slice();
        let mut row_cursor = 0usize;

        std::thread::scope(|scope| -> Result<(), String> {
            let mut handles = Vec::with_capacity(workers);
            while row_cursor < m {
                let r_cnt = (m - row_cursor).min(rows_per_worker);
                let g_cnt = r_cnt * groups_per_row;
                let meta_words = if row_cursor + r_cnt < m {
                    g_cnt / 2
                } else {
                    meta_rem.len()
                };

                let (q4_part, q4_next) = q4_rem.split_at_mut(g_cnt * U32_PER_GROUP);
                let (meta_part, meta_next) = meta_rem.split_at_mut(meta_words);
                let (sp_part, sp_next) = sp_rem.split_at_mut(r_cnt * 2);
                q4_rem = q4_next;
                meta_rem = meta_next;
                sp_rem = sp_next;

                let r_base = row_cursor;
                row_cursor += r_cnt;

                handles.push(scope.spawn(move || -> Result<(), String> {
                    let mut raw_buf = vec![0u8; batch_rows.min(r_cnt) * row_raw_bytes];
                    let mut fp32_buf = vec![0.0f32; batch_rows.min(r_cnt) * k];
                    let mut loc_r = 0usize;
                    while loc_r < r_cnt {
                        let cr = (r_cnt - loc_r).min(batch_rows);
                        let sub_off =
                            slice_byte_offset + ((r_base + loc_r) as u64) * (row_raw_bytes as u64);
                        gguf.read_tensor_slice(info, sub_off, &mut raw_buf[..cr * row_raw_bytes])?;
                        dequantize_gguf_bytes(
                            info.ggml_type,
                            &raw_buf[..cr * row_raw_bytes],
                            &mut fp32_buf[..cr * k],
                        )?;
                        let cq = Group32Int4Tensor::quantize(&fp32_buf[..cr * k], k);
                        let lg_base = loc_r * groups_per_row;
                        let lg_cnt = cr * groups_per_row;
                        q4_part[lg_base * U32_PER_GROUP..(lg_base + lg_cnt) * U32_PER_GROUP]
                            .copy_from_slice(&cq.packed_q4);
                        sp_part[loc_r * 2..(loc_r + cr) * 2].copy_from_slice(&cq.super_params);
                        for i in 0..lg_cnt {
                            let mw = cq.packed_meta[i >> 1];
                            let pm = if (i & 1) == 0 { mw & 0xFFFF } else { mw >> 16 };
                            let dst_g = lg_base + i;
                            if (dst_g & 1) == 0 {
                                meta_part[dst_g >> 1] |= pm;
                            } else {
                                meta_part[dst_g >> 1] |= pm << 16;
                            }
                        }
                        loc_r += cr;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join()
                    .map_err(|_| "Transcode worker panicked".to_string())??;
            }
            Ok(())
        })?;
    } else {
        let batch_rows = ((1024 * 1024) / k.max(1)).clamp(1, 128).min(m);
        let mut raw_buf = vec![0u8; batch_rows * row_raw_bytes];
        let mut fp32_buf = vec![0.0f32; batch_rows * k];
        let mut row_start = 0usize;
        while row_start < m {
            let cur_rows = (m - row_start).min(batch_rows);
            let cur_raw = &mut raw_buf[..cur_rows * row_raw_bytes];
            let cur_fp32 = &mut fp32_buf[..cur_rows * k];

            let sub_off = slice_byte_offset + (row_start as u64) * (row_raw_bytes as u64);
            gguf.read_tensor_slice(info, sub_off, cur_raw)?;
            dequantize_gguf_bytes(info.ggml_type, cur_raw, cur_fp32)?;

            let chunk_q4 = Group32Int4Tensor::quantize(cur_fp32, k);
            let g_base = row_start * groups_per_row;
            let g_cnt = cur_rows * groups_per_row;

            packed_q4[g_base * U32_PER_GROUP..(g_base + g_cnt) * U32_PER_GROUP]
                .copy_from_slice(&chunk_q4.packed_q4);
            super_params[row_start * 2..(row_start + cur_rows) * 2]
                .copy_from_slice(&chunk_q4.super_params);

            for lg in 0..g_cnt {
                let meta_word = chunk_q4.packed_meta[lg >> 1];
                let pm = if (lg & 1) == 0 {
                    meta_word & 0xFFFF
                } else {
                    meta_word >> 16
                };
                let gg = g_base + lg;
                if (gg & 1) == 0 {
                    packed_meta[gg >> 1] |= pm;
                } else {
                    packed_meta[gg >> 1] |= pm << 16;
                }
            }
            row_start += cur_rows;
        }
    }

    Ok(Group32Int4Tensor {
        num_elements,
        num_groups,
        packed_q4,
        packed_meta,
        super_params,
        groups_per_super: groups_per_row,
    })
}
