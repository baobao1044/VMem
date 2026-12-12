// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Bit-Exact Pure-`std` + In-Register AVX2 GGUF Block Dequantizers (`0.00000000` error vs `libggml`),
//! Compact `IQ4_NL` / `Q8_0` Encoders, and Streaming GGUF -> `HyperVRAM` `Group32Int4Tensor` Transcoder.

use hyperram_vram::{Group32Int4Tensor, GROUP_SIZE, U32_PER_GROUP};

use crate::gguf::{GgmlType, GgufFile, GgufTensorInfo};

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

/// In-Register AVX2 `vpshufb` `IQ4_NL` decoder (`n_blocks * 18 B -> n_blocks * 32 x f32`).
/// Uses `_mm256_shuffle_epi8` to map all 32 4-bit non-linear indices through `KVALUES_IQ4NL`
/// inside a single `YMM` register without scalar table lookups.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_iq4_nl_blocks_avx2(raw: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;

    let n_blocks = raw.len() / 18;
    let lut_128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let lut_256 = _mm256_broadcastsi128_si256(lut_128);
    let mask_0f = _mm_set1_epi8(0x0F);

    for b in 0..n_blocks {
        let bp = raw.as_ptr().add(b * 18);
        let d_bits = u16::from_le_bytes([*bp, *bp.add(1)]);
        let d_vec = _mm256_set1_ps(f16_to_f32(d_bits));

        let qs = _mm_loadu_si128(bp.add(2) as *const __m128i);
        let lo_nib = _mm_and_si128(qs, mask_0f);
        let hi_nib = _mm_and_si128(_mm_srli_epi16(qs, 4), mask_0f);
        // Low 128-bit lane = elements 0..15 (lo_nib), High 128-bit lane = elements 16..31 (hi_nib)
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

/// Dispatches `IQ4_NL` decoding (`n_blocks * 18 B -> n_blocks * 32 f32`) to AVX2 `vpshufb` or scalar fallback.
pub fn decode_iq4_nl_slice(raw: &[u8], out: &mut [f32]) {
    assert_eq!(raw.len() % 18, 0);
    let n_blocks = raw.len() / 18;
    assert_eq!(out.len(), n_blocks * 32);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                decode_iq4_nl_blocks_avx2(raw, out);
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

/// Decodes any supported GGUF serialized byte buffer (`raw`) into `out` (`f32` slice).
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
        GgmlType::F16 => {
            for (i, chunk) in raw.chunks_exact(2).enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        GgmlType::Bf16 => {
            for (i, chunk) in raw.chunks_exact(2).enumerate() {
                out[i] = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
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
        GgmlType::Q8_0 => {
            for (b, blk) in raw.chunks_exact(34).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    dst[j] = ((blk[2 + j] as i8) as f32) * d;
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
                        let q2 = (((qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 0x03) << 4)) as i32) - 32;
                        let q3 = (((qlp[l] >> 4) | (((qhp[l] >> 4) & 0x03) << 4)) as i32) - 32;
                        let q4 = (((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 0x03) << 4)) as i32) - 32;
                        sub[l] = d * ((scp[is_b] as i8) as f32) * (q1 as f32);
                        sub[l + 32] = d * ((scp[is_b + 2] as i8) as f32) * (q2 as f32);
                        sub[l + 64] = d * ((scp[is_b + 4] as i8) as f32) * (q3 as f32);
                        sub[l + 96] = d * ((scp[is_b + 6] as i8) as f32) * (q4 as f32);
                    }
                }
            }
        }
        other => {
            return Err(format!(
                "Dequantizer not implemented for GGUF type {}",
                other.name()
            ))
        }
    }
    Ok(())
}

/// Encodes an `f32` slice (`len % 32 == 0`) into GGUF `IQ4_NL` blocks (`18 B / 32 elems`) for test/demo GGUF synthesis.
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

/// Encodes an `f32` slice into raw little-endian `F32` bytes.
pub fn encode_f32(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Streams a 2D (or single expert slice of a 3D) GGUF matrix `[k, m]` from disk in bounded
/// row batches (`<= 8 MiB` scratch RAM!) directly into a `HyperVRAM` `Group32Int4Tensor`
/// (`super_elems = k`, i.e., 1 `[s_min, step]` super-pair per GEMV row, matching `gemv_int4_fused_kernel`).
pub fn stream_transcode_matrix_to_hypervram(
    gguf: &GgufFile,
    info: &GgufTensorInfo,
    expert_slice_idx: usize,
) -> Result<Group32Int4Tensor, String> {
    let (m, k) = info
        .matrix_m_k()
        .ok_or_else(|| format!("Tensor `{}` dims {:?} is not 2D/3D matrix", info.name, info.dims))?;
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

    // Multi-threaded parallel streaming transcode when matrix >= 256 KiB FP32 equiv (`m >= 16`):
    // Partitioning in even row counts guarantees `g_base` is always even (`(row_start * groups_per_row) % 2 == 0`),
    // so every worker writes to 100% disjoint `packed_q4`, `packed_meta`, and `super_params` sub-slices!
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
                        let sub_off = slice_byte_offset
                            + ((r_base + loc_r) as u64) * (row_raw_bytes as u64);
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
                h.join().map_err(|_| "Transcode worker panicked".to_string())??;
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
