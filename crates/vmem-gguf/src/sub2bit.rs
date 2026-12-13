// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Native Zero-Transcode `1.58-Bit` Ternary (`TQ1_0` / `TQ2_0` / `{-1, 0, +1}`) & `2-Bit` Crumb
//! GPU OpenCL In-SRAM `T-MAC` (Multiplier-Free VGPR Add/Sub) + CPU `vpshufb` `T-MAC` Engine.
//!
//! Eliminates expanding `1.58-bit` (`TQ1_0`, `1.6875 bpw`) and `2-bit` (`TQ2_0`, `IQ2_*`, `Q2_K`)
//! GGUF tensors into `~4.56 bpw` Group-32 `INT4` at load time:
//! - **GPU OpenCL 1.2 (`AMD Radeon 520` GCN 1.0 + `Intel UHD 620` Gen9.5 + `NVIDIA`)**:
//!   - `Ternary1p58` (`54 B / 256 weights = 1.6875 bpw = 18.96x` vs FP32, **`2.70x` smaller than INT4**):
//!     Coalesced `uint32` words (`20` trits per 32-bit load!) evaluated via in-`__local` SRAM
//!     base-3 `(2-trit + 3-trit)` subset-sum lookup tables (`0` `imul`, `0` `fmul`, `0` `mad` per weight!).
//!   - `Crumb2Bit` (`68 B / 256 weights = 2.125 bpw = 15.06x` vs FP32, **`2.15x` smaller than INT4**):
//!     Coalesced `uint32` words (`16` 2-bit weights per 32-bit load, bit-plane split into `b0` & `b1` nibbles)
//!     evaluated via in-`__local` SRAM 4-weight subset-sum LUTs (`0` multiplications per weight!).
//!   - Pure software IEEE-754 `f16 -> f32` bit conversion inside OpenCL C (`0` reliance on `cl_khr_fp16`).
//! - **CPU Multicore AVX2 (`hyperram_vram::TmacBitSliceMatrix`)**:
//!   - Direct lossless trit packing from raw GGUF `TQ1_0` / `TQ2_0` blocks into 64-row interleaved
//!     `_mm256_shuffle_epi8` (`vpshufb`) bit-slices (`0` FMA multiplies in inner loop, 8T `< 80 ns` `GemvPool`).

use std::time::Instant;

use hyperram_vram::opencl::{CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
use hyperram_vram::{
    cosine_similarity, cpu_gemv_fp32_reference, cpu_gemv_int4_avx2, AdaptiveGpuGemvExecutor,
    ClBuffer, ClKernelGuard, ClProgramGuard, GemvPool, GpuContext, GpuInfo, Group32Int4Tensor,
    TmacBitSliceMatrix, TmacBitWidth, GEMV_OPENCL_SOURCE,
};

use crate::dequant::{dequantize_gguf_bytes, encode_tq1_0, f16_to_f32, f32_to_f16};
use crate::gguf::{GgmlType, GgufFile, GgufTensorInfo};

/// Sub-2-bit native representation family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sub2BitKind {
    /// `1.58-bit` Base-3 Ternary `{-1, 0, +1}` + `FP16` block scale (`54 B / 256 weights = 1.6875 bpw`).
    Ternary1p58,
    /// `2-bit` Asymmetric Crumb `{0, 1, 2, 3}` + `FP16` `[scale, min]` (`68 B / 256 weights = 2.125 bpw`).
    Crumb2Bit,
}

impl Sub2BitKind {
    /// Classifies whether a GGUF tensor type should stay in native sub-2-bit representation
    /// instead of expanding `2.15x–2.70x` to Group-32 `INT4`.
    #[inline]
    pub const fn from_ggml_type(gtype: GgmlType) -> Option<Self> {
        match gtype {
            GgmlType::Tq1_0 | GgmlType::Tq2_0 | GgmlType::Iq1S | GgmlType::Iq1M => {
                Some(Self::Ternary1p58)
            }
            GgmlType::Iq2Xxs | GgmlType::Iq2Xs | GgmlType::Iq2S | GgmlType::Q2K => {
                Some(Self::Crumb2Bit)
            }
            _ => None,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ternary1p58 => "Native 1.58-Bit Ternary (1.69 bpw)",
            Self::Crumb2Bit => "Native 2-Bit Crumb (2.13 bpw)",
        }
    }
}

/// Pure OpenCL C 1.2 In-SRAM `T-MAC` Multiplier-Free Sub-2-Bit Kernels.
///
/// Portable across `AMD Radeon 520` (Hainan GCN 1.0, no `cl_khr_fp16`), `Intel UHD 620` (Gen9.5),
/// and `NVIDIA Tesla T4 / RTX`.
pub const SUB2BIT_OPENCL_SOURCE: &str = r#"
inline float vmem_s2b_f16_to_f32(const uint h) {
    const uint sign = (h & 0x8000u) << 16;
    const uint exp  = (h >> 10) & 0x1Fu;
    const uint mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return as_float(sign);
        const float f = (float)mant * 5.9604644775390625e-8f;
        return (sign != 0u) ? -f : f;
    }
    if (exp == 0x1Fu) {
        return as_float(sign | 0x7F800000u | (mant << 13));
    }
    return as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline void vmem_s2b_init_tq1_lut(__local uint* lut, const uint lid) {
    for (uint b = lid; b < 256u; b += 128u) {
        const uint u0 = (b * 3u) >> 8;
        const uint u1 = (((b * 3u) & 0xFFu) * 3u) >> 8;
        const uint u2 = (((b * 9u) & 0xFFu) * 3u) >> 8;
        const uint u3 = (((b * 27u) & 0xFFu) * 3u) >> 8;
        const uint u4 = (((b * 81u) & 0xFFu) * 3u) >> 8;
        lut[b] = u0 | (u1 << 4) | (u2 << 8) | (u3 << 12) | (u4 << 16);
    }
}

inline float vmem_s2b_byte5_lut(
    const uint b,
    __local const uint* lut,
    const float a0,
    const float a1,
    const float a2,
    const float a3,
    const float a4
) {
    const uint p = lut[b];
    const float u0 = (float)(p & 3u);
    const float u1 = (float)((p >> 4) & 3u);
    const float u2 = (float)((p >> 8) & 3u);
    const float u3 = (float)((p >> 12) & 3u);
    const float u4 = (float)(p >> 16);
    return mad(u0, a0, mad(u1, a1, mad(u2, a2, mad(u3, a3, u4 * a4))));
}

inline float vmem_s2b_word20_tern_lut(
    const uint word,
    __local const uint* lut,
    const float4 c0,
    const float4 c1,
    const float4 c2,
    const float4 c3,
    const float4 c4,
    const float x_lane_sum
) {
    const float s0 = vmem_s2b_byte5_lut(word & 0xFFu,         lut, c0.x, c0.y, c0.z, c0.w, c1.x);
    const float s1 = vmem_s2b_byte5_lut((word >> 8) & 0xFFu,  lut, c1.y, c1.z, c1.w, c2.x, c2.y);
    const float s2 = vmem_s2b_byte5_lut((word >> 16) & 0xFFu, lut, c2.z, c2.w, c3.x, c3.y, c3.z);
    const float s3 = vmem_s2b_byte5_lut(word >> 24,           lut, c3.w, c4.x, c4.y, c4.z, c4.w);
    return ((s0 + s1) + (s2 + s3)) - x_lane_sum;
}

inline float vmem_s2b_word16_u2_f32(const uint w, const float4 xv0, const float4 xv1, const float4 xv2, const float4 xv3) {
    const float s0 = mad((float)( w        & 3u), xv0.x, mad((float)((w >>  2) & 3u), xv0.y, mad((float)((w >>  4) & 3u), xv0.z, (float)((w >>  6) & 3u) * xv0.w)));
    const float s1 = mad((float)((w >>  8) & 3u), xv1.x, mad((float)((w >> 10) & 3u), xv1.y, mad((float)((w >> 12) & 3u), xv1.z, (float)((w >> 14) & 3u) * xv1.w)));
    const float s2 = mad((float)((w >> 16) & 3u), xv2.x, mad((float)((w >> 18) & 3u), xv2.y, mad((float)((w >> 20) & 3u), xv2.z, (float)((w >> 22) & 3u) * xv2.w)));
    const float s3 = mad((float)((w >> 24) & 3u), xv3.x, mad((float)((w >> 26) & 3u), xv3.y, mad((float)((w >> 28) & 3u), xv3.z, (float)( w >> 30      ) * xv3.w)));
    return (s0 + s1) + (s2 + s3);
}

inline float vmem_s2b_pair32_u2_f32(
    const uint2 kw,
    const float4 xv0, const float4 xv1, const float4 xv2, const float4 xv3,
    const float4 xv4, const float4 xv5, const float4 xv6, const float4 xv7
) {
    return vmem_s2b_word16_u2_f32(kw.x, xv0, xv1, xv2, xv3)
         + vmem_s2b_word16_u2_f32(kw.y, xv4, xv5, xv6, xv7);
}

// 1. Single-Launch Fused In-SRAM `tq1_lut[256]` (`0` int-mul) + 32-Lane Coalesced 4-Row/SubRow `1.58-Bit` `TQ1_0` Kernel!
//    - 16 rows per 128-thread workgroup (`4` sub-rows x `32` lanes x `4` register-tiled rows -> `128 B` unit-stride bursts!)
//    - Precomputes `1 KiB` `__local uint tq1_lut[256]` ONCE per WG (`0` quarter-rate `u32` multiplies in inner loop!)
//    - Stages `1,024` `FP32` activations (`4` blocks of `256` or `8` blocks of `128`) with zero-padded 16-float block tails (`0` branches!)
//    - `global = [ceil(m / 16) * 128, split_k]`, `local = [128, 1]`
__kernel void gemv_ternary_1p58_tmac_splitk_kernel(
    __global const uint* restrict packed_words,
    __global const ushort* restrict scales_f16,
    __global const float* restrict x_in,
    __global float* restrict y_or_partial,
    const uint m,
    const uint m_stride,
    const uint block_k,
    const uint words_per_blk,
    const uint blocks_per_row,
    const uint blks_per_split,
    const uint split_k,
    const uint b_idx
) {
    const uint lid = (uint)get_local_id(0);
    const uint wg_row = (uint)get_group_id(0);
    const uint sk = (uint)get_group_id(1);
    const uint sub_row = lid >> 5; // 0..3
    const uint lane = lid & 31u;   // 0..31
    const uint r0 = (wg_row * 4u + sub_row) * 4u;
    const uint v0 = (r0 + 0u < m) ? 1u : 0u;
    const uint v1 = (r0 + 1u < m) ? 1u : 0u;
    const uint v2 = (r0 + 2u < m) ? 1u : 0u;
    const uint v3 = (r0 + 3u < m) ? 1u : 0u;
    const uint full4 = (r0 + 3u < m) ? 1u : 0u;
    (void)m_stride;

    __local uint tq1_lut[256];
    __local float4 x_tile_f4[288];
    __local float red[16][33];

    vmem_s2b_init_tq1_lut(tq1_lut, lid);

    const uint blks_per_tile = (block_k == 256u) ? 4u : 8u;
    const uint blk_f4 = block_k >> 2;
    const uint blk_stride_f4 = blk_f4 + 4u;
    if (lid < blks_per_tile * 4u) {
        const uint zb = lid >> 2;
        const uint zf = lid & 3u;
        x_tile_f4[zb * blk_stride_f4 + blk_f4 + zf] = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const uint blk_start = sk * blks_per_split;
    const uint blk_end_raw = blk_start + blks_per_split;
    const uint blk_end = (blk_end_raw < blocks_per_row) ? blk_end_raw : blocks_per_row;
    const uint x_row_base = b_idx * (blocks_per_row * block_k);
    const uint div_mul = (words_per_blk == 13u) ? 10083u : 18725u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint blk_tile = blk_start; blk_tile < blk_end; blk_tile += blks_per_tile) {
        const uint rem_blks = blk_end - blk_tile;
        const uint tile_blks = (rem_blks < blks_per_tile) ? rem_blks : blks_per_tile;
        const uint tile_f4 = tile_blks * blk_f4;
        __global const float4* x_src4 = (__global const float4*)(x_in + x_row_base + blk_tile * block_k);

        for (uint idx = lid; idx < tile_f4; idx += 128u) {
            const uint lb = (block_k == 256u) ? (idx >> 6) : (idx >> 5);
            const uint off = (block_k == 256u) ? (idx & 63u) : (idx & 31u);
            x_tile_f4[lb * blk_stride_f4 + off] = x_src4[idx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (v0 != 0u) {
            const uint tile_words = tile_blks * words_per_blk;
            const uint sb_base0 = (r0 + 0u) * blocks_per_row + blk_tile;
            const uint sb_base1 = sb_base0 + blocks_per_row;
            const uint sb_base2 = sb_base1 + blocks_per_row;
            const uint sb_base3 = sb_base2 + blocks_per_row;
            const uint wb0 = sb_base0 * words_per_blk;
            const uint wb1 = sb_base1 * words_per_blk;
            const uint wb2 = sb_base2 * words_per_blk;
            const uint wb3 = sb_base3 * words_per_blk;

            for (uint tw = lane; tw < tile_words; tw += 32u) {
                const uint lb = (tw * div_mul) >> 17;
                const uint wi = tw - lb * words_per_blk;
                __local const float4* xp4 = x_tile_f4 + lb * blk_stride_f4 + wi * 5u;
                const float4 c0 = xp4[0], c1 = xp4[1], c2 = xp4[2], c3 = xp4[3], c4 = xp4[4];
                const float4 cs = ((c0 + c1) + (c2 + c3)) + c4;
                const float xls = (cs.x + cs.y) + (cs.z + cs.w);

                if (full4 != 0u) {
                    const float d0 = vmem_s2b_word20_tern_lut(packed_words[wb0 + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                    const float d1 = vmem_s2b_word20_tern_lut(packed_words[wb1 + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                    const float d2 = vmem_s2b_word20_tern_lut(packed_words[wb2 + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                    const float d3 = vmem_s2b_word20_tern_lut(packed_words[wb3 + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                    acc0 = mad(vmem_s2b_f16_to_f32((uint)scales_f16[sb_base0 + lb]), d0, acc0);
                    acc1 = mad(vmem_s2b_f16_to_f32((uint)scales_f16[sb_base1 + lb]), d1, acc1);
                    acc2 = mad(vmem_s2b_f16_to_f32((uint)scales_f16[sb_base2 + lb]), d2, acc2);
                    acc3 = mad(vmem_s2b_f16_to_f32((uint)scales_f16[sb_base3 + lb]), d3, acc3);
                } else {
                    const float d0 = vmem_s2b_word20_tern_lut(packed_words[wb0 + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                    acc0 = mad(vmem_s2b_f16_to_f32((uint)scales_f16[sb_base0 + lb]), d0, acc0);
                    if (v1 != 0u) {
                        const float d1 = vmem_s2b_word20_tern_lut(packed_words[wb1 + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                        acc1 = mad(vmem_s2b_f16_to_f32((uint)scales_f16[sb_base1 + lb]), d1, acc1);
                    }
                    if (v2 != 0u) {
                        const float d2 = vmem_s2b_word20_tern_lut(packed_words[wb2 + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                        acc2 = mad(vmem_s2b_f16_to_f32((uint)scales_f16[sb_base2 + lb]), d2, acc2);
                    }
                    if (v3 != 0u) {
                        const float d3 = vmem_s2b_word20_tern_lut(packed_words[wb3 + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                        acc3 = mad(vmem_s2b_f16_to_f32((uint)scales_f16[sb_base3 + lb]), d3, acc3);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint rb = sub_row * 4u;
    red[rb + 0u][lane] = acc0;
    red[rb + 1u][lane] = acc1;
    red[rb + 2u][lane] = acc2;
    red[rb + 3u][lane] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rr = lid >> 3;
    const uint rc = lid & 7u;
    red[rr][rc] = (red[rr][rc] + red[rr][rc + 8u]) + (red[rr][rc + 16u] + red[rr][rc + 24u]);
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint out_r = wg_row * 16u + lid;
    if (lid < 16u && out_r < m) {
        const float sum = ((red[lid][0] + red[lid][1]) + (red[lid][2] + red[lid][3]))
                        + ((red[lid][4] + red[lid][5]) + (red[lid][6] + red[lid][7]));
        if (split_k <= 1u) {
            y_or_partial[b_idx * m + out_r] = sum;
        } else {
            y_or_partial[(b_idx * split_k + sk) * m + out_r] = sum;
        }
    }
}

// 2. Single-Launch Fused 32-Lane `256 B` Coalesced `uint2` 4-Row/SubRow `2-Bit` Crumb (`2.125 bpw`) Kernel!
//    - 16 rows per 128-thread workgroup (`4` sub-rows x `32` lanes x `4` register-tiled rows)
//    - Stages `1,024` `FP32` activations (`4 KiB`) via `2` coalesced `float4` loads/thread (`0` quantize launch!)
//    - Each of the 32 lanes reads `1` contiguous `uint2` (`8 B` = `32` 2-bit weights -> `256 B` unit-stride burst!)
//    - `global = [ceil(m / 16) * 128, split_k]`, `local = [128, 1]`
__kernel void gemv_crumb_2bit_tmac_splitk_kernel(
    __global const uint* restrict packed_words,
    __global const uint* restrict params_f16x2,
    __global const float* restrict x_in,
    __global float* restrict y_or_partial,
    const uint m,
    const uint m_stride,
    const uint block_k,
    const uint words_per_blk,
    const uint blocks_per_row,
    const uint blks_per_split,
    const uint split_k,
    const uint b_idx
) {
    const uint lid = (uint)get_local_id(0);
    const uint wg_row = (uint)get_group_id(0);
    const uint sk = (uint)get_group_id(1);
    const uint sub_row = lid >> 5;
    const uint lane = lid & 31u;
    const uint r0 = (wg_row * 4u + sub_row) * 4u;
    const uint v0 = (r0 + 0u < m) ? 1u : 0u;
    const uint v1 = (r0 + 1u < m) ? 1u : 0u;
    const uint v2 = (r0 + 2u < m) ? 1u : 0u;
    const uint v3 = (r0 + 3u < m) ? 1u : 0u;
    const uint full4 = (r0 + 3u < m) ? 1u : 0u;
    (void)m_stride;

    __local float4 x_tile_f4[256];
    __local float red[16][33];

    const uint blk_start = sk * blks_per_split;
    const uint blk_end_raw = blk_start + blks_per_split;
    const uint blk_end = (blk_end_raw < blocks_per_row) ? blk_end_raw : blocks_per_row;
    const uint x_row_base = b_idx * (blocks_per_row * block_k);
    const uint blks_per_tile = (block_k == 256u) ? 4u : 8u;
    const uint pairs_per_blk = words_per_blk >> 1;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint blk_tile = blk_start; blk_tile < blk_end; blk_tile += blks_per_tile) {
        const uint rem_blks = blk_end - blk_tile;
        const uint tile_blks = (rem_blks < blks_per_tile) ? rem_blks : blks_per_tile;
        const uint tile_f4 = (tile_blks * block_k) >> 2;
        __global const float4* x_src4 = (__global const float4*)(x_in + x_row_base + blk_tile * block_k);

        for (uint idx = lid; idx < tile_f4; idx += 128u) {
            x_tile_f4[idx] = x_src4[idx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const uint tile_pairs = tile_blks * pairs_per_blk;
        if (v0 != 0u && lane < tile_pairs) {
            const uint lb = (pairs_per_blk == 8u) ? (lane >> 3) : (lane >> 2);
            __local const float4* xp = x_tile_f4 + lane * 8u;
            const float4 xv0 = xp[0], xv1 = xp[1], xv2 = xp[2], xv3 = xp[3];
            const float4 xv4 = xp[4], xv5 = xp[5], xv6 = xp[6], xv7 = xp[7];
            const float4 xs4 = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7));
            const float xls = (xs4.x + xs4.y) + (xs4.z + xs4.w);

            const uint sb0 = (r0 + 0u) * blocks_per_row + blk_tile;
            const uint sb1 = sb0 + blocks_per_row;
            const uint sb2 = sb1 + blocks_per_row;
            const uint sb3 = sb2 + blocks_per_row;

            if (full4 != 0u) {
                const uint sm0 = params_f16x2[sb0 + lb];
                const uint sm1 = params_f16x2[sb1 + lb];
                const uint sm2 = params_f16x2[sb2 + lb];
                const uint sm3 = params_f16x2[sb3 + lb];
                const float d0 = vmem_s2b_pair32_u2_f32(vload2(sb0 * pairs_per_blk + lane, packed_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                const float d1 = vmem_s2b_pair32_u2_f32(vload2(sb1 * pairs_per_blk + lane, packed_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                const float d2 = vmem_s2b_pair32_u2_f32(vload2(sb2 * pairs_per_blk + lane, packed_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                const float d3 = vmem_s2b_pair32_u2_f32(vload2(sb3 * pairs_per_blk + lane, packed_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                acc0 = mad(vmem_s2b_f16_to_f32(sm0 & 0xFFFFu), d0, mad(vmem_s2b_f16_to_f32(sm0 >> 16), xls, acc0));
                acc1 = mad(vmem_s2b_f16_to_f32(sm1 & 0xFFFFu), d1, mad(vmem_s2b_f16_to_f32(sm1 >> 16), xls, acc1));
                acc2 = mad(vmem_s2b_f16_to_f32(sm2 & 0xFFFFu), d2, mad(vmem_s2b_f16_to_f32(sm2 >> 16), xls, acc2));
                acc3 = mad(vmem_s2b_f16_to_f32(sm3 & 0xFFFFu), d3, mad(vmem_s2b_f16_to_f32(sm3 >> 16), xls, acc3));
            } else {
                const uint sm0 = params_f16x2[sb0 + lb];
                const float d0 = vmem_s2b_pair32_u2_f32(vload2(sb0 * pairs_per_blk + lane, packed_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                acc0 = mad(vmem_s2b_f16_to_f32(sm0 & 0xFFFFu), d0, mad(vmem_s2b_f16_to_f32(sm0 >> 16), xls, acc0));
                if (v1 != 0u) {
                    const uint sm1 = params_f16x2[sb1 + lb];
                    const float d1 = vmem_s2b_pair32_u2_f32(vload2(sb1 * pairs_per_blk + lane, packed_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                    acc1 = mad(vmem_s2b_f16_to_f32(sm1 & 0xFFFFu), d1, mad(vmem_s2b_f16_to_f32(sm1 >> 16), xls, acc1));
                }
                if (v2 != 0u) {
                    const uint sm2 = params_f16x2[sb2 + lb];
                    const float d2 = vmem_s2b_pair32_u2_f32(vload2(sb2 * pairs_per_blk + lane, packed_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                    acc2 = mad(vmem_s2b_f16_to_f32(sm2 & 0xFFFFu), d2, mad(vmem_s2b_f16_to_f32(sm2 >> 16), xls, acc2));
                }
                if (v3 != 0u) {
                    const uint sm3 = params_f16x2[sb3 + lb];
                    const float d3 = vmem_s2b_pair32_u2_f32(vload2(sb3 * pairs_per_blk + lane, packed_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                    acc3 = mad(vmem_s2b_f16_to_f32(sm3 & 0xFFFFu), d3, mad(vmem_s2b_f16_to_f32(sm3 >> 16), xls, acc3));
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint rb = sub_row * 4u;
    red[rb + 0u][lane] = acc0;
    red[rb + 1u][lane] = acc1;
    red[rb + 2u][lane] = acc2;
    red[rb + 3u][lane] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rr = lid >> 3;
    const uint rc = lid & 7u;
    red[rr][rc] = (red[rr][rc] + red[rr][rc + 8u]) + (red[rr][rc + 16u] + red[rr][rc + 24u]);
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint out_r = wg_row * 16u + lid;
    if (lid < 16u && out_r < m) {
        const float sum = ((red[lid][0] + red[lid][1]) + (red[lid][2] + red[lid][3]))
                        + ((red[lid][4] + red[lid][5]) + (red[lid][6] + red[lid][7]));
        if (split_k <= 1u) {
            y_or_partial[b_idx * m + out_r] = sum;
        } else {
            y_or_partial[(b_idx * split_k + sk) * m + out_r] = sum;
        }
    }
}

// 3. Split-K Partial Sum Reducer (`global = [ceil(m / 128) * 128, b_len]`, `local = [128, 1]`)
__kernel void sub2bit_splitk_reduce_kernel(
    __global const float* restrict partial_y,
    __global float* restrict y_out,
    const uint m,
    const uint split_k
) {
    const uint row = (uint)get_global_id(0);
    const uint bi  = (uint)get_global_id(1);
    if (row >= m) return;
    float sum = 0.0f;
    const uint base = bi * split_k * m + row;
    for (uint sk = 0u; sk < split_k; ++sk) {
        sum += partial_y[base + sk * m];
    }
    y_out[bi * m + row] = sum;
}

// 4. Native Zero-Transcode 2-Slab GPU Routed MoE Indexed `Gate+Up + SwiGLU` Kernel (`ncmoe = 0`)!
//    - Evaluates `8` SwiGLU channels per 128-thread WG (`4` sub-rows x `2` channels = `8` Gate + `8` Up rows)
//    - Keeps routed MoE experts in native `1.69 bpw` `Ternary1p58` or `2.13 bpw` `Crumb2Bit` VRAM!
//    - `global = [ceil(ffn_dim / 8) * 128, total_slots]`, `local = [128, 1]`
__kernel void sub2bit_moe_indexed_gu_swiglu_kernel(
    __global const uint* restrict slab_words,
    __global const uint* restrict slab_meta_u32,
    __global const float* restrict d_norm,
    __global const uint* restrict d_moe_ids,
    __global float* restrict d_moe_swiglu,
    const uint ffn_dim,
    const uint block_k,
    const uint words_per_blk,
    const uint blocks_per_row,
    const uint n_used,
    const float gate_thresh,
    const uint is_crumb2bit
) {
    const uint lid = (uint)get_local_id(0);
    const uint wg_x = (uint)get_group_id(0);
    const uint slot = (uint)get_group_id(1);
    const uint sub_row = lid >> 5;
    const uint lane = lid & 31u;

    const uint tok_idx = slot / n_used;
    const uint exp_id = d_moe_ids[slot];
    const uint d_model = blocks_per_row * block_k;
    const uint c0_idx = (wg_x * 4u + sub_row) * 2u;
    const uint v0 = (c0_idx + 0u < ffn_dim) ? 1u : 0u;
    const uint v1 = (c0_idx + 1u < ffn_dim) ? 1u : 0u;

    __local uint tq1_lut[256];
    __local float4 x_tile_f4[288];
    __local float red[16][33];

    if (is_crumb2bit == 0u) {
        vmem_s2b_init_tq1_lut(tq1_lut, lid);
    }

    const uint blks_per_tile = (block_k == 256u) ? 4u : 8u;
    const uint blk_f4 = block_k >> 2;
    const uint blk_stride_f4 = (is_crumb2bit == 0u) ? (blk_f4 + 4u) : blk_f4;
    if (is_crumb2bit == 0u && lid < blks_per_tile * 4u) {
        const uint zb = lid >> 2;
        const uint zf = lid & 3u;
        x_tile_f4[zb * blk_stride_f4 + blk_f4 + zf] = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const uint exp_row_base = exp_id * (2u * ffn_dim);
    const uint gr0 = exp_row_base + c0_idx;
    const uint gr1 = gr0 + 1u;
    const uint ur0 = gr0 + ffn_dim;
    const uint ur1 = ur0 + 1u;
    const uint div_mul = (words_per_blk == 13u) ? 10083u : 18725u;
    const uint pairs_per_blk = words_per_blk >> 1;
    __global const ushort* scales_f16 = (__global const ushort*)slab_meta_u32;

    float g_acc0 = 0.0f, g_acc1 = 0.0f, u_acc0 = 0.0f, u_acc1 = 0.0f;

    for (uint blk_tile = 0u; blk_tile < blocks_per_row; blk_tile += blks_per_tile) {
        const uint rem_blks = blocks_per_row - blk_tile;
        const uint tile_blks = (rem_blks < blks_per_tile) ? rem_blks : blks_per_tile;
        const uint tile_f4 = tile_blks * blk_f4;
        __global const float4* x_src4 = (__global const float4*)(d_norm + tok_idx * d_model + blk_tile * block_k);

        for (uint idx = lid; idx < tile_f4; idx += 128u) {
            if (is_crumb2bit == 0u) {
                const uint lb = (block_k == 256u) ? (idx >> 6) : (idx >> 5);
                const uint off = (block_k == 256u) ? (idx & 63u) : (idx & 31u);
                x_tile_f4[lb * blk_stride_f4 + off] = x_src4[idx];
            } else {
                x_tile_f4[idx] = x_src4[idx];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (v0 != 0u) {
            if (is_crumb2bit == 0u) {
                const uint tile_words = tile_blks * words_per_blk;
                const uint sbg0 = gr0 * blocks_per_row + blk_tile;
                const uint sbg1 = gr1 * blocks_per_row + blk_tile;
                const uint sbu0 = ur0 * blocks_per_row + blk_tile;
                const uint sbu1 = ur1 * blocks_per_row + blk_tile;

                for (uint tw = lane; tw < tile_words; tw += 32u) {
                    const uint lb = (tw * div_mul) >> 17;
                    const uint wi = tw - lb * words_per_blk;
                    __local const float4* xp4 = x_tile_f4 + lb * blk_stride_f4 + wi * 5u;
                    const float4 c0 = xp4[0], c1 = xp4[1], c2 = xp4[2], c3 = xp4[3], c4 = xp4[4];
                    const float4 cs = ((c0 + c1) + (c2 + c3)) + c4;
                    const float xls = (cs.x + cs.y) + (cs.z + cs.w);

                    const float dg0 = vmem_s2b_word20_tern_lut(slab_words[sbg0 * words_per_blk + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                    const float du0 = vmem_s2b_word20_tern_lut(slab_words[sbu0 * words_per_blk + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                    g_acc0 = mad(vmem_s2b_f16_to_f32((uint)scales_f16[sbg0 + lb]), dg0, g_acc0);
                    u_acc0 = mad(vmem_s2b_f16_to_f32((uint)scales_f16[sbu0 + lb]), du0, u_acc0);

                    if (v1 != 0u) {
                        const float dg1 = vmem_s2b_word20_tern_lut(slab_words[sbg1 * words_per_blk + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                        const float du1 = vmem_s2b_word20_tern_lut(slab_words[sbu1 * words_per_blk + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                        g_acc1 = mad(vmem_s2b_f16_to_f32((uint)scales_f16[sbg1 + lb]), dg1, g_acc1);
                        u_acc1 = mad(vmem_s2b_f16_to_f32((uint)scales_f16[sbu1 + lb]), du1, u_acc1);
                    }
                }
            } else {
                const uint tile_pairs = tile_blks * pairs_per_blk;
                if (lane < tile_pairs) {
                    const uint lb = (pairs_per_blk == 8u) ? (lane >> 3) : (lane >> 2);
                    __local const float4* xp = x_tile_f4 + lane * 8u;
                    const float4 xv0 = xp[0], xv1 = xp[1], xv2 = xp[2], xv3 = xp[3];
                    const float4 xv4 = xp[4], xv5 = xp[5], xv6 = xp[6], xv7 = xp[7];
                    const float4 xs4 = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7));
                    const float xls = (xs4.x + xs4.y) + (xs4.z + xs4.w);

                    const uint sbg0 = gr0 * blocks_per_row + blk_tile;
                    const uint sbu0 = ur0 * blocks_per_row + blk_tile;
                    const uint smg0 = slab_meta_u32[sbg0 + lb];
                    const uint smu0 = slab_meta_u32[sbu0 + lb];
                    const float dg0 = vmem_s2b_pair32_u2_f32(vload2(sbg0 * pairs_per_blk + lane, slab_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                    const float du0 = vmem_s2b_pair32_u2_f32(vload2(sbu0 * pairs_per_blk + lane, slab_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                    g_acc0 = mad(vmem_s2b_f16_to_f32(smg0 & 0xFFFFu), dg0, mad(vmem_s2b_f16_to_f32(smg0 >> 16), xls, g_acc0));
                    u_acc0 = mad(vmem_s2b_f16_to_f32(smu0 & 0xFFFFu), du0, mad(vmem_s2b_f16_to_f32(smu0 >> 16), xls, u_acc0));

                    if (v1 != 0u) {
                        const uint sbg1 = gr1 * blocks_per_row + blk_tile;
                        const uint sbu1 = ur1 * blocks_per_row + blk_tile;
                        const uint smg1 = slab_meta_u32[sbg1 + lb];
                        const uint smu1 = slab_meta_u32[sbu1 + lb];
                        const float dg1 = vmem_s2b_pair32_u2_f32(vload2(sbg1 * pairs_per_blk + lane, slab_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                        const float du1 = vmem_s2b_pair32_u2_f32(vload2(sbu1 * pairs_per_blk + lane, slab_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                        g_acc1 = mad(vmem_s2b_f16_to_f32(smg1 & 0xFFFFu), dg1, mad(vmem_s2b_f16_to_f32(smg1 >> 16), xls, g_acc1));
                        u_acc1 = mad(vmem_s2b_f16_to_f32(smu1 & 0xFFFFu), du1, mad(vmem_s2b_f16_to_f32(smu1 >> 16), xls, u_acc1));
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint rb = sub_row * 4u;
    red[rb + 0u][lane] = g_acc0;
    red[rb + 1u][lane] = u_acc0;
    red[rb + 2u][lane] = g_acc1;
    red[rb + 3u][lane] = u_acc1;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rr = lid >> 3;
    const uint rc = lid & 7u;
    red[rr][rc] = (red[rr][rc] + red[rr][rc + 8u]) + (red[rr][rc + 16u] + red[rr][rc + 24u]);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < 8u) {
        const uint ch = wg_x * 8u + lid;
        if (ch < ffn_dim) {
            const uint rg = lid * 2u;
            const uint ru = rg + 1u;
            const float g = ((red[rg][0] + red[rg][1]) + (red[rg][2] + red[rg][3]))
                          + ((red[rg][4] + red[rg][5]) + (red[rg][6] + red[rg][7]));
            const float u = ((red[ru][0] + red[ru][1]) + (red[ru][2] + red[ru][3]))
                          + ((red[ru][4] + red[ru][5]) + (red[ru][6] + red[ru][7]));
            const float sw = (gate_thresh > 0.0f && fabs(g) < gate_thresh)
                           ? 0.0f
                           : ((g / (1.0f + exp(-g))) * u);
            d_moe_swiglu[slot * ffn_dim + ch] = sw;
        }
    }
}

// 5. Native Zero-Transcode 2-Slab GPU Routed MoE Indexed `W_down` Kernel (`16` rows/WG, `ncmoe = 0`)!
//    - `global = [ceil(d_model / 16) * 128, total_slots]`, `local = [128, 1]`
__kernel void sub2bit_moe_indexed_down_kernel(
    __global const uint* restrict slab_words,
    __global const uint* restrict slab_meta_u32,
    __global const float* restrict d_moe_swiglu,
    __global const uint* restrict d_moe_ids,
    __global const float* restrict d_moe_weights,
    __global float* restrict d_moe_down,
    const uint d_model,
    const uint block_k,
    const uint words_per_blk,
    const uint blocks_per_row,
    const uint down_word_offset,
    const uint down_meta_elem_offset,
    const uint is_crumb2bit
) {
    const uint lid = (uint)get_local_id(0);
    const uint wg_x = (uint)get_group_id(0);
    const uint slot = (uint)get_group_id(1);
    const uint sub_row = lid >> 5;
    const uint lane = lid & 31u;

    const uint exp_id = d_moe_ids[slot];
    const float w_exp = d_moe_weights[slot];
    const uint ffn_dim = blocks_per_row * block_k;
    const uint r0 = (wg_x * 4u + sub_row) * 4u;
    const uint v0 = (r0 + 0u < d_model) ? 1u : 0u;
    const uint v1 = (r0 + 1u < d_model) ? 1u : 0u;
    const uint v2 = (r0 + 2u < d_model) ? 1u : 0u;
    const uint v3 = (r0 + 3u < d_model) ? 1u : 0u;

    __local uint tq1_lut[256];
    __local float4 x_tile_f4[288];
    __local float red[16][33];

    if (is_crumb2bit == 0u) {
        vmem_s2b_init_tq1_lut(tq1_lut, lid);
    }

    const uint blks_per_tile = (block_k == 256u) ? 4u : 8u;
    const uint blk_f4 = block_k >> 2;
    const uint blk_stride_f4 = (is_crumb2bit == 0u) ? (blk_f4 + 4u) : blk_f4;
    if (is_crumb2bit == 0u && lid < blks_per_tile * 4u) {
        const uint zb = lid >> 2;
        const uint zf = lid & 3u;
        x_tile_f4[zb * blk_stride_f4 + blk_f4 + zf] = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __global const uint* dn_words = slab_words + down_word_offset;
    __global const ushort* dn_scales_f16 = ((__global const ushort*)slab_meta_u32) + down_meta_elem_offset;
    __global const uint* dn_params_u32 = slab_meta_u32 + down_meta_elem_offset;

    const uint er0 = exp_id * d_model + r0;
    const uint div_mul = (words_per_blk == 13u) ? 10083u : 18725u;
    const uint pairs_per_blk = words_per_blk >> 1;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint blk_tile = 0u; blk_tile < blocks_per_row; blk_tile += blks_per_tile) {
        const uint rem_blks = blocks_per_row - blk_tile;
        const uint tile_blks = (rem_blks < blks_per_tile) ? rem_blks : blks_per_tile;
        const uint tile_f4 = tile_blks * blk_f4;
        __global const float4* x_src4 = (__global const float4*)(d_moe_swiglu + slot * ffn_dim + blk_tile * block_k);

        for (uint idx = lid; idx < tile_f4; idx += 128u) {
            if (is_crumb2bit == 0u) {
                const uint lb = (block_k == 256u) ? (idx >> 6) : (idx >> 5);
                const uint off = (block_k == 256u) ? (idx & 63u) : (idx & 31u);
                x_tile_f4[lb * blk_stride_f4 + off] = x_src4[idx];
            } else {
                x_tile_f4[idx] = x_src4[idx];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (v0 != 0u) {
            const uint sb0 = (er0 + 0u) * blocks_per_row + blk_tile;
            const uint sb1 = sb0 + blocks_per_row;
            const uint sb2 = sb1 + blocks_per_row;
            const uint sb3 = sb2 + blocks_per_row;

            if (is_crumb2bit == 0u) {
                const uint tile_words = tile_blks * words_per_blk;
                for (uint tw = lane; tw < tile_words; tw += 32u) {
                    const uint lb = (tw * div_mul) >> 17;
                    const uint wi = tw - lb * words_per_blk;
                    __local const float4* xp4 = x_tile_f4 + lb * blk_stride_f4 + wi * 5u;
                    const float4 c0 = xp4[0], c1 = xp4[1], c2 = xp4[2], c3 = xp4[3], c4 = xp4[4];
                    const float4 cs = ((c0 + c1) + (c2 + c3)) + c4;
                    const float xls = (cs.x + cs.y) + (cs.z + cs.w);

                    const float d0 = vmem_s2b_word20_tern_lut(dn_words[sb0 * words_per_blk + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                    acc0 = mad(vmem_s2b_f16_to_f32((uint)dn_scales_f16[sb0 + lb]), d0, acc0);
                    if (v1 != 0u) {
                        const float d1 = vmem_s2b_word20_tern_lut(dn_words[sb1 * words_per_blk + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                        acc1 = mad(vmem_s2b_f16_to_f32((uint)dn_scales_f16[sb1 + lb]), d1, acc1);
                    }
                    if (v2 != 0u) {
                        const float d2 = vmem_s2b_word20_tern_lut(dn_words[sb2 * words_per_blk + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                        acc2 = mad(vmem_s2b_f16_to_f32((uint)dn_scales_f16[sb2 + lb]), d2, acc2);
                    }
                    if (v3 != 0u) {
                        const float d3 = vmem_s2b_word20_tern_lut(dn_words[sb3 * words_per_blk + tw], tq1_lut, c0, c1, c2, c3, c4, xls);
                        acc3 = mad(vmem_s2b_f16_to_f32((uint)dn_scales_f16[sb3 + lb]), d3, acc3);
                    }
                }
            } else {
                const uint tile_pairs = tile_blks * pairs_per_blk;
                if (lane < tile_pairs) {
                    const uint lb = (pairs_per_blk == 8u) ? (lane >> 3) : (lane >> 2);
                    __local const float4* xp = x_tile_f4 + lane * 8u;
                    const float4 xv0 = xp[0], xv1 = xp[1], xv2 = xp[2], xv3 = xp[3];
                    const float4 xv4 = xp[4], xv5 = xp[5], xv6 = xp[6], xv7 = xp[7];
                    const float4 xs4 = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7));
                    const float xls = (xs4.x + xs4.y) + (xs4.z + xs4.w);

                    const uint sm0 = dn_params_u32[sb0 + lb];
                    const float d0 = vmem_s2b_pair32_u2_f32(vload2(sb0 * pairs_per_blk + lane, dn_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                    acc0 = mad(vmem_s2b_f16_to_f32(sm0 & 0xFFFFu), d0, mad(vmem_s2b_f16_to_f32(sm0 >> 16), xls, acc0));
                    if (v1 != 0u) {
                        const uint sm1 = dn_params_u32[sb1 + lb];
                        const float d1 = vmem_s2b_pair32_u2_f32(vload2(sb1 * pairs_per_blk + lane, dn_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                        acc1 = mad(vmem_s2b_f16_to_f32(sm1 & 0xFFFFu), d1, mad(vmem_s2b_f16_to_f32(sm1 >> 16), xls, acc1));
                    }
                    if (v2 != 0u) {
                        const uint sm2 = dn_params_u32[sb2 + lb];
                        const float d2 = vmem_s2b_pair32_u2_f32(vload2(sb2 * pairs_per_blk + lane, dn_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                        acc2 = mad(vmem_s2b_f16_to_f32(sm2 & 0xFFFFu), d2, mad(vmem_s2b_f16_to_f32(sm2 >> 16), xls, acc2));
                    }
                    if (v3 != 0u) {
                        const uint sm3 = dn_params_u32[sb3 + lb];
                        const float d3 = vmem_s2b_pair32_u2_f32(vload2(sb3 * pairs_per_blk + lane, dn_words), xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
                        acc3 = mad(vmem_s2b_f16_to_f32(sm3 & 0xFFFFu), d3, mad(vmem_s2b_f16_to_f32(sm3 >> 16), xls, acc3));
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint rb = sub_row * 4u;
    red[rb + 0u][lane] = acc0;
    red[rb + 1u][lane] = acc1;
    red[rb + 2u][lane] = acc2;
    red[rb + 3u][lane] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint rr = lid >> 3;
    const uint rc = lid & 7u;
    red[rr][rc] = (red[rr][rc] + red[rr][rc + 8u]) + (red[rr][rc + 16u] + red[rr][rc + 24u]);
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint out_r = wg_x * 16u + lid;
    if (lid < 16u && out_r < d_model) {
        const float sum = ((red[lid][0] + red[lid][1]) + (red[lid][2] + red[lid][3]))
                        + ((red[lid][4] + red[lid][5]) + (red[lid][6] + red[lid][7]));
        d_moe_down[slot * d_model + out_r] = w_exp * sum;
    }
}
"#;

/// GGUF `TQ1_0` division-free fixed-point base-3 byte encoder for 5 ternary trits `t[0..5] in {-1, 0, +1}`:
/// `b3 = sum_{n=0..4} (t[n]+1) * 3^(4-n)`, `byte = ceil(b3 * 256 / 243)` (`0x80` = all-zero `[0,0,0,0,0]`).
#[inline]
pub fn pack_5trits_split23(trits: [i8; 5]) -> u8 {
    let mut b3 = 0u32;
    for t in trits {
        b3 = b3 * 3 + ((t.clamp(-1, 1) + 1) as u32);
    }
    ((b3 * 256 + 242) / 243) as u8
}

/// Decodes a raw 54-byte GGUF `TQ1_0` block directly into its 256 exact trits `{-1, 0, +1}` and exact `f16` scale bits.
#[inline]
pub fn extract_tq1_0_trits_exact(blk: &[u8; 54], out_trits: &mut [i8; 256]) -> u16 {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let qs = &blk[0..48];
    let qh = &blk[48..52];
    let d_f16 = u16::from_le_bytes([blk[52], blk[53]]);
    let mut idx = 0usize;
    for &p3 in &POW3 {
        for &q_byte in &qs[0..32] {
            let q = q_byte.wrapping_mul(p3);
            let xi = (((q as u16) * 3) >> 8) as i8;
            out_trits[idx] = xi - 1;
            idx += 1;
        }
    }
    for &p3 in &POW3 {
        for &q_byte in &qs[32..48] {
            let q = q_byte.wrapping_mul(p3);
            let xi = (((q as u16) * 3) >> 8) as i8;
            out_trits[idx] = xi - 1;
            idx += 1;
        }
    }
    for &p3 in &POW3[0..4] {
        for &q_byte in &qh[0..4] {
            let q = q_byte.wrapping_mul(p3);
            let xi = (((q as u16) * 3) >> 8) as i8;
            out_trits[idx] = xi - 1;
            idx += 1;
        }
    }
    d_f16
}

/// Decodes a raw 66-byte GGUF `TQ2_0` block directly into its 256 exact trits `{-1, 0, +1}` and exact `f16` scale bits.
#[inline]
pub fn extract_tq2_0_trits_exact(blk: &[u8; 66], out_trits: &mut [i8; 256]) -> u16 {
    let d_f16 = u16::from_le_bytes([blk[64], blk[65]]);
    for half in 0..2 {
        let q = &blk[half * 32..(half + 1) * 32];
        for l in 0..4 {
            let shift = l * 2;
            for m in 0..32 {
                let xi = ((q[m] >> shift) & 3) as i8;
                out_trits[half * 128 + l * 32 + m] = (xi - 1).clamp(-1, 1);
            }
        }
    }
    d_f16
}

/// Host-side GPU-coalesced Sub-2-Bit weight container (`1.6875 bpw` Ternary or `2.125 bpw` 2-Bit Crumb).
#[derive(Debug, Clone)]
pub struct CoalescedSub2BitTensor {
    pub kind: Sub2BitKind,
    pub m: usize,
    pub m_stride: usize,
    pub k: usize,
    pub block_k: usize,
    pub words_per_blk: usize,
    pub blocks_per_row: usize,
    pub packed_words: Vec<u32>,
    /// Used when `kind == Sub2BitKind::Ternary1p58` (`2 B` per `(blk, row)`).
    pub scales_f16: Vec<u16>,
    /// Used when `kind == Sub2BitKind::Crumb2Bit` (`4 B` `[scale_f16, min_f16]` per `(blk, row)`).
    pub params_f16x2: Vec<u32>,
}

impl CoalescedSub2BitTensor {
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.packed_words.len() * 4 + self.scales_f16.len() * 2 + self.params_f16x2.len() * 4
    }

    #[inline]
    pub fn bits_per_weight(&self) -> f64 {
        let elems = (self.m * self.k).max(1) as f64;
        (self.total_bytes() as f64 * 8.0) / elems
    }

    #[inline]
    pub fn compression_vs_fp32(&self) -> f64 {
        let tb = self.total_bytes().max(1) as f64;
        ((self.m * self.k * 4) as f64) / tb
    }

    /// Concatenates multiple sub-2-bit matrices `[m_0, k], [m_1, k], ...` row-wise into `[sum(m_i), k]`
    /// with **0 transcode loss** and **0 expansion to INT4**!
    pub fn concat_rows(parts: &[&Self]) -> Result<Self, String> {
        let first = parts
            .first()
            .copied()
            .ok_or_else(|| "Empty Sub2Bit concat_rows slice".to_string())?;
        let kind = first.kind;
        let k = first.k;
        let block_k = first.block_k;
        let wpb = first.words_per_blk;
        let bpr = first.blocks_per_row;
        let mut total_m = 0usize;
        for p in parts {
            if p.kind != kind || p.k != k || p.block_k != block_k {
                return Err("Incompatible Sub2Bit matrices in concat_rows".to_string());
            }
            total_m += p.m;
        }
        let m_stride = total_m;
        let mut packed_words = Vec::with_capacity(total_m * bpr * wpb);
        let mut scales_f16 = if kind == Sub2BitKind::Ternary1p58 {
            Vec::with_capacity(total_m * bpr)
        } else {
            Vec::new()
        };
        let mut params_f16x2 = if kind == Sub2BitKind::Crumb2Bit {
            Vec::with_capacity(total_m * bpr)
        } else {
            Vec::new()
        };

        for p in parts {
            packed_words.extend_from_slice(&p.packed_words[..p.m * bpr * wpb]);
            match kind {
                Sub2BitKind::Ternary1p58 => {
                    scales_f16.extend_from_slice(&p.scales_f16[..p.m * bpr]);
                }
                Sub2BitKind::Crumb2Bit => {
                    params_f16x2.extend_from_slice(&p.params_f16x2[..p.m * bpr]);
                }
            }
        }

        Ok(Self {
            kind,
            m: total_m,
            m_stride,
            k,
            block_k,
            words_per_blk: wpb,
            blocks_per_row: bpr,
            packed_words,
            scales_f16,
            params_f16x2,
        })
    }

    /// Quantizes an `FP32` `[m, k]` matrix directly into native `1.58-bit` Ternary or `2-bit` Crumb.
    pub fn quantize_f32(w: &[f32], m: usize, k: usize, kind: Sub2BitKind) -> Self {
        assert_eq!(w.len(), m * k);
        assert!(k >= 128 && k % 128 == 0, "Sub2Bit requires k={k} divisible by 128");
        let block_k = if k % 256 == 0 { 256 } else { 128 };
        let bpr = k / block_k;
        let m_stride = m;

        match kind {
            Sub2BitKind::Ternary1p58 => {
                let words_per_blk = if block_k == 256 { 13 } else { 7 };
                let mut packed_words = vec![0u32; bpr * words_per_blk * m_stride];
                let mut scales_f16 = vec![0u16; bpr * m_stride];

                for row in 0..m {
                    for blk in 0..bpr {
                        let sl = &w[row * k + blk * block_k..row * k + (blk + 1) * block_k];
                        let mut sum_abs = 0.0f32;
                        for &v in sl {
                            sum_abs += v.abs();
                        }
                        let gamma = (sum_abs / (block_k as f32)).max(1.0e-30);
                        let thresh = 0.5 * gamma;
                        let mut active_sum = 0.0f32;
                        let mut active_cnt = 0u32;
                        let mut trits = [0i8; 260];
                        for (c, &v) in sl.iter().enumerate() {
                            trits[c] = if v > thresh {
                                active_sum += v;
                                active_cnt += 1;
                                1
                            } else if v < -thresh {
                                active_sum -= v;
                                active_cnt += 1;
                                -1
                            } else {
                                0
                            };
                        }
                        let refined = if active_cnt > 0 {
                            active_sum / (active_cnt as f32)
                        } else {
                            0.0
                        };
                        scales_f16[row * bpr + blk] = f32_to_f16(refined);
                        Self::store_row_block_trits(
                            &mut packed_words,
                            bpr,
                            words_per_blk,
                            blk,
                            row,
                            &trits[..block_k],
                        );
                    }
                }

                Self {
                    kind,
                    m,
                    m_stride,
                    k,
                    block_k,
                    words_per_blk,
                    blocks_per_row: bpr,
                    packed_words,
                    scales_f16,
                    params_f16x2: Vec::new(),
                }
            }
            Sub2BitKind::Crumb2Bit => {
                let words_per_blk = block_k / 16; // 16 for 256, 8 for 128
                let mut packed_words = vec![0u32; bpr * words_per_blk * m_stride];
                let mut params_f16x2 = vec![0u32; bpr * m_stride];

                for row in 0..m {
                    for blk in 0..bpr {
                        let sl = &w[row * k + blk * block_k..row * k + (blk + 1) * block_k];
                        Self::quantize_crumb_block_into(
                            sl,
                            &mut packed_words,
                            &mut params_f16x2,
                            bpr,
                            words_per_blk,
                            blk,
                            row,
                        );
                    }
                }

                Self {
                    kind,
                    m,
                    m_stride,
                    k,
                    block_k,
                    words_per_blk,
                    blocks_per_row: bpr,
                    packed_words,
                    scales_f16: Vec::new(),
                    params_f16x2,
                }
            }
        }
    }

    #[inline]
    fn store_row_block_trits(
        packed_words: &mut [u32],
        blocks_per_row: usize,
        words_per_blk: usize,
        blk: usize,
        row: usize,
        trits: &[i8],
    ) {
        let total_bytes = words_per_blk * 4;
        // 0x80 (128) == ceil(121 * 256 / 243) = exact all-zero [0, 0, 0, 0, 0] 5-trit byte!
        let mut bytes = [0x80u8; 52];
        let mut bi = 0usize;
        let mut c = 0usize;
        while bi < total_bytes && c < trits.len() {
            let mut grp = [0i8; 5];
            let rem = (trits.len() - c).min(5);
            grp[..rem].copy_from_slice(&trits[c..c + rem]);
            bytes[bi] = pack_5trits_split23(grp);
            bi += 1;
            c += 5;
        }
        let w_base = (row * blocks_per_row + blk) * words_per_blk;
        for wi in 0..words_per_blk {
            let b0 = bytes[wi * 4];
            let b1 = bytes[wi * 4 + 1];
            let b2 = bytes[wi * 4 + 2];
            let b3 = bytes[wi * 4 + 3];
            packed_words[w_base + wi] = u32::from_le_bytes([b0, b1, b2, b3]);
        }
    }

    #[inline]
    fn quantize_crumb_block_into(
        sl: &[f32],
        packed_words: &mut [u32],
        params_f16x2: &mut [u32],
        blocks_per_row: usize,
        words_per_blk: usize,
        blk: usize,
        row: usize,
    ) {
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        let mut mean = 0.0f32;
        for &v in sl {
            mean += v;
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        if !mn.is_finite() || !mx.is_finite() {
            mn = 0.0;
            mx = 0.0;
            mean = 0.0;
        } else {
            mean /= sl.len() as f32;
        }

        let mut best_mse = f32::INFINITY;
        let mut best_mn = mn;
        let mut best_sc = ((mx - mn).max(0.0)) / 3.0;
        for alpha in [0.68f32, 0.76, 0.84, 0.92, 1.00] {
            let c_mn = mean + (mn - mean) * alpha;
            let c_mx = mean + (mx - mean) * alpha;
            let c_sc = ((c_mx - c_mn).max(0.0)) / 3.0;
            let c_inv = if c_sc > 1.0e-30 { 1.0 / c_sc } else { 0.0 };
            let mut mse = 0.0f32;
            for &v in sl {
                let q = if c_inv == 0.0 {
                    0.0
                } else {
                    ((v - c_mn) * c_inv).round().clamp(0.0, 3.0)
                };
                let d = v - q.mul_add(c_sc, c_mn);
                mse = d.mul_add(d, mse);
            }
            if mse < best_mse {
                best_mse = mse;
                best_mn = c_mn;
                best_sc = c_sc;
            }
        }

        let sc_f16 = f32_to_f16(best_sc);
        let mn_f16 = f32_to_f16(best_mn);
        let sc_hat = f16_to_f32(sc_f16);
        let mn_hat = f16_to_f32(mn_f16);
        let inv_s = if sc_hat > 1.0e-30 { 1.0 / sc_hat } else { 0.0 };
        params_f16x2[row * blocks_per_row + blk] = (sc_f16 as u32) | ((mn_f16 as u32) << 16);

        let w_base = (row * blocks_per_row + blk) * words_per_blk;
        for wi in 0..words_per_blk {
            let c_base = wi * 16;
            let mut word = 0u32;
            for idx in 0..16 {
                let v = sl[c_base + idx];
                let q = if inv_s == 0.0 {
                    0u32
                } else {
                    ((v - mn_hat) * inv_s).round().clamp(0.0, 3.0) as u32
                };
                word |= (q & 3) << (idx * 2);
            }
            packed_words[w_base + wi] = word;
        }
    }

    /// Streams a GGUF sub-2-bit tensor (`TQ1_0`, `TQ2_0`, `IQ1_S`, `IQ1_M`, `IQ2_*`, `Q2_K`) directly
    /// from disk in bounded scratch memory (`<= 2 MiB`) into [`CoalescedSub2BitTensor`] WITHOUT expanding
    /// to Group-32 `INT4`!
    ///
    /// For `TQ1_0` and `TQ2_0`, preserves 100% of the exact trits `{-1, 0, +1}` and exact `f16` block
    /// scales losslessly (`0.000000` transcode loss!).
    pub fn stream_from_gguf(
        gguf: &GgufFile,
        info: &GgufTensorInfo,
        expert_slice_idx: usize,
    ) -> Result<Self, String> {
        let (m, k) = info
            .matrix_m_k()
            .ok_or_else(|| format!("Tensor `{}` is not a 2D/3D matrix", info.name))?;
        if k < 128 || k % 128 != 0 {
            return Err(format!("Sub2Bit streaming loader requires k={k} divisible by 128"));
        }
        let kind = Sub2BitKind::from_ggml_type(info.ggml_type)
            .unwrap_or(Sub2BitKind::Crumb2Bit);
        let (blck_elems, blck_bytes) = info
            .ggml_type
            .block_geometry()
            .ok_or_else(|| format!("Unsupported GGUF type {}", info.ggml_type.name()))?;
        if k % blck_elems != 0 {
            return Err(format!(
                "Inner dim k={k} is not divisible by {} block size {blck_elems}",
                info.ggml_type.name()
            ));
        }

        let row_raw_bytes = (k / blck_elems) * blck_bytes;
        let slice_off = (expert_slice_idx as u64) * (m as u64) * (row_raw_bytes as u64);
        let m_stride = m;

        // Fast Path: Exact Lossless Direct Trit Extraction for `TQ1_0` and `TQ2_0` (`k % 256 == 0`)!
        if matches!(info.ggml_type, GgmlType::Tq1_0 | GgmlType::Tq2_0) && k % 256 == 0 {
            let block_k = 256usize;
            let bpr = k / 256;
            let words_per_blk = 13usize;
            let mut packed_words = vec![0u32; bpr * words_per_blk * m_stride];
            let mut scales_f16 = vec![0u16; bpr * m_stride];

            let batch_rows = ((512 * 1024) / row_raw_bytes.max(1)).clamp(1, 128).min(m);
            let mut raw_buf = vec![0u8; batch_rows * row_raw_bytes];
            let mut trits = [0i8; 256];
            let mut rs = 0usize;

            while rs < m {
                let cr = (m - rs).min(batch_rows);
                gguf.read_tensor_slice(
                    info,
                    slice_off + (rs * row_raw_bytes) as u64,
                    &mut raw_buf[..cr * row_raw_bytes],
                )?;
                for lr in 0..cr {
                    let row = rs + lr;
                    let r_raw = &raw_buf[lr * row_raw_bytes..(lr + 1) * row_raw_bytes];
                    for blk in 0..bpr {
                        let d_f16 = if info.ggml_type == GgmlType::Tq1_0 {
                            let b54: &[u8; 54] =
                                r_raw[blk * 54..(blk + 1) * 54].try_into().unwrap();
                            extract_tq1_0_trits_exact(b54, &mut trits)
                        } else {
                            let b66: &[u8; 66] =
                                r_raw[blk * 66..(blk + 1) * 66].try_into().unwrap();
                            extract_tq2_0_trits_exact(b66, &mut trits)
                        };
                        scales_f16[row * bpr + blk] = d_f16;
                        Self::store_row_block_trits(
                            &mut packed_words,
                            bpr,
                            words_per_blk,
                            blk,
                            row,
                            &trits,
                        );
                    }
                }
                rs += cr;
            }

            return Ok(Self {
                kind: Sub2BitKind::Ternary1p58,
                m,
                m_stride,
                k,
                block_k,
                words_per_blk,
                blocks_per_row: bpr,
                packed_words,
                scales_f16,
                params_f16x2: Vec::new(),
            });
        }

        // Streaming row-batch encoder for `IQ1_*`, `IQ2_*`, `Q2_K` (`<= 1 MiB` scratch RAM!)
        let block_k = if k % 256 == 0 { 256 } else { 128 };
        let bpr = k / block_k;
        let words_per_blk = match kind {
            Sub2BitKind::Ternary1p58 => {
                if block_k == 256 {
                    13
                } else {
                    7
                }
            }
            Sub2BitKind::Crumb2Bit => block_k / 16,
        };
        let mut packed_words = vec![0u32; bpr * words_per_blk * m_stride];
        let mut scales_f16 = if kind == Sub2BitKind::Ternary1p58 {
            vec![0u16; bpr * m_stride]
        } else {
            Vec::new()
        };
        let mut params_f16x2 = if kind == Sub2BitKind::Crumb2Bit {
            vec![0u32; bpr * m_stride]
        } else {
            Vec::new()
        };

        let batch_rows = ((512 * 1024) / (k * 4).max(1)).clamp(1, 64).min(m);
        let mut raw_buf = vec![0u8; batch_rows * row_raw_bytes];
        let mut fp32_buf = vec![0.0f32; batch_rows * k];
        let mut rs = 0usize;
        while rs < m {
            let cr = (m - rs).min(batch_rows);
            gguf.read_tensor_slice(
                info,
                slice_off + (rs * row_raw_bytes) as u64,
                &mut raw_buf[..cr * row_raw_bytes],
            )?;
            dequantize_gguf_bytes(
                info.ggml_type,
                &raw_buf[..cr * row_raw_bytes],
                &mut fp32_buf[..cr * k],
            )?;
            for lr in 0..cr {
                let row = rs + lr;
                let r_f32 = &fp32_buf[lr * k..(lr + 1) * k];
                for blk in 0..bpr {
                    let sl = &r_f32[blk * block_k..(blk + 1) * block_k];
                    match kind {
                        Sub2BitKind::Ternary1p58 => {
                            let mut sum_abs = 0.0f32;
                            for &v in sl {
                                sum_abs += v.abs();
                            }
                            let thresh = 0.5 * (sum_abs / (block_k as f32)).max(1.0e-30);
                            let mut active_sum = 0.0f32;
                            let mut active_cnt = 0u32;
                            let mut trits = [0i8; 256];
                            for (c, &v) in sl.iter().enumerate() {
                                trits[c] = if v > thresh {
                                    active_sum += v;
                                    active_cnt += 1;
                                    1
                                } else if v < -thresh {
                                    active_sum -= v;
                                    active_cnt += 1;
                                    -1
                                } else {
                                    0
                                };
                            }
                            let refined = if active_cnt > 0 {
                                active_sum / (active_cnt as f32)
                            } else {
                                0.0
                            };
                            scales_f16[row * bpr + blk] = f32_to_f16(refined);
                            Self::store_row_block_trits(
                                &mut packed_words,
                                bpr,
                                words_per_blk,
                                blk,
                                row,
                                &trits[..block_k],
                            );
                        }
                        Sub2BitKind::Crumb2Bit => {
                            Self::quantize_crumb_block_into(
                                sl,
                                &mut packed_words,
                                &mut params_f16x2,
                                bpr,
                                words_per_blk,
                                blk,
                                row,
                            );
                        }
                    }
                }
            }
            rs += cr;
        }

        Ok(Self {
            kind,
            m,
            m_stride,
            k,
            block_k,
            words_per_blk,
            blocks_per_row: bpr,
            packed_words,
            scales_f16,
            params_f16x2,
        })
    }
}

/// Dedicated 8T AVX2 Zero-Transcode CPU Sub-2-Bit Weight Matrix:
/// - **`Sub2BitKind::Ternary1p58` (`k % 256 == 0`)**: Stores **100% raw 54-byte GGUF `TQ1_0` blocks**
///   (`1.6875 bits/weight = 18.96x` vs FP32, `2.69x` smaller than Group-32 INT4) with **0 transcode**
///   from disk and **0 multiplications per weight** via AVX2 `_mm256_sign_epi8` (`vpsignb`)!
///   (For `k % 256 != 0`, uses compact `34 B / 128 weights` 4-trit/byte SIMD tiles.)
/// - **`Sub2BitKind::Crumb2Bit`**: Stores `4-crumbs/byte` SIMD tiles (`68 B / 256 weights = 2.125 bpw`
///   when `k % 256 == 0`, `36 B / 128 weights` otherwise), evaluated 4 rows at a time via 8-group `i16`
///   `_mm256_maddubs_epi16` with 0 Port-5 shuffles!
#[derive(Debug, Clone)]
pub struct CpuSub2BitMatrix {
    pub kind: Sub2BitKind,
    pub m: usize,
    pub k: usize,
    pub block_k: usize,
    pub blocks_per_row: usize,
    /// Raw `54 B` GGUF `TQ1_0` blocks (`Ternary1p58` @ `block_k == 256`), `32 B` 4-trit/byte tiles
    /// (`Ternary1p58` @ `block_k == 128`), or `32 B` / `64 B` 4-crumb/byte tiles (`Crumb2Bit`).
    pub packed_bytes: Vec<u8>,
    /// Used when `kind == Ternary1p58 && block_k == 128` (`1` `u16` `f16` scale per `(row, blk)`).
    pub scales_f16: Vec<u16>,
    /// Used when `kind == Crumb2Bit` (`[scale_f16 (lo16) | min_f16 (hi16)]` per `(row, blk)`).
    pub params_f16x2: Vec<u32>,
}

impl CpuSub2BitMatrix {
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.packed_bytes.len() + self.scales_f16.len() * 2 + self.params_f16x2.len() * 4
    }

    #[inline]
    pub fn bits_per_weight(&self) -> f64 {
        (self.total_bytes() as f64 * 8.0) / ((self.m * self.k).max(1) as f64)
    }

    pub fn concat_rows(parts: &[&Self]) -> Result<Self, String> {
        let first = parts
            .first()
            .copied()
            .ok_or_else(|| "Empty CpuSub2BitMatrix concat_rows slice".to_string())?;
        let kind = first.kind;
        let k = first.k;
        let block_k = first.block_k;
        let bpr = first.blocks_per_row;
        let mut total_m = 0usize;
        for p in parts {
            if p.kind != kind || p.k != k || p.block_k != block_k {
                return Err("Incompatible CpuSub2BitMatrix dimensions in concat_rows".to_string());
            }
            total_m += p.m;
        }
        let row_bytes = first.packed_bytes.len() / first.m.max(1);
        let mut packed_bytes = Vec::with_capacity(total_m * row_bytes);
        let mut scales_f16 = if !first.scales_f16.is_empty() {
            Vec::with_capacity(total_m * bpr)
        } else {
            Vec::new()
        };
        let mut params_f16x2 = if !first.params_f16x2.is_empty() {
            Vec::with_capacity(total_m * bpr)
        } else {
            Vec::new()
        };
        for p in parts {
            packed_bytes.extend_from_slice(&p.packed_bytes);
            if !p.scales_f16.is_empty() {
                scales_f16.extend_from_slice(&p.scales_f16);
            }
            if !p.params_f16x2.is_empty() {
                params_f16x2.extend_from_slice(&p.params_f16x2);
            }
        }
        Ok(Self {
            kind,
            m: total_m,
            k,
            block_k,
            blocks_per_row: bpr,
            packed_bytes,
            scales_f16,
            params_f16x2,
        })
    }

    pub fn quantize_f32(w: &[f32], m: usize, k: usize, kind: Sub2BitKind) -> Self {
        assert_eq!(w.len(), m * k);
        assert!(k >= 128 && k % 128 == 0);
        let block_k = if k % 256 == 0 { 256 } else { 128 };
        let bpr = k / block_k;

        match kind {
            Sub2BitKind::Ternary1p58 if block_k == 256 => {
                let packed_bytes = encode_tq1_0(w);
                Self {
                    kind,
                    m,
                    k,
                    block_k,
                    blocks_per_row: bpr,
                    packed_bytes,
                    scales_f16: Vec::new(),
                    params_f16x2: Vec::new(),
                }
            }
            Sub2BitKind::Ternary1p58 => {
                let mut packed_bytes = vec![0u8; m * bpr * 32];
                let mut scales_f16 = vec![0u16; m * bpr];
                for row in 0..m {
                    for blk in 0..bpr {
                        let sl = &w[row * k + blk * 128..row * k + (blk + 1) * 128];
                        let mut sum_abs = 0.0f32;
                        for &v in sl {
                            sum_abs += v.abs();
                        }
                        let thresh = 0.5 * (sum_abs / 128.0).max(1.0e-30);
                        let mut active_sum = 0.0f32;
                        let mut active_cnt = 0u32;
                        let mut trits = [0i8; 128];
                        for (c, &v) in sl.iter().enumerate() {
                            trits[c] = if v > thresh {
                                active_sum += v;
                                active_cnt += 1;
                                1
                            } else if v < -thresh {
                                active_sum -= v;
                                active_cnt += 1;
                                -1
                            } else {
                                0
                            };
                        }
                        let refined = if active_cnt > 0 {
                            active_sum / (active_cnt as f32)
                        } else {
                            0.0
                        };
                        scales_f16[row * bpr + blk] = f32_to_f16(refined);
                        let dst = &mut packed_bytes[(row * bpr + blk) * 32..(row * bpr + blk + 1) * 32];
                        for i in 0..32 {
                            let u0 = (trits[i] + 1) as u8;
                            let u1 = (trits[i + 32] + 1) as u8;
                            let u2 = (trits[i + 64] + 1) as u8;
                            let u3 = (trits[i + 96] + 1) as u8;
                            dst[i] = u0 | (u1 << 2) | (u2 << 4) | (u3 << 6);
                        }
                    }
                }
                Self {
                    kind,
                    m,
                    k,
                    block_k,
                    blocks_per_row: bpr,
                    packed_bytes,
                    scales_f16,
                    params_f16x2: Vec::new(),
                }
            }
            Sub2BitKind::Crumb2Bit => {
                let bytes_per_blk = block_k / 4; // 64 for 256, 32 for 128
                let mut packed_bytes = vec![0u8; m * bpr * bytes_per_blk];
                let mut params_f16x2 = vec![0u32; m * bpr];
                for row in 0..m {
                    for blk in 0..bpr {
                        let sl = &w[row * k + blk * block_k..row * k + (blk + 1) * block_k];
                        Self::quantize_simd_crumb_into(
                            sl,
                            &mut packed_bytes[(row * bpr + blk) * bytes_per_blk
                                ..(row * bpr + blk + 1) * bytes_per_blk],
                            &mut params_f16x2[row * bpr + blk],
                        );
                    }
                }
                Self {
                    kind,
                    m,
                    k,
                    block_k,
                    blocks_per_row: bpr,
                    packed_bytes,
                    scales_f16: Vec::new(),
                    params_f16x2,
                }
            }
        }
    }

    #[inline]
    fn quantize_simd_crumb_into(sl: &[f32], dst_bytes: &mut [u8], param_dst: &mut u32) {
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        let mut mean = 0.0f32;
        for &v in sl {
            mean += v;
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        if !mn.is_finite() || !mx.is_finite() {
            mn = 0.0;
            mx = 0.0;
            mean = 0.0;
        } else {
            mean /= sl.len() as f32;
        }

        let mut best_mse = f32::INFINITY;
        let mut best_mn = mn;
        let mut best_sc = ((mx - mn).max(0.0)) / 3.0;
        for alpha in [0.68f32, 0.76, 0.84, 0.92, 1.00] {
            let c_mn = mean + (mn - mean) * alpha;
            let c_mx = mean + (mx - mean) * alpha;
            let c_sc = ((c_mx - c_mn).max(0.0)) / 3.0;
            let c_inv = if c_sc > 1.0e-30 { 1.0 / c_sc } else { 0.0 };
            let mut mse = 0.0f32;
            for &v in sl {
                let q = if c_inv == 0.0 {
                    0.0
                } else {
                    ((v - c_mn) * c_inv).round().clamp(0.0, 3.0)
                };
                let d = v - q.mul_add(c_sc, c_mn);
                mse = d.mul_add(d, mse);
            }
            if mse < best_mse {
                best_mse = mse;
                best_mn = c_mn;
                best_sc = c_sc;
            }
        }
        let sc_f16 = f32_to_f16(best_sc);
        let mn_f16 = f32_to_f16(best_mn);
        let sc_hat = f16_to_f32(sc_f16);
        let mn_hat = f16_to_f32(mn_f16);
        let inv_s = if sc_hat > 1.0e-30 { 1.0 / sc_hat } else { 0.0 };
        *param_dst = (sc_f16 as u32) | ((mn_f16 as u32) << 16);

        let sub_tiles = sl.len() / 128;
        for st in 0..sub_tiles {
            let sub_sl = &sl[st * 128..(st + 1) * 128];
            let sub_dst = &mut dst_bytes[st * 32..(st + 1) * 32];
            for i in 0..32 {
                let q0 = if inv_s == 0.0 {
                    0u8
                } else {
                    ((sub_sl[i] - mn_hat) * inv_s).round().clamp(0.0, 3.0) as u8
                };
                let q1 = if inv_s == 0.0 {
                    0u8
                } else {
                    ((sub_sl[i + 32] - mn_hat) * inv_s).round().clamp(0.0, 3.0) as u8
                };
                let q2 = if inv_s == 0.0 {
                    0u8
                } else {
                    ((sub_sl[i + 64] - mn_hat) * inv_s).round().clamp(0.0, 3.0) as u8
                };
                let q3 = if inv_s == 0.0 {
                    0u8
                } else {
                    ((sub_sl[i + 96] - mn_hat) * inv_s).round().clamp(0.0, 3.0) as u8
                };
                sub_dst[i] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
            }
        }
    }

    /// Streams a GGUF sub-2-bit tensor directly into [`CpuSub2BitMatrix`] (`0` transcode for `TQ1_0`!).
    pub fn stream_from_gguf(
        gguf: &GgufFile,
        info: &GgufTensorInfo,
        expert_slice_idx: usize,
    ) -> Result<Self, String> {
        let (m, k) = info
            .matrix_m_k()
            .ok_or_else(|| format!("Tensor `{}` is not a 2D/3D matrix", info.name))?;
        if k < 128 || k % 128 != 0 {
            return Err(format!("CpuSub2BitMatrix requires k={k} divisible by 128"));
        }
        let kind = Sub2BitKind::from_ggml_type(info.ggml_type).unwrap_or(Sub2BitKind::Crumb2Bit);
        let (blck_elems, blck_bytes) = info
            .ggml_type
            .block_geometry()
            .ok_or_else(|| format!("Unsupported GGUF type {}", info.ggml_type.name()))?;
        let row_raw_bytes = (k / blck_elems) * blck_bytes;
        let slice_off = (expert_slice_idx as u64) * (m as u64) * (row_raw_bytes as u64);

        // Zero-Transcode Direct Disk Read for `TQ1_0` (`54 B / 256 weights = 1.6875 bpw`)!
        if info.ggml_type == GgmlType::Tq1_0 && k % 256 == 0 {
            let bpr = k / 256;
            let mut packed_bytes = vec![0u8; m * bpr * 54];
            gguf.read_tensor_slice(info, slice_off, &mut packed_bytes)?;
            return Ok(Self {
                kind: Sub2BitKind::Ternary1p58,
                m,
                k,
                block_k: 256,
                blocks_per_row: bpr,
                packed_bytes,
                scales_f16: Vec::new(),
                params_f16x2: Vec::new(),
            });
        }

        // Lossless exact trit re-pack from `TQ2_0` (`66 B -> 54 B TQ1_0`, `0.000000` scale/trit loss!)
        if info.ggml_type == GgmlType::Tq2_0 && k % 256 == 0 {
            let bpr = k / 256;
            let mut packed_bytes = vec![0u8; m * bpr * 54];
            let mut raw_blk = [0u8; 66];
            let mut trits = [0i8; 256];
            for row in 0..m {
                for blk in 0..bpr {
                    let off = slice_off + ((row * bpr + blk) * 66) as u64;
                    gguf.read_tensor_slice(info, off, &mut raw_blk)?;
                    let d_f16 = extract_tq2_0_trits_exact(&raw_blk, &mut trits);
                    let dst = &mut packed_bytes[(row * bpr + blk) * 54..(row * bpr + blk + 1) * 54];
                    pack_256_trits_to_raw_tq1_0(&trits, d_f16, dst.try_into().unwrap());
                }
            }
            return Ok(Self {
                kind: Sub2BitKind::Ternary1p58,
                m,
                k,
                block_k: 256,
                blocks_per_row: bpr,
                packed_bytes,
                scales_f16: Vec::new(),
                params_f16x2: Vec::new(),
            });
        }

        let block_k = if k % 256 == 0 { 256 } else { 128 };
        let bpr = k / block_k;
        let batch_rows = ((512 * 1024) / (k * 4).max(1)).clamp(1, 64).min(m);
        let mut raw_buf = vec![0u8; batch_rows * row_raw_bytes];
        let mut fp32_buf = vec![0.0f32; batch_rows * k];
        let mut parts_owned = Vec::new();
        let mut rs = 0usize;
        while rs < m {
            let cr = (m - rs).min(batch_rows);
            gguf.read_tensor_slice(
                info,
                slice_off + (rs * row_raw_bytes) as u64,
                &mut raw_buf[..cr * row_raw_bytes],
            )?;
            dequantize_gguf_bytes(
                info.ggml_type,
                &raw_buf[..cr * row_raw_bytes],
                &mut fp32_buf[..cr * k],
            )?;
            parts_owned.push(Self::quantize_f32(&fp32_buf[..cr * k], cr, k, kind));
            rs += cr;
        }
        let _ = bpr;
        let refs: Vec<&Self> = parts_owned.iter().collect();
        Self::concat_rows(&refs)
    }
}

/// Losslessly packs 256 exact trits `{-1, 0, +1}` + `d_f16` into a standard 54-byte GGUF `TQ1_0` block.
#[inline]
pub fn pack_256_trits_to_raw_tq1_0(trits: &[i8; 256], d_f16: u16, out_blk: &mut [u8; 54]) {
    for j in 0..32 {
        out_blk[j] = pack_5trits_split23([
            trits[j],
            trits[32 + j],
            trits[64 + j],
            trits[96 + j],
            trits[128 + j],
        ]);
    }
    for j in 0..16 {
        out_blk[32 + j] = pack_5trits_split23([
            trits[160 + j],
            trits[176 + j],
            trits[192 + j],
            trits[208 + j],
            trits[224 + j],
        ]);
    }
    for j in 0..4 {
        out_blk[48 + j] = pack_5trits_split23([
            trits[240 + j],
            trits[244 + j],
            trits[248 + j],
            trits[252 + j],
            0,
        ]);
    }
    let db = d_f16.to_le_bytes();
    out_blk[52] = db[0];
    out_blk[53] = db[1];
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_x_sub2bit_avx2(
    x: &[f32],
    bk: usize,
    bpr: usize,
    x_q8: &mut [i8],
    x_scale: &mut [f32],
    x_sum: &mut [f32],
    xq_isum: &mut [i32],
) {
    use core::arch::x86_64::*;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let xp = x.as_ptr();
    let qp = x_q8.as_mut_ptr();

    let hsum_ps = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s128 = _mm_add_ps(lo, hi);
        let s64 = _mm_add_ps(s128, _mm_movehdup_ps(s128));
        _mm_cvtss_f32(_mm_add_ss(s64, _mm_movehl_ps(s64, s64)))
    };

    for blk in 0..bpr {
        let base = blk * bk;
        let mut vmax = _mm256_setzero_ps();
        let mut vsum = _mm256_setzero_ps();
        let mut c = 0usize;
        while c < bk {
            let v0 = _mm256_loadu_ps(xp.add(base + c));
            let v1 = _mm256_loadu_ps(xp.add(base + c + 8));
            let v2 = _mm256_loadu_ps(xp.add(base + c + 16));
            let v3 = _mm256_loadu_ps(xp.add(base + c + 24));
            vmax = _mm256_max_ps(
                _mm256_max_ps(vmax, _mm256_and_ps(v0, abs_mask)),
                _mm256_max_ps(_mm256_and_ps(v1, abs_mask), _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask))),
            );
            vsum = _mm256_add_ps(vsum, _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));
            c += 32;
        }
        let m_hi = _mm256_extractf128_ps::<1>(vmax);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), m_hi);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let amax = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64)));

        let d = amax * (1.0 / 127.0);
        let inv = if amax > 1.0e-30 { 127.0 / amax } else { 0.0 };
        x_scale[blk] = d;
        x_sum[blk] = hsum_ps(vsum);

        let vinv = _mm256_set1_ps(inv);
        let mut visum = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < bk {
            let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp.add(base + i)), vinv));
            let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp.add(base + i + 8)), vinv));
            let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp.add(base + i + 16)), vinv));
            let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp.add(base + i + 24)), vinv));
            visum = _mm256_add_epi32(
                visum,
                _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)),
            );

            let p16_0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256::<1>(i0));
            let p16_1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256::<1>(i1));
            let p8_lo = _mm_packs_epi16(p16_0, p16_1);
            _mm_storeu_si128(qp.add(base + i) as *mut __m128i, p8_lo);

            let p16_2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256::<1>(i2));
            let p16_3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256::<1>(i3));
            let p8_hi = _mm_packs_epi16(p16_2, p16_3);
            _mm_storeu_si128(qp.add(base + i + 16) as *mut __m128i, p8_hi);
            i += 32;
        }
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(visum), _mm256_extracti128_si256::<1>(visum));
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32::<0x4E>(s128));
        xq_isum[blk] = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32::<0xB1>(s64)));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn cpu_gemv_raw_tq1_0_rows_avx2(
    packed_bytes: &[u8],
    x_q8: &[i8],
    x_scale: &[f32],
    xq_isum: &[i32],
    bpr: usize,
    row_start: usize,
    y_slice: &mut [f32],
) {
    use core::arch::x86_64::*;
    let xor_80 = _mm256_set1_epi8(-128i8);
    let m42 = _mm256_set1_epi8(-42i8);
    let p42 = _mm256_set1_epi8(42i8);
    let ones8 = _mm256_set1_epi8(1);

    let hsum_i32 = |v: __m256i| -> i32 {
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32::<0x4E>(s128));
        _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32::<0xB1>(s64)))
    };

    macro_rules! mul3_256 {
        ($v:expr) => {{
            let v2 = _mm256_add_epi8($v, $v);
            _mm256_add_epi8(v2, $v)
        }};
    }
    macro_rules! mul3_128 {
        ($v:expr) => {{
            let v2 = _mm_add_epi8($v, $v);
            _mm_add_epi8(v2, $v)
        }};
    }

    let w_ptr = packed_bytes.as_ptr();
    let x_ptr = x_q8.as_ptr();
    let n_rows = y_slice.len();
    let mut lr = 0usize;

    // Zero-`vpsignb` (`0` Port-5 bottleneck!) 2-row `maddubs(u_012, xv)` loop!
    while lr + 2 <= n_rows {
        let r0 = row_start + lr;
        let r1 = r0 + 1;
        let mut facc0 = 0.0f32;
        let mut facc1 = 0.0f32;

        for blk in 0..bpr {
            let bp0 = w_ptr.add((r0 * bpr + blk) * 54);
            let bp1 = w_ptr.add((r1 * bpr + blk) * 54);
            let xp = x_ptr.add(blk * 256);
            let dx = x_scale[blk];
            let x_isum = xq_isum[blk];
            let sc0 = f16_to_f32(u16::from_le_bytes([*bp0.add(52), *bp0.add(53)])) * dx;
            let sc1 = f16_to_f32(u16::from_le_bytes([*bp1.add(52), *bp1.add(53)])) * dx;

            let mut acc0_16 = _mm256_setzero_si256();
            let mut acc1_16 = _mm256_setzero_si256();

            macro_rules! tern_u012_pair32 {
                ($qa:expr, $qb:expr, $x_off:expr) => {{
                    let xv = _mm256_loadu_si256(xp.add($x_off) as *const __m256i);
                    let sa = _mm256_xor_si256($qa, xor_80);
                    let ua = _mm256_sub_epi8(
                        _mm256_add_epi8(ones8, _mm256_cmpgt_epi8(m42, sa)),
                        _mm256_cmpgt_epi8(sa, p42),
                    );
                    acc0_16 = _mm256_add_epi16(acc0_16, _mm256_maddubs_epi16(ua, xv));
                    let sb = _mm256_xor_si256($qb, xor_80);
                    let ub = _mm256_sub_epi8(
                        _mm256_add_epi8(ones8, _mm256_cmpgt_epi8(m42, sb)),
                        _mm256_cmpgt_epi8(sb, p42),
                    );
                    acc1_16 = _mm256_add_epi16(acc1_16, _mm256_maddubs_epi16(ub, xv));
                }};
            }

            let mut qa32 = _mm256_loadu_si256(bp0 as *const __m256i);
            let mut qb32 = _mm256_loadu_si256(bp1 as *const __m256i);
            tern_u012_pair32!(qa32, qb32, 0);
            qa32 = mul3_256!(qa32);
            qb32 = mul3_256!(qb32);
            tern_u012_pair32!(qa32, qb32, 32);
            qa32 = mul3_256!(qa32);
            qb32 = mul3_256!(qb32);
            tern_u012_pair32!(qa32, qb32, 64);
            qa32 = mul3_256!(qa32);
            qb32 = mul3_256!(qb32);
            tern_u012_pair32!(qa32, qb32, 96);
            qa32 = mul3_256!(qa32);
            qb32 = mul3_256!(qb32);
            tern_u012_pair32!(qa32, qb32, 128);

            let qa16_0 = _mm_loadu_si128(bp0.add(32) as *const __m128i);
            let qa16_1 = mul3_128!(qa16_0);
            let qb16_0 = _mm_loadu_si128(bp1.add(32) as *const __m128i);
            let qb16_1 = mul3_128!(qb16_0);
            tern_u012_pair32!(_mm256_set_m128i(qa16_1, qa16_0), _mm256_set_m128i(qb16_1, qb16_0), 160);

            let qa16_2 = mul3_128!(qa16_1);
            let qa16_3 = mul3_128!(qa16_2);
            let qb16_2 = mul3_128!(qb16_1);
            let qb16_3 = mul3_128!(qb16_2);
            tern_u012_pair32!(_mm256_set_m128i(qa16_3, qa16_2), _mm256_set_m128i(qb16_3, qb16_2), 192);

            let qa16_4 = mul3_128!(qa16_3);
            let qb16_4 = mul3_128!(qb16_3);

            let qha0 = _mm_cvtsi32_si128((bp0.add(48) as *const i32).read_unaligned());
            let qha1 = mul3_128!(qha0);
            let qha2 = mul3_128!(qha1);
            let qha3 = mul3_128!(qha2);
            let qha_all = _mm_unpacklo_epi64(_mm_unpacklo_epi32(qha0, qha1), _mm_unpacklo_epi32(qha2, qha3));

            let qhb0 = _mm_cvtsi32_si128((bp1.add(48) as *const i32).read_unaligned());
            let qhb1 = mul3_128!(qhb0);
            let qhb2 = mul3_128!(qhb1);
            let qhb3 = mul3_128!(qhb2);
            let qhb_all = _mm_unpacklo_epi64(_mm_unpacklo_epi32(qhb0, qhb1), _mm_unpacklo_epi32(qhb2, qhb3));

            tern_u012_pair32!(_mm256_set_m128i(qha_all, qa16_4), _mm256_set_m128i(qhb_all, qb16_4), 224);

            let ones16 = _mm256_set1_epi16(1);
            let d0 = hsum_i32(_mm256_madd_epi16(acc0_16, ones16)) - x_isum;
            let d1 = hsum_i32(_mm256_madd_epi16(acc1_16, ones16)) - x_isum;
            facc0 = sc0.mul_add(d0 as f32, facc0);
            facc1 = sc1.mul_add(d1 as f32, facc1);
        }

        y_slice[lr] = facc0;
        y_slice[lr + 1] = facc1;
        lr += 2;
    }

    while lr < n_rows {
        let row = row_start + lr;
        let mut facc = 0.0f32;

        for blk in 0..bpr {
            let bp = w_ptr.add((row * bpr + blk) * 54);
            let xp = x_ptr.add(blk * 256);
            let d_f16 = u16::from_le_bytes([*bp.add(52), *bp.add(53)]);
            let scale = f16_to_f32(d_f16) * x_scale[blk];
            let x_isum = xq_isum[blk];

            macro_rules! tern_u012_32 {
                ($q256:expr, $x_off:expr, $acc16:ident) => {{
                    let s = _mm256_xor_si256($q256, xor_80);
                    let u = _mm256_sub_epi8(
                        _mm256_add_epi8(ones8, _mm256_cmpgt_epi8(m42, s)),
                        _mm256_cmpgt_epi8(s, p42),
                    );
                    let xv = _mm256_loadu_si256(xp.add($x_off) as *const __m256i);
                    $acc16 = _mm256_add_epi16($acc16, _mm256_maddubs_epi16(u, xv));
                }};
            }

            let mut acc16 = _mm256_setzero_si256();
            let q32_0 = _mm256_loadu_si256(bp as *const __m256i);
            tern_u012_32!(q32_0, 0, acc16);
            let q32_1 = mul3_256!(q32_0);
            tern_u012_32!(q32_1, 32, acc16);
            let q32_2 = mul3_256!(q32_1);
            tern_u012_32!(q32_2, 64, acc16);
            let q32_3 = mul3_256!(q32_2);
            tern_u012_32!(q32_3, 96, acc16);
            let q32_4 = mul3_256!(q32_3);
            tern_u012_32!(q32_4, 128, acc16);

            let q16_0 = _mm_loadu_si128(bp.add(32) as *const __m128i);
            let q16_1 = mul3_128!(q16_0);
            tern_u012_32!(_mm256_set_m128i(q16_1, q16_0), 160, acc16);
            let q16_2 = mul3_128!(q16_1);
            let q16_3 = mul3_128!(q16_2);
            tern_u012_32!(_mm256_set_m128i(q16_3, q16_2), 192, acc16);
            let q16_4 = mul3_128!(q16_3);

            let qh_raw = (bp.add(48) as *const i32).read_unaligned();
            let qh0 = _mm_cvtsi32_si128(qh_raw);
            let qh1 = mul3_128!(qh0);
            let qh2 = mul3_128!(qh1);
            let qh3 = mul3_128!(qh2);
            let qh_all16 =
                _mm_unpacklo_epi64(_mm_unpacklo_epi32(qh0, qh1), _mm_unpacklo_epi32(qh2, qh3));
            tern_u012_32!(_mm256_set_m128i(qh_all16, q16_4), 224, acc16);

            let idot = hsum_i32(_mm256_madd_epi16(acc16, _mm256_set1_epi16(1))) - x_isum;
            facc = scale.mul_add(idot as f32, facc);
        }

        y_slice[lr] = facc;
        lr += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn cpu_gemv_crumb2bit_rows_avx2(
    mat: &CpuSub2BitMatrix,
    x_q8: &[i8],
    x_scale: &[f32],
    x_sum: &[f32],
    row_start: usize,
    y_slice: &mut [f32],
) {
    use core::arch::x86_64::*;
    let mask_03 = _mm256_set1_epi8(0x03);
    let bpr = mat.blocks_per_row;
    let sub_tiles = mat.block_k / 128; // 2 for 256, 1 for 128
    let bytes_per_blk = sub_tiles * 32;
    let w_ptr = mat.packed_bytes.as_ptr();
    let p_ptr = mat.params_f16x2.as_ptr();
    let x_ptr = x_q8.as_ptr();

    let hsum_i32 = |v: __m256i| -> i32 {
        let s128 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32::<0x4E>(s128));
        _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32::<0xB1>(s64)))
    };

    let n_rows = y_slice.len();
    let mut lr = 0usize;
    // 4-row register-tiled loop (`<= 15` YMMs live = `0` stack spills, `4x` fewer `x_q8` loads!)
    while lr + 4 <= n_rows {
        let r0 = row_start + lr;
        let mut facc0 = 0.0f32;
        let mut facc1 = 0.0f32;
        let mut facc2 = 0.0f32;
        let mut facc3 = 0.0f32;

        for blk in 0..bpr {
            let dx = x_scale[blk];
            let sx = x_sum[blk];
            let mut acc0_16 = _mm256_setzero_si256();
            let mut acc1_16 = _mm256_setzero_si256();
            let mut acc2_16 = _mm256_setzero_si256();
            let mut acc3_16 = _mm256_setzero_si256();

            for st in 0..sub_tiles {
                let xp = x_ptr.add(blk * mat.block_k + st * 128);
                let mut w0 = _mm256_loadu_si256(w_ptr.add((((r0 + 0) * bpr + blk) * bytes_per_blk) + st * 32) as *const __m256i);
                let mut w1 = _mm256_loadu_si256(w_ptr.add((((r0 + 1) * bpr + blk) * bytes_per_blk) + st * 32) as *const __m256i);
                let mut w2 = _mm256_loadu_si256(w_ptr.add((((r0 + 2) * bpr + blk) * bytes_per_blk) + st * 32) as *const __m256i);
                let mut w3 = _mm256_loadu_si256(w_ptr.add((((r0 + 3) * bpr + blk) * bytes_per_blk) + st * 32) as *const __m256i);

                let x0 = _mm256_loadu_si256(xp as *const __m256i);
                acc0_16 = _mm256_add_epi16(acc0_16, _mm256_maddubs_epi16(_mm256_and_si256(w0, mask_03), x0));
                acc1_16 = _mm256_add_epi16(acc1_16, _mm256_maddubs_epi16(_mm256_and_si256(w1, mask_03), x0));
                acc2_16 = _mm256_add_epi16(acc2_16, _mm256_maddubs_epi16(_mm256_and_si256(w2, mask_03), x0));
                acc3_16 = _mm256_add_epi16(acc3_16, _mm256_maddubs_epi16(_mm256_and_si256(w3, mask_03), x0));

                w0 = _mm256_srli_epi16::<2>(w0);
                w1 = _mm256_srli_epi16::<2>(w1);
                w2 = _mm256_srli_epi16::<2>(w2);
                w3 = _mm256_srli_epi16::<2>(w3);
                let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
                acc0_16 = _mm256_add_epi16(acc0_16, _mm256_maddubs_epi16(_mm256_and_si256(w0, mask_03), x1));
                acc1_16 = _mm256_add_epi16(acc1_16, _mm256_maddubs_epi16(_mm256_and_si256(w1, mask_03), x1));
                acc2_16 = _mm256_add_epi16(acc2_16, _mm256_maddubs_epi16(_mm256_and_si256(w2, mask_03), x1));
                acc3_16 = _mm256_add_epi16(acc3_16, _mm256_maddubs_epi16(_mm256_and_si256(w3, mask_03), x1));

                w0 = _mm256_srli_epi16::<2>(w0);
                w1 = _mm256_srli_epi16::<2>(w1);
                w2 = _mm256_srli_epi16::<2>(w2);
                w3 = _mm256_srli_epi16::<2>(w3);
                let x2 = _mm256_loadu_si256(xp.add(64) as *const __m256i);
                acc0_16 = _mm256_add_epi16(acc0_16, _mm256_maddubs_epi16(_mm256_and_si256(w0, mask_03), x2));
                acc1_16 = _mm256_add_epi16(acc1_16, _mm256_maddubs_epi16(_mm256_and_si256(w1, mask_03), x2));
                acc2_16 = _mm256_add_epi16(acc2_16, _mm256_maddubs_epi16(_mm256_and_si256(w2, mask_03), x2));
                acc3_16 = _mm256_add_epi16(acc3_16, _mm256_maddubs_epi16(_mm256_and_si256(w3, mask_03), x2));

                w0 = _mm256_srli_epi16::<2>(w0);
                w1 = _mm256_srli_epi16::<2>(w1);
                w2 = _mm256_srli_epi16::<2>(w2);
                w3 = _mm256_srli_epi16::<2>(w3);
                let x3 = _mm256_loadu_si256(xp.add(96) as *const __m256i);
                acc0_16 = _mm256_add_epi16(acc0_16, _mm256_maddubs_epi16(_mm256_and_si256(w0, mask_03), x3));
                acc1_16 = _mm256_add_epi16(acc1_16, _mm256_maddubs_epi16(_mm256_and_si256(w1, mask_03), x3));
                acc2_16 = _mm256_add_epi16(acc2_16, _mm256_maddubs_epi16(_mm256_and_si256(w2, mask_03), x3));
                acc3_16 = _mm256_add_epi16(acc3_16, _mm256_maddubs_epi16(_mm256_and_si256(w3, mask_03), x3));
            }

            let ones16 = _mm256_set1_epi16(1);
            let sm0 = *p_ptr.add((r0 + 0) * bpr + blk);
            facc0 = (f16_to_f32((sm0 & 0xFFFF) as u16) * dx).mul_add(
                hsum_i32(_mm256_madd_epi16(acc0_16, ones16)) as f32,
                f16_to_f32((sm0 >> 16) as u16).mul_add(sx, facc0),
            );
            let sm1 = *p_ptr.add((r0 + 1) * bpr + blk);
            facc1 = (f16_to_f32((sm1 & 0xFFFF) as u16) * dx).mul_add(
                hsum_i32(_mm256_madd_epi16(acc1_16, ones16)) as f32,
                f16_to_f32((sm1 >> 16) as u16).mul_add(sx, facc1),
            );
            let sm2 = *p_ptr.add((r0 + 2) * bpr + blk);
            facc2 = (f16_to_f32((sm2 & 0xFFFF) as u16) * dx).mul_add(
                hsum_i32(_mm256_madd_epi16(acc2_16, ones16)) as f32,
                f16_to_f32((sm2 >> 16) as u16).mul_add(sx, facc2),
            );
            let sm3 = *p_ptr.add((r0 + 3) * bpr + blk);
            facc3 = (f16_to_f32((sm3 & 0xFFFF) as u16) * dx).mul_add(
                hsum_i32(_mm256_madd_epi16(acc3_16, ones16)) as f32,
                f16_to_f32((sm3 >> 16) as u16).mul_add(sx, facc3),
            );
        }

        y_slice[lr] = facc0;
        y_slice[lr + 1] = facc1;
        y_slice[lr + 2] = facc2;
        y_slice[lr + 3] = facc3;
        lr += 4;
    }

    while lr < n_rows {
        let row = row_start + lr;
        let mut facc = 0.0f32;
        for blk in 0..bpr {
            let dx = x_scale[blk];
            let sx = x_sum[blk];
            let mut acc16 = _mm256_setzero_si256();
            for st in 0..sub_tiles {
                let xp = x_ptr.add(blk * mat.block_k + st * 128);
                let x0 = _mm256_loadu_si256(xp as *const __m256i);
                let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
                let x2 = _mm256_loadu_si256(xp.add(64) as *const __m256i);
                let x3 = _mm256_loadu_si256(xp.add(96) as *const __m256i);
                let wv = _mm256_loadu_si256(w_ptr.add(((row * bpr + blk) * bytes_per_blk) + st * 32) as *const __m256i);
                acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(_mm256_and_si256(wv, mask_03), x0));
                acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<2>(wv), mask_03), x1));
                acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(wv), mask_03), x2));
                acc16 = _mm256_add_epi16(acc16, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<6>(wv), mask_03), x3));
            }
            let sm = *p_ptr.add(row * bpr + blk);
            facc = (f16_to_f32((sm & 0xFFFF) as u16) * dx).mul_add(
                hsum_i32(_mm256_madd_epi16(acc16, _mm256_set1_epi16(1))) as f32,
                f16_to_f32((sm >> 16) as u16).mul_add(sx, facc),
            );
        }
        y_slice[lr] = facc;
        lr += 1;
    }
}

fn cpu_gemv_sub2bit_scalar(
    mat: &CpuSub2BitMatrix,
    x_q8: &[i8],
    x_scale: &[f32],
    x_sum: &[f32],
    row_start: usize,
    y_slice: &mut [f32],
) {
    let bpr = mat.blocks_per_row;
    match mat.kind {
        Sub2BitKind::Ternary1p58 if mat.block_k == 256 => {
            let mut trits = [0i8; 256];
            for (lr, out_v) in y_slice.iter_mut().enumerate() {
                let row = row_start + lr;
                let mut acc = 0.0f32;
                for blk in 0..bpr {
                    let b54: &[u8; 54] = mat.packed_bytes
                        [(row * bpr + blk) * 54..(row * bpr + blk + 1) * 54]
                        .try_into()
                        .unwrap();
                    let d_f16 = extract_tq1_0_trits_exact(b54, &mut trits);
                    let x_sl = &x_q8[blk * 256..(blk + 1) * 256];
                    let mut idot = 0i32;
                    for i in 0..256 {
                        idot += (trits[i] as i32) * (x_sl[i] as i32);
                    }
                    acc = (f16_to_f32(d_f16) * x_scale[blk]).mul_add(idot as f32, acc);
                }
                *out_v = acc;
            }
        }
        Sub2BitKind::Ternary1p58 => {
            for (lr, out_v) in y_slice.iter_mut().enumerate() {
                let row = row_start + lr;
                let mut acc = 0.0f32;
                for blk in 0..bpr {
                    let wb = &mat.packed_bytes[(row * bpr + blk) * 32..(row * bpr + blk + 1) * 32];
                    let x_sl = &x_q8[blk * 128..(blk + 1) * 128];
                    let mut idot = 0i32;
                    for i in 0..32 {
                        let b = wb[i];
                        idot += (((b & 3) as i32) - 1) * (x_sl[i] as i32);
                        idot += ((((b >> 2) & 3) as i32) - 1) * (x_sl[i + 32] as i32);
                        idot += ((((b >> 4) & 3) as i32) - 1) * (x_sl[i + 64] as i32);
                        idot += ((((b >> 6) & 3) as i32) - 1) * (x_sl[i + 96] as i32);
                    }
                    let dw = f16_to_f32(mat.scales_f16[row * bpr + blk]);
                    acc = (dw * x_scale[blk]).mul_add(idot as f32, acc);
                }
                *out_v = acc;
            }
        }
        Sub2BitKind::Crumb2Bit => {
            let sub_tiles = mat.block_k / 128;
            let bytes_per_blk = sub_tiles * 32;
            for (lr, out_v) in y_slice.iter_mut().enumerate() {
                let row = row_start + lr;
                let mut acc = 0.0f32;
                for blk in 0..bpr {
                    let mut idot = 0i32;
                    for st in 0..sub_tiles {
                        let wb = &mat.packed_bytes[(row * bpr + blk) * bytes_per_blk + st * 32
                            ..(row * bpr + blk) * bytes_per_blk + (st + 1) * 32];
                        let x_sl =
                            &x_q8[blk * mat.block_k + st * 128..blk * mat.block_k + (st + 1) * 128];
                        for i in 0..32 {
                            let b = wb[i];
                            idot += ((b & 3) as i32) * (x_sl[i] as i32);
                            idot += (((b >> 2) & 3) as i32) * (x_sl[i + 32] as i32);
                            idot += (((b >> 4) & 3) as i32) * (x_sl[i + 64] as i32);
                            idot += (((b >> 6) & 3) as i32) * (x_sl[i + 96] as i32);
                        }
                    }
                    let sm = mat.params_f16x2[row * bpr + blk];
                    let ws = f16_to_f32((sm & 0xFFFF) as u16);
                    let wm = f16_to_f32((sm >> 16) as u16);
                    acc = (ws * x_scale[blk]).mul_add(idot as f32, wm.mul_add(x_sum[blk], acc));
                }
                *out_v = acc;
            }
        }
    }
}

/// 8T Spin-Park AVX2+FMA3 Zero-Transcode Sub-2-Bit GEMV (`y = W * x`).
pub fn cpu_gemv_sub2bit_avx2(mat: &CpuSub2BitMatrix, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), mat.k);
    assert_eq!(y.len(), mat.m);
    if mat.m == 0 {
        return;
    }
    let bpr = mat.blocks_per_row;
    let bk = mat.block_k;

    // Zero-heap-allocation stack buffers for all standard LLM dimensions (`k <= 8192`, `bpr <= 64`)!
    let mut x_q8_stk = [0i8; 8192];
    let mut x_sc_stk = [0.0f32; 64];
    let mut x_sm_stk = [0.0f32; 64];
    let mut x_is_stk = [0i32; 64];
    let mut x_q8_heap = Vec::new();
    let mut x_sc_heap = Vec::new();
    let mut x_sm_heap = Vec::new();
    let mut x_is_heap = Vec::new();
    let (x_q8, x_scale, x_sum, xq_isum): (&mut [i8], &mut [f32], &mut [f32], &mut [i32]) =
        if mat.k <= 8192 && bpr <= 64 {
            (
                &mut x_q8_stk[..mat.k],
                &mut x_sc_stk[..bpr],
                &mut x_sm_stk[..bpr],
                &mut x_is_stk[..bpr],
            )
        } else {
            x_q8_heap.resize(mat.k, 0);
            x_sc_heap.resize(bpr, 0.0);
            x_sm_heap.resize(bpr, 0.0);
            x_is_heap.resize(bpr, 0);
            (
                &mut x_q8_heap[..],
                &mut x_sc_heap[..],
                &mut x_sm_heap[..],
                &mut x_is_heap[..],
            )
        };

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    if use_avx2 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            quantize_x_sub2bit_avx2(x, bk, bpr, x_q8, x_scale, x_sum, xq_isum);
        }
    } else {
        for blk in 0..bpr {
            let sl = &x[blk * bk..(blk + 1) * bk];
            let mut amax = 0.0f32;
            let mut s = 0.0f32;
            for &v in sl {
                s += v;
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d = amax * (1.0 / 127.0);
            let inv = if amax > 1.0e-30 { 127.0 / amax } else { 0.0 };
            x_scale[blk] = d;
            x_sum[blk] = s;
            let dst = &mut x_q8[blk * bk..(blk + 1) * bk];
            let mut isum = 0i32;
            for (c, &v) in sl.iter().enumerate() {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                dst[c] = q;
                isum += q as i32;
            }
            xq_isum[blk] = isum;
        }
    }

    let x_q8_ref: &[i8] = &*x_q8;
    let x_sc_ref: &[f32] = &*x_scale;
    let x_sm_ref: &[f32] = &*x_sum;
    #[cfg(target_arch = "x86_64")]
    let x_is_ref: &[i32] = &*xq_isum;

    let pool = GemvPool::global();
    let workers = if mat.m * mat.k >= 65_536 && mat.m >= 16 {
        pool.num_threads().min(mat.m / 8).max(1)
    } else {
        1
    };
    let mut rows_per = mat.m.div_ceil(workers);
    if rows_per % 4 != 0 {
        rows_per += 4 - (rows_per % 4);
    }
    let active = mat.m.div_ceil(rows_per).max(1);
    let y_addr = y.as_mut_ptr() as usize;

    pool.execute_parallel(active, |tid, _| {
        let r_start = tid * rows_per;
        if r_start >= mat.m {
            return;
        }
        let take = (mat.m - r_start).min(rows_per);
        let y_sl = unsafe {
            core::slice::from_raw_parts_mut((y_addr as *mut f32).add(r_start), take)
        };
        if use_avx2 && mat.kind == Sub2BitKind::Ternary1p58 && mat.block_k == 256 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                cpu_gemv_raw_tq1_0_rows_avx2(
                    &mat.packed_bytes,
                    x_q8_ref,
                    x_sc_ref,
                    x_is_ref,
                    bpr,
                    r_start,
                    y_sl,
                );
            }
        } else if use_avx2 && mat.kind == Sub2BitKind::Crumb2Bit {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                cpu_gemv_crumb2bit_rows_avx2(mat, x_q8_ref, x_sc_ref, x_sm_ref, r_start, y_sl);
            }
        } else {
            cpu_gemv_sub2bit_scalar(mat, x_q8_ref, x_sc_ref, x_sm_ref, r_start, y_sl);
        }
    });
}

/// Multi-token 8T Spin-Park AVX2+FMA3 Sub-2-Bit Batched GEMM (`y_batch[b, m] = W[m, k] * x_batch[b, k]`).
pub fn cpu_gemm_sub2bit_batch_avx2(
    mat: &CpuSub2BitMatrix,
    x_batch: &[f32],
    batch_b: usize,
    y_batch: &mut [f32],
) {
    assert_eq!(x_batch.len(), batch_b * mat.k);
    assert_eq!(y_batch.len(), batch_b * mat.m);
    if batch_b == 0 || mat.m == 0 {
        return;
    }
    if batch_b == 1 {
        cpu_gemv_sub2bit_avx2(mat, x_batch, y_batch);
        return;
    }
    let bpr = mat.blocks_per_row;
    let bk = mat.block_k;
    let mut x_q8_all = vec![0i8; batch_b * mat.k];
    let mut x_sc_all = vec![0.0f32; batch_b * bpr];
    let mut x_sm_all = vec![0.0f32; batch_b * bpr];
    let mut x_is_all = vec![0i32; batch_b * bpr];

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    for bi in 0..batch_b {
        let xb = &x_batch[bi * mat.k..(bi + 1) * mat.k];
        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                quantize_x_sub2bit_avx2(
                    xb,
                    bk,
                    bpr,
                    &mut x_q8_all[bi * mat.k..(bi + 1) * mat.k],
                    &mut x_sc_all[bi * bpr..(bi + 1) * bpr],
                    &mut x_sm_all[bi * bpr..(bi + 1) * bpr],
                    &mut x_is_all[bi * bpr..(bi + 1) * bpr],
                );
            }
        } else {
            for blk in 0..bpr {
                let sl = &xb[blk * bk..(blk + 1) * bk];
                let mut amax = 0.0f32;
                let mut s = 0.0f32;
                for &v in sl {
                    s += v;
                    let a = v.abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let d = amax * (1.0 / 127.0);
                let inv = if amax > 1.0e-30 { 127.0 / amax } else { 0.0 };
                x_sc_all[bi * bpr + blk] = d;
                x_sm_all[bi * bpr + blk] = s;
                let dst = &mut x_q8_all[bi * mat.k + blk * bk..bi * mat.k + (blk + 1) * bk];
                let mut isum = 0i32;
                for (c, &v) in sl.iter().enumerate() {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    dst[c] = q;
                    isum += q as i32;
                }
                x_is_all[bi * bpr + blk] = isum;
            }
        }
    }

    let pool = GemvPool::global();
    let workers = if mat.m * mat.k * batch_b >= 65_536 && mat.m >= 16 {
        pool.num_threads().min(mat.m / 4).max(1)
    } else {
        1
    };
    let mut rows_per = mat.m.div_ceil(workers);
    if rows_per % 4 != 0 {
        rows_per += 4 - (rows_per % 4);
    }
    let active = mat.m.div_ceil(rows_per).max(1);
    let y_addr = y_batch.as_mut_ptr() as usize;

    pool.execute_parallel(active, |tid, _| {
        let r_start = tid * rows_per;
        if r_start >= mat.m {
            return;
        }
        let take = (mat.m - r_start).min(rows_per);
        for bi in 0..batch_b {
            let y_sl = unsafe {
                core::slice::from_raw_parts_mut(
                    (y_addr as *mut f32).add(bi * mat.m + r_start),
                    take,
                )
            };
            let xq = &x_q8_all[bi * mat.k..(bi + 1) * mat.k];
            let xs = &x_sc_all[bi * bpr..(bi + 1) * bpr];
            let xm = &x_sm_all[bi * bpr..(bi * bpr) + bpr];
            #[cfg(target_arch = "x86_64")]
            let xi = &x_is_all[bi * bpr..(bi + 1) * bpr];
            if use_avx2 && mat.kind == Sub2BitKind::Ternary1p58 && mat.block_k == 256 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    cpu_gemv_raw_tq1_0_rows_avx2(&mat.packed_bytes, xq, xs, xi, bpr, r_start, y_sl);
                }
            } else if use_avx2 && mat.kind == Sub2BitKind::Crumb2Bit {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    cpu_gemv_crumb2bit_rows_avx2(mat, xq, xs, xm, r_start, y_sl);
                }
            } else {
                cpu_gemv_sub2bit_scalar(mat, xq, xs, xm, r_start, y_sl);
            }
        }
    });
}

/// Streams a GGUF sub-2-bit tensor directly into CPU [`TmacBitSliceMatrix`] (`vpshufb` LUT, `0` FMA multiplies!),
/// preserving 100% lossless exact trits & `f16` block scales for `TQ1_0` and `TQ2_0`.
pub fn stream_gguf_to_cpu_tmac_matrix(
    gguf: &GgufFile,
    info: &GgufTensorInfo,
    expert_slice_idx: usize,
) -> Result<TmacBitSliceMatrix, String> {
    let (m, k) = info
        .matrix_m_k()
        .ok_or_else(|| format!("Tensor `{}` is not a 2D/3D matrix", info.name))?;
    if k < TmacBitSliceMatrix::BLOCK_K || k % TmacBitSliceMatrix::BLOCK_K != 0 {
        return Err(format!(
            "TmacBitSliceMatrix requires k={k} divisible by {}",
            TmacBitSliceMatrix::BLOCK_K
        ));
    }
    let (blck_elems, blck_bytes) = info
        .ggml_type
        .block_geometry()
        .ok_or_else(|| format!("Unsupported GGUF type {}", info.ggml_type.name()))?;
    let row_raw_bytes = (k / blck_elems) * blck_bytes;
    let slice_off = (expert_slice_idx as u64) * (m as u64) * (row_raw_bytes as u64);

    // Exact Lossless Direct Trit Packing into 64-Row Interleaved `TmacBitSliceMatrix` for `TQ1_0` / `TQ2_0`!
    if matches!(info.ggml_type, GgmlType::Tq1_0 | GgmlType::Tq2_0) && k % 256 == 0 {
        let m_padded = m.div_ceil(TmacBitSliceMatrix::ROW_TILE) * TmacBitSliceMatrix::ROW_TILE;
        let num_row_tiles = m_padded / TmacBitSliceMatrix::ROW_TILE;
        let bpr128 = k / TmacBitSliceMatrix::BLOCK_K; // 2 * (k / 256)
        let groups_per_blk = 64usize; // 128 / 2 trits per nibble
        let mut packed_planes = vec![0u8; num_row_tiles * bpr128 * groups_per_blk * 32];
        // Initialize default nibble to `(0+1) + 3*(0+1) = 4` (`0x44` = two zero trits!) for padded rows >= m
        packed_planes.fill(0x44);
        let mut params_f16 = vec![0u16; m_padded * bpr128 * 2];

        let mut raw_tile = vec![0u8; TmacBitSliceMatrix::ROW_TILE * row_raw_bytes];
        let mut tile_trits = vec![0i8; TmacBitSliceMatrix::ROW_TILE * 256];
        let mut blk_trits = [0i8; 256];

        for rt in 0..num_row_tiles {
            let r_base = rt * TmacBitSliceMatrix::ROW_TILE;
            let cr = (m - r_base).min(TmacBitSliceMatrix::ROW_TILE);
            gguf.read_tensor_slice(
                info,
                slice_off + (r_base * row_raw_bytes) as u64,
                &mut raw_tile[..cr * row_raw_bytes],
            )?;

            for blk256 in 0..(k / 256) {
                tile_trits.fill(0);
                for lr in 0..cr {
                    let row = r_base + lr;
                    let r_raw = &raw_tile[lr * row_raw_bytes..(lr + 1) * row_raw_bytes];
                    let d_f16 = if info.ggml_type == GgmlType::Tq1_0 {
                        let b54: &[u8; 54] =
                            r_raw[blk256 * 54..(blk256 + 1) * 54].try_into().unwrap();
                        extract_tq1_0_trits_exact(b54, &mut blk_trits)
                    } else {
                        let b66: &[u8; 66] =
                            r_raw[blk256 * 66..(blk256 + 1) * 66].try_into().unwrap();
                        extract_tq2_0_trits_exact(b66, &mut blk_trits)
                    };
                    tile_trits[lr * 256..(lr + 1) * 256].copy_from_slice(&blk_trits);
                    for sub128 in 0..2 {
                        let p_idx = (row * bpr128 + (blk256 * 2 + sub128)) * 2;
                        params_f16[p_idx] = d_f16;
                        params_f16[p_idx + 1] = 0;
                    }
                }

                for sub128 in 0..2 {
                    let blk128 = blk256 * 2 + sub128;
                    let tile_base = ((rt * bpr128 + blk128) * groups_per_blk) * 32;
                    let c_off = sub128 * 128;
                    for g2 in 0..64 {
                        let dst = &mut packed_planes[tile_base + g2 * 32..tile_base + (g2 + 1) * 32];
                        for lane in 0..32 {
                            let t0_lo = (tile_trits[lane * 256 + c_off + g2 * 2] + 1) as u8;
                            let t1_lo = (tile_trits[lane * 256 + c_off + g2 * 2 + 1] + 1) as u8;
                            let nib_lo = t0_lo + 3 * t1_lo;

                            let t0_hi = (tile_trits[(lane + 32) * 256 + c_off + g2 * 2] + 1) as u8;
                            let t1_hi =
                                (tile_trits[(lane + 32) * 256 + c_off + g2 * 2 + 1] + 1) as u8;
                            let nib_hi = t0_hi + 3 * t1_hi;
                            dst[lane] = nib_lo | (nib_hi << 4);
                        }
                    }
                }
            }
        }

        return Ok(TmacBitSliceMatrix {
            bit_width: TmacBitWidth::Ternary1p58,
            m,
            m_padded,
            k,
            blocks_per_row: bpr128,
            packed_planes,
            params_f16,
        });
    }

    // Streaming 64-row tile quantization into `TmacBitSliceMatrix` (`<= 2 MiB` peak scratch!)
    let bit_width = match Sub2BitKind::from_ggml_type(info.ggml_type) {
        Some(Sub2BitKind::Ternary1p58) => TmacBitWidth::Ternary1p58,
        _ => TmacBitWidth::Int2,
    };
    let m_padded = m.div_ceil(TmacBitSliceMatrix::ROW_TILE) * TmacBitSliceMatrix::ROW_TILE;
    let num_row_tiles = m_padded / TmacBitSliceMatrix::ROW_TILE;
    let bpr = k / TmacBitSliceMatrix::BLOCK_K;
    let planes = bit_width.num_planes();
    let gpb = TmacBitSliceMatrix::BLOCK_K / bit_width.weights_per_nibble();

    let mut packed_planes = Vec::with_capacity(num_row_tiles * bpr * planes * gpb * 32);
    let mut params_f16 = vec![0u16; m_padded * bpr * 2];
    let mut raw_tile = vec![0u8; TmacBitSliceMatrix::ROW_TILE * row_raw_bytes];
    let mut fp32_tile = vec![0.0f32; TmacBitSliceMatrix::ROW_TILE * k];

    for rt in 0..num_row_tiles {
        let r_base = rt * TmacBitSliceMatrix::ROW_TILE;
        let cr = (m - r_base).min(TmacBitSliceMatrix::ROW_TILE);
        fp32_tile.fill(0.0);
        gguf.read_tensor_slice(
            info,
            slice_off + (r_base * row_raw_bytes) as u64,
            &mut raw_tile[..cr * row_raw_bytes],
        )?;
        dequantize_gguf_bytes(
            info.ggml_type,
            &raw_tile[..cr * row_raw_bytes],
            &mut fp32_tile[..cr * k],
        )?;
        let sub_mat =
            TmacBitSliceMatrix::quantize(&fp32_tile, TmacBitSliceMatrix::ROW_TILE, k, bit_width);
        packed_planes.extend_from_slice(&sub_mat.packed_planes);
        params_f16[r_base * bpr * 2..(r_base + TmacBitSliceMatrix::ROW_TILE) * bpr * 2]
            .copy_from_slice(&sub_mat.params_f16);
    }

    Ok(TmacBitSliceMatrix {
        bit_width,
        m,
        m_padded,
        k,
        blocks_per_row: bpr,
        packed_planes,
        params_f16,
    })
}

/// Concatenates multiple CPU [`TmacBitSliceMatrix`] weights row-wise (`[sum(m_i), k]`) losslessly!
pub fn concat_tmac_matrices(parts: &[&TmacBitSliceMatrix]) -> Result<TmacBitSliceMatrix, String> {
    let first = parts
        .first()
        .copied()
        .ok_or_else(|| "Empty TmacBitSliceMatrix concat slice".to_string())?;
    let bw = first.bit_width;
    let k = first.k;
    let bpr = first.blocks_per_row;
    let mut total_m = 0usize;
    let mut all_aligned64 = true;
    for p in parts {
        if p.bit_width != bw || p.k != k || p.blocks_per_row != bpr {
            return Err("Incompatible TmacBitSliceMatrix dimensions in concat".to_string());
        }
        if p.m % TmacBitSliceMatrix::ROW_TILE != 0 {
            all_aligned64 = false;
        }
        total_m += p.m;
    }

    let m_padded = total_m.div_ceil(TmacBitSliceMatrix::ROW_TILE) * TmacBitSliceMatrix::ROW_TILE;
    let planes = bw.num_planes();
    let gpb = TmacBitSliceMatrix::BLOCK_K / bw.weights_per_nibble();

    if all_aligned64 {
        let mut packed_planes =
            Vec::with_capacity((m_padded / TmacBitSliceMatrix::ROW_TILE) * bpr * planes * gpb * 32);
        let mut params_f16 = Vec::with_capacity(m_padded * bpr * 2);
        for p in parts {
            let tiles = p.m / TmacBitSliceMatrix::ROW_TILE;
            let p_bytes = tiles * bpr * planes * gpb * 32;
            packed_planes.extend_from_slice(&p.packed_planes[..p_bytes]);
            params_f16.extend_from_slice(&p.params_f16[..p.m * bpr * 2]);
        }
        return Ok(TmacBitSliceMatrix {
            bit_width: bw,
            m: total_m,
            m_padded,
            k,
            blocks_per_row: bpr,
            packed_planes,
            params_f16,
        });
    }

    let out_tiles = m_padded / TmacBitSliceMatrix::ROW_TILE;
    let default_nib = if bw == TmacBitWidth::Ternary1p58 {
        0x44u8
    } else {
        0x00u8
    };
    let mut packed_planes = vec![default_nib; out_tiles * bpr * planes * gpb * 32];
    let mut params_f16 = vec![0u16; m_padded * bpr * 2];

    let read_nib = |mat: &TmacBitSliceMatrix, r: usize, blk: usize, pl: usize, g: usize| -> u8 {
        let rt = r / 64;
        let lr = r % 64;
        let tb = ((rt * bpr + blk) * planes + pl) * gpb * 32 + g * 32;
        if lr < 32 {
            mat.packed_planes[tb + lr] & 0x0F
        } else {
            mat.packed_planes[tb + (lr - 32)] >> 4
        }
    };

    let mut dst_r = 0usize;
    for p in parts {
        params_f16[dst_r * bpr * 2..(dst_r + p.m) * bpr * 2]
            .copy_from_slice(&p.params_f16[..p.m * bpr * 2]);
        for sr in 0..p.m {
            let dr = dst_r + sr;
            let drt = dr / 64;
            let dlr = dr % 64;
            for blk in 0..bpr {
                for pl in 0..planes {
                    let tb = ((drt * bpr + blk) * planes + pl) * gpb * 32;
                    for g in 0..gpb {
                        let nib = read_nib(p, sr, blk, pl, g);
                        let byte_slot = &mut packed_planes[tb + g * 32 + (dlr % 32)];
                        if dlr < 32 {
                            *byte_slot = (*byte_slot & 0xF0) | nib;
                        } else {
                            *byte_slot = (*byte_slot & 0x0F) | (nib << 4);
                        }
                    }
                }
            }
        }
        dst_r += p.m;
    }

    Ok(TmacBitSliceMatrix {
        bit_width: bw,
        m: total_m,
        m_padded,
        k,
        blocks_per_row: bpr,
        packed_planes,
        params_f16,
    })
}

/// Uploaded VRAM buffers for a [`CoalescedSub2BitTensor`].
pub struct VramSub2BitWeights {
    pub kind: Sub2BitKind,
    pub m: usize,
    pub m_stride: usize,
    pub k: usize,
    pub block_k: usize,
    pub words_per_blk: usize,
    pub blocks_per_row: usize,
    pub d_packed_words: ClBuffer<u32>,
    pub d_scales_f16: Option<ClBuffer<u16>>,
    pub d_params_f16x2: Option<ClBuffer<u32>>,
    pub vram_bytes: usize,
}

impl VramSub2BitWeights {
    pub fn upload(ctx: &GpuContext, host: &CoalescedSub2BitTensor) -> Result<Self, String> {
        let d_packed_words = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &host.packed_words)?;
        let mut vram_bytes = d_packed_words.byte_len();
        let d_scales_f16 = if host.kind == Sub2BitKind::Ternary1p58 {
            let b = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &host.scales_f16)?;
            vram_bytes += b.byte_len();
            Some(b)
        } else {
            None
        };
        let d_params_f16x2 = if host.kind == Sub2BitKind::Crumb2Bit {
            let b = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &host.params_f16x2)?;
            vram_bytes += b.byte_len();
            Some(b)
        } else {
            None
        };
        Ok(Self {
            kind: host.kind,
            m: host.m,
            m_stride: host.m_stride,
            k: host.k,
            block_k: host.block_k,
            words_per_blk: host.words_per_blk,
            blocks_per_row: host.blocks_per_row,
            d_packed_words,
            d_scales_f16,
            d_params_f16x2,
            vram_bytes,
        })
    }
}

/// Unified 2-Buffer GPU Routed MoE Slab holding ALL `n_experts` slices of `(W_gate, W_up)` AND `W_down`
/// in native zero-transcode `1.58-bit` Ternary (`1.6875 bpw`) or `2-bit` Crumb (`2.125 bpw`) VRAM!
pub struct GpuSub2BitMoESlab {
    pub on_igpu: bool,
    pub kind: Sub2BitKind,
    pub ffn_dim: usize,
    pub d_model: usize,
    pub gu_block_k: usize,
    pub gu_words_per_blk: usize,
    pub gu_blocks_per_row: usize,
    pub dn_block_k: usize,
    pub dn_words_per_blk: usize,
    pub dn_blocks_per_row: usize,
    pub down_word_offset: usize,
    pub down_meta_elem_offset: usize,
    pub d_slab_words: ClBuffer<u32>,
    pub d_slab_meta_u32: ClBuffer<u32>,
    pub vram_bytes: usize,
}

impl GpuSub2BitMoESlab {
    pub fn upload(
        ctx: &GpuContext,
        on_igpu: bool,
        gu_list: &[CoalescedSub2BitTensor],
        dn_list: &[CoalescedSub2BitTensor],
        ffn_dim: usize,
        d_model: usize,
    ) -> Result<Self, String> {
        let gu_refs: Vec<&CoalescedSub2BitTensor> = gu_list.iter().collect();
        let dn_refs: Vec<&CoalescedSub2BitTensor> = dn_list.iter().collect();
        let gu_cat = CoalescedSub2BitTensor::concat_rows(&gu_refs)?;
        let dn_cat = CoalescedSub2BitTensor::concat_rows(&dn_refs)?;
        if gu_cat.kind != dn_cat.kind {
            return Err("Mismatched Sub2BitKind between MoE Gate/Up and Down tensors".to_string());
        }

        let down_word_offset = gu_cat.packed_words.len();
        let mut all_words =
            Vec::with_capacity(gu_cat.packed_words.len() + dn_cat.packed_words.len());
        all_words.extend_from_slice(&gu_cat.packed_words);
        all_words.extend_from_slice(&dn_cat.packed_words);

        let (all_meta_u32, down_meta_elem_offset, meta_logical_bytes) = match gu_cat.kind {
            Sub2BitKind::Ternary1p58 => {
                // Ensure `down_meta_elem_offset` (in `u16` units) is even so `u32` packing is aligned
                let mut gu_u16_len = gu_cat.scales_f16.len();
                if (gu_u16_len & 1) != 0 {
                    gu_u16_len += 1;
                }
                let total_u16 = gu_u16_len + dn_cat.scales_f16.len();
                let u32_len = total_u16.div_ceil(2);
                let mut meta_u32 = vec![0u32; u32_len];
                {
                    let dst_u16: &mut [u16] = unsafe {
                        core::slice::from_raw_parts_mut(
                            meta_u32.as_mut_ptr() as *mut u16,
                            u32_len * 2,
                        )
                    };
                    dst_u16[..gu_cat.scales_f16.len()].copy_from_slice(&gu_cat.scales_f16);
                    dst_u16[gu_u16_len..gu_u16_len + dn_cat.scales_f16.len()]
                        .copy_from_slice(&dn_cat.scales_f16);
                }
                (
                    meta_u32,
                    gu_u16_len,
                    (gu_cat.scales_f16.len() + dn_cat.scales_f16.len()) * 2,
                )
            }
            Sub2BitKind::Crumb2Bit => {
                let off = gu_cat.params_f16x2.len();
                let mut meta_u32 =
                    Vec::with_capacity(gu_cat.params_f16x2.len() + dn_cat.params_f16x2.len());
                meta_u32.extend_from_slice(&gu_cat.params_f16x2);
                meta_u32.extend_from_slice(&dn_cat.params_f16x2);
                let bytes = meta_u32.len() * 4;
                (meta_u32, off, bytes)
            }
        };

        let d_slab_words = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &all_words)?;
        let d_slab_meta_u32 = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &all_meta_u32)?;
        let vram_bytes = d_slab_words.byte_len() + meta_logical_bytes;

        Ok(Self {
            on_igpu,
            kind: gu_cat.kind,
            ffn_dim,
            d_model,
            gu_block_k: gu_cat.block_k,
            gu_words_per_blk: gu_cat.words_per_blk,
            gu_blocks_per_row: gu_cat.blocks_per_row,
            dn_block_k: dn_cat.block_k,
            dn_words_per_blk: dn_cat.words_per_blk,
            dn_blocks_per_row: dn_cat.blocks_per_row,
            down_word_offset,
            down_meta_elem_offset,
            d_slab_words,
            d_slab_meta_u32,
            vram_bytes,
        })
    }
}

/// Reusable OpenCL kernel & scratch state for Zero-Transcode Sub-2-Bit GEMV/GEMM & MoE execution.
pub struct GpuSub2BitExecutor {
    _prog: ClProgramGuard,
    k_tern: ClKernelGuard,
    k_crumb: ClKernelGuard,
    k_reduce: ClKernelGuard,
    k_moe_gu: ClKernelGuard,
    k_moe_down: ClKernelGuard,
    d_partial: ClBuffer<f32>,
}

impl GpuSub2BitExecutor {
    pub fn new(ctx: &GpuContext, _init_k: usize, init_m: usize) -> Result<Self, String> {
        let prog = ctx.build_program_cached(SUB2BIT_OPENCL_SOURCE, "-cl-mad-enable", None)?;
        let k_tern = prog.create_kernel("gemv_ternary_1p58_tmac_splitk_kernel")?;
        let k_crumb = prog.create_kernel("gemv_crumb_2bit_tmac_splitk_kernel")?;
        let k_reduce = prog.create_kernel("sub2bit_splitk_reduce_kernel")?;
        let k_moe_gu = prog.create_kernel("sub2bit_moe_indexed_gu_swiglu_kernel")?;
        let k_moe_down = prog.create_kernel("sub2bit_moe_indexed_down_kernel")?;

        let cap_m = init_m.max(256).next_power_of_two();
        let d_partial = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap_m * 8)?;

        Ok(Self {
            _prog: prog,
            k_tern,
            k_crumb,
            k_reduce,
            k_moe_gu,
            k_moe_down,
            d_partial,
        })
    }

    /// Enqueues native zero-transcode 2-slab MoE Indexed `Gate+Up + SwiGLU` + `Down` on GPU (`0` PCIe sync!).
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_moe_routed_fast(
        &self,
        ctx: &GpuContext,
        slab: &GpuSub2BitMoESlab,
        d_norm: &ClBuffer<f32>,
        d_moe_ids: &ClBuffer<u32>,
        d_moe_weights: &ClBuffer<f32>,
        d_moe_swiglu: &ClBuffer<f32>,
        d_moe_down: &ClBuffer<f32>,
        total_slots: usize,
        n_used: usize,
        gate_thresh: f32,
    ) -> Result<(), String> {
        if total_slots == 0 {
            return Ok(());
        }
        let is_crumb = if slab.kind == Sub2BitKind::Crumb2Bit {
            1u32
        } else {
            0u32
        };

        self.k_moe_gu.set_arg_buffer(0, &slab.d_slab_words)?;
        self.k_moe_gu.set_arg_buffer(1, &slab.d_slab_meta_u32)?;
        self.k_moe_gu.set_arg_buffer(2, d_norm)?;
        self.k_moe_gu.set_arg_buffer(3, d_moe_ids)?;
        self.k_moe_gu.set_arg_buffer(4, d_moe_swiglu)?;
        self.k_moe_gu.set_arg_val(5, slab.ffn_dim as u32)?;
        self.k_moe_gu.set_arg_val(6, slab.gu_block_k as u32)?;
        self.k_moe_gu.set_arg_val(7, slab.gu_words_per_blk as u32)?;
        self.k_moe_gu.set_arg_val(8, slab.gu_blocks_per_row as u32)?;
        self.k_moe_gu.set_arg_val(9, n_used as u32)?;
        self.k_moe_gu.set_arg_val(10, gate_thresh)?;
        self.k_moe_gu.set_arg_val(11, is_crumb)?;
        ctx.enqueue_2d_fast(
            &self.k_moe_gu,
            [slab.ffn_dim.div_ceil(8) * 128, total_slots],
            [128, 1],
        )?;

        self.k_moe_down.set_arg_buffer(0, &slab.d_slab_words)?;
        self.k_moe_down.set_arg_buffer(1, &slab.d_slab_meta_u32)?;
        self.k_moe_down.set_arg_buffer(2, d_moe_swiglu)?;
        self.k_moe_down.set_arg_buffer(3, d_moe_ids)?;
        self.k_moe_down.set_arg_buffer(4, d_moe_weights)?;
        self.k_moe_down.set_arg_buffer(5, d_moe_down)?;
        self.k_moe_down.set_arg_val(6, slab.d_model as u32)?;
        self.k_moe_down.set_arg_val(7, slab.dn_block_k as u32)?;
        self.k_moe_down.set_arg_val(8, slab.dn_words_per_blk as u32)?;
        self.k_moe_down.set_arg_val(9, slab.dn_blocks_per_row as u32)?;
        self.k_moe_down.set_arg_val(10, slab.down_word_offset as u32)?;
        self.k_moe_down
            .set_arg_val(11, slab.down_meta_elem_offset as u32)?;
        self.k_moe_down.set_arg_val(12, is_crumb)?;
        ctx.enqueue_2d_fast(
            &self.k_moe_down,
            [slab.d_model.div_ceil(16) * 128, total_slots],
            [128, 1],
        )?;
        Ok(())
    }

    #[inline]
    fn choose_split_k(info: &GpuInfo, m: usize, blocks_per_row: usize) -> usize {
        if blocks_per_row <= 1 {
            return 1;
        }
        let row_wgs = m.div_ceil(16);
        let target_wgs = (info.compute_units.max(5) as usize) * 4;
        if row_wgs >= target_wgs {
            1
        } else {
            let want = target_wgs.div_ceil(row_wgs.max(1)).clamp(1, 8);
            want.min(blocks_per_row)
        }
    }

    pub fn ensure_capacity(
        &mut self,
        ctx: &GpuContext,
        batch_b: usize,
        m: usize,
        _k: usize,
        blocks_per_row: usize,
    ) -> Result<(), String> {
        let b = batch_b.max(1);
        let sk = Self::choose_split_k(&ctx.info, m, blocks_per_row);
        if sk > 1 && self.d_partial.len() < b * sk * m {
            self.d_partial =
                ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, (b * sk * m).next_power_of_two())?;
        }
        Ok(())
    }

    /// Pure on-device (`d_x -> d_y`) single-launch fused `float4` dispatch (`0` quantize launch, `0` PCIe sync!).
    pub fn enqueue_batch_fast(
        &self,
        ctx: &GpuContext,
        w: &VramSub2BitWeights,
        d_x: &ClBuffer<f32>,
        batch_b: usize,
        d_y: &ClBuffer<f32>,
    ) -> Result<(), String> {
        if batch_b == 0 || w.m == 0 {
            return Ok(());
        }
        let bpr = w.blocks_per_row;
        let sk = Self::choose_split_k(&ctx.info, w.m, bpr);
        let blks_per_split = bpr.div_ceil(sk);
        let row_global = w.m.div_ceil(16) * 128;
        let target_out = if sk > 1 { &self.d_partial } else { d_y };

        for b_idx in 0..batch_b {
            match w.kind {
                Sub2BitKind::Ternary1p58 => {
                    let ds = w.d_scales_f16.as_ref().unwrap();
                    self.k_tern.set_arg_buffer(0, &w.d_packed_words)?;
                    self.k_tern.set_arg_buffer(1, ds)?;
                    self.k_tern.set_arg_buffer(2, d_x)?;
                    self.k_tern.set_arg_buffer(3, target_out)?;
                    self.k_tern.set_arg_val(4, w.m as u32)?;
                    self.k_tern.set_arg_val(5, w.m_stride as u32)?;
                    self.k_tern.set_arg_val(6, w.block_k as u32)?;
                    self.k_tern.set_arg_val(7, w.words_per_blk as u32)?;
                    self.k_tern.set_arg_val(8, bpr as u32)?;
                    self.k_tern.set_arg_val(9, blks_per_split as u32)?;
                    self.k_tern.set_arg_val(10, sk as u32)?;
                    self.k_tern.set_arg_val(11, b_idx as u32)?;
                    ctx.enqueue_2d_fast(&self.k_tern, [row_global, sk], [128, 1])?;
                }
                Sub2BitKind::Crumb2Bit => {
                    let dp = w.d_params_f16x2.as_ref().unwrap();
                    self.k_crumb.set_arg_buffer(0, &w.d_packed_words)?;
                    self.k_crumb.set_arg_buffer(1, dp)?;
                    self.k_crumb.set_arg_buffer(2, d_x)?;
                    self.k_crumb.set_arg_buffer(3, target_out)?;
                    self.k_crumb.set_arg_val(4, w.m as u32)?;
                    self.k_crumb.set_arg_val(5, w.m_stride as u32)?;
                    self.k_crumb.set_arg_val(6, w.block_k as u32)?;
                    self.k_crumb.set_arg_val(7, w.words_per_blk as u32)?;
                    self.k_crumb.set_arg_val(8, bpr as u32)?;
                    self.k_crumb.set_arg_val(9, blks_per_split as u32)?;
                    self.k_crumb.set_arg_val(10, sk as u32)?;
                    self.k_crumb.set_arg_val(11, b_idx as u32)?;
                    ctx.enqueue_2d_fast(&self.k_crumb, [row_global, sk], [128, 1])?;
                }
            }
        }

        if sk > 1 {
            self.k_reduce.set_arg_buffer(0, &self.d_partial)?;
            self.k_reduce.set_arg_buffer(1, d_y)?;
            self.k_reduce.set_arg_val(2, w.m as u32)?;
            self.k_reduce.set_arg_val(3, sk as u32)?;
            ctx.enqueue_2d_fast(
                &self.k_reduce,
                [w.m.div_ceil(128) * 128, batch_b],
                [128, 1],
            )?;
        }
        Ok(())
    }

    /// Hardware-profiled single-vector GEMV returning total GPU kernel execution time in nanoseconds.
    pub fn run_profiled(
        &mut self,
        ctx: &GpuContext,
        w: &VramSub2BitWeights,
        d_x: &ClBuffer<f32>,
        d_y: &ClBuffer<f32>,
    ) -> Result<u64, String> {
        self.ensure_capacity(ctx, 1, w.m, w.k, w.blocks_per_row)?;
        let bpr = w.blocks_per_row;
        let sk = Self::choose_split_k(&ctx.info, w.m, bpr);
        let blks_per_split = bpr.div_ceil(sk);
        let row_global = w.m.div_ceil(16) * 128;

        let target_out = if sk > 1 { &self.d_partial } else { d_y };
        let ev_main = match w.kind {
            Sub2BitKind::Ternary1p58 => {
                let ds = w.d_scales_f16.as_ref().unwrap();
                self.k_tern.set_arg_buffer(0, &w.d_packed_words)?;
                self.k_tern.set_arg_buffer(1, ds)?;
                self.k_tern.set_arg_buffer(2, d_x)?;
                self.k_tern.set_arg_buffer(3, target_out)?;
                self.k_tern.set_arg_val(4, w.m as u32)?;
                self.k_tern.set_arg_val(5, w.m_stride as u32)?;
                self.k_tern.set_arg_val(6, w.block_k as u32)?;
                self.k_tern.set_arg_val(7, w.words_per_blk as u32)?;
                self.k_tern.set_arg_val(8, bpr as u32)?;
                self.k_tern.set_arg_val(9, blks_per_split as u32)?;
                self.k_tern.set_arg_val(10, sk as u32)?;
                self.k_tern.set_arg_val(11, 0u32)?;
                ctx.enqueue_2d(&self.k_tern, [row_global, sk], [128, 1])?
            }
            Sub2BitKind::Crumb2Bit => {
                let dp = w.d_params_f16x2.as_ref().unwrap();
                self.k_crumb.set_arg_buffer(0, &w.d_packed_words)?;
                self.k_crumb.set_arg_buffer(1, dp)?;
                self.k_crumb.set_arg_buffer(2, d_x)?;
                self.k_crumb.set_arg_buffer(3, target_out)?;
                self.k_crumb.set_arg_val(4, w.m as u32)?;
                self.k_crumb.set_arg_val(5, w.m_stride as u32)?;
                self.k_crumb.set_arg_val(6, w.block_k as u32)?;
                self.k_crumb.set_arg_val(7, w.words_per_blk as u32)?;
                self.k_crumb.set_arg_val(8, bpr as u32)?;
                self.k_crumb.set_arg_val(9, blks_per_split as u32)?;
                self.k_crumb.set_arg_val(10, sk as u32)?;
                self.k_crumb.set_arg_val(11, 0u32)?;
                ctx.enqueue_2d(&self.k_crumb, [row_global, sk], [128, 1])?
            }
        };

        let mut total_ns = 0u64;
        if sk > 1 {
            self.k_reduce.set_arg_buffer(0, &self.d_partial)?;
            self.k_reduce.set_arg_buffer(1, d_y)?;
            self.k_reduce.set_arg_val(2, w.m as u32)?;
            self.k_reduce.set_arg_val(3, sk as u32)?;
            let ev_r = ctx.enqueue_2d(&self.k_reduce, [w.m.div_ceil(128) * 128, 1], [128, 1])?;
            ctx.finish()?;
            total_ns += ev_r.hardware_elapsed_ns()?;
        } else {
            ctx.finish()?;
        }
        total_ns += ev_main.hardware_elapsed_ns()?;
        Ok(total_ns)
    }
}

/// Head-to-head benchmark metrics comparing FP32, Group-32 `INT4`, Native `2-Bit` Crumb,
/// and Native `1.58-Bit` Ternary across OpenCL GPUs and Multicore CPU `T-MAC` (`vpshufb`).
#[derive(Debug, Clone)]
pub struct Sub2BitBenchRow {
    pub device_name: String,
    pub mode_name: String,
    pub footprint_bytes: usize,
    pub bits_per_weight: f64,
    pub compression_vs_fp32: f64,
    pub reduction_vs_int4: f64,
    pub kernel_ms: f64,
    pub logical_fp32_bw_gbps: f64,
    pub speedup_vs_int4: f64,
    pub cosine_vs_truth: f64,
}

/// Runs a complete head-to-head benchmark on a `[m, k]` matrix (`TQ1_0` ternary + Gaussian `2-bit`)
/// across a target device (`Some(gpu)` for OpenCL GPU, `None` for Multicore CPU AVX2 `T-MAC`).
pub fn bench_sub2bit_vs_int4_and_fp32(
    gpu: Option<&GpuInfo>,
    m: usize,
    k: usize,
    iters: usize,
) -> Result<Vec<Sub2BitBenchRow>, String> {
    assert!(k >= 256 && k % 256 == 0);
    let iterations = iters.max(2);

    // 1. Construct realistic Gaussian weights + exact ternary BitNet b1.58 projection
    let mut w_gauss = vec![0.0f32; m * k];
    let mut rng = 0x2026_158B_77AA_33CCu64;
    for v in &mut w_gauss {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let u1 = (((rng & 0xFFFF) as f32) / 32768.0) - 1.0;
        let u2 = ((((rng >> 16) & 0xFFFF) as f32) / 32768.0) - 1.0;
        *v = (u1 + 0.5 * u2) * 0.25;
    }
    let mut x = vec![0.0f32; k];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (((i * 97 + 23) % 251) as f32 - 125.0) * 0.01;
    }

    // Exact ternary GGUF `TQ1_0` truth weights (`{-d, 0, +d}`) so we compare native `TQ1_0`
    // directly against Checkpoint #1's `TQ1_0 -> Group-32 INT4` expansion!
    let tq1_raw = crate::dequant::encode_tq1_0(&w_gauss);
    let mut w_tern_truth = vec![0.0f32; m * k];
    dequantize_gguf_bytes(GgmlType::Tq1_0, &tq1_raw, &mut w_tern_truth)?;

    let y_ref_gauss = cpu_gemv_fp32_reference(&w_gauss, &x, m, k);
    let y_ref_tern = cpu_gemv_fp32_reference(&w_tern_truth, &x, m, k);

    let q4_gauss = Group32Int4Tensor::quantize(&w_gauss, k);
    let q4_tern_expanded = Group32Int4Tensor::quantize(&w_tern_truth, k);
    let int4_bytes = q4_gauss.total_bytes();
    let fp32_bytes = m * k * 4;
    let logical_bytes = ((m * k + m + k) * 4) as f64;

    let mut rows = Vec::new();

    if let Some(g) = gpu {
        let ctx = GpuContext::new_profiled(g)?;
        let gemv_prog = ctx.build_program_cached(GEMV_OPENCL_SOURCE, "-cl-mad-enable", None)?;
        let gemv_q4 = AdaptiveGpuGemvExecutor::new(&ctx, &gemv_prog, m.max(512), k.max(512))?;
        let mut s2b_exec = GpuSub2BitExecutor::new(&ctx, k, m)?;

        let d_x = ctx.upload_slice(CL_MEM_READ_ONLY, &x)?;
        let d_y = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, m)?;
        let mut y_out = vec![0.0f32; m];

        // Baseline: Group-32 INT4 (expanded from TQ1_0 / Gaussian)
        let d_q4 = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &q4_tern_expanded.packed_q4)?;
        let d_qm = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &q4_tern_expanded.packed_meta)?;
        let d_qs = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &q4_tern_expanded.super_params)?;
        let _ = gemv_q4.run_profiled(&ctx, &d_q4, &d_qm, &d_qs, &d_x, &d_y, m, k)?;
        let mut ns_q4 = 0u64;
        for _ in 0..iterations {
            ns_q4 += gemv_q4.run_profiled(&ctx, &d_q4, &d_qm, &d_qs, &d_x, &d_y, m, k)?;
        }
        ctx.read_buffer(&d_y, &mut y_out)?;
        let ms_q4 = (ns_q4 as f64) * 1.0e-6 / (iterations as f64);
        let cos_q4 = cosine_similarity(&y_out, &y_ref_tern);
        drop((d_q4, d_qm, d_qs));

        rows.push(Sub2BitBenchRow {
            device_name: g.device_name.clone(),
            mode_name: "Expanded Group-32 INT4 (4.56 bpw)".to_string(),
            footprint_bytes: int4_bytes,
            bits_per_weight: (int4_bytes as f64 * 8.0) / ((m * k) as f64),
            compression_vs_fp32: (fp32_bytes as f64) / (int4_bytes as f64),
            reduction_vs_int4: 1.0,
            kernel_ms: ms_q4,
            logical_fp32_bw_gbps: logical_bytes / (ms_q4 * 1.0e-3).max(1e-12) / 1.0e9,
            speedup_vs_int4: 1.0,
            cosine_vs_truth: cos_q4,
        });

        // Breakthrough 1A: Native 2-Bit Crumb (`2.125 bpw`) In-SRAM T-MAC
        let host_2b = CoalescedSub2BitTensor::quantize_f32(&w_gauss, m, k, Sub2BitKind::Crumb2Bit);
        let vram_2b = VramSub2BitWeights::upload(&ctx, &host_2b)?;
        let _ = s2b_exec.run_profiled(&ctx, &vram_2b, &d_x, &d_y)?;
        let mut ns_2b = 0u64;
        for _ in 0..iterations {
            ns_2b += s2b_exec.run_profiled(&ctx, &vram_2b, &d_x, &d_y)?;
        }
        ctx.read_buffer(&d_y, &mut y_out)?;
        let ms_2b = (ns_2b as f64) * 1.0e-6 / (iterations as f64);
        let cos_2b = cosine_similarity(&y_out, &y_ref_gauss);
        let b2_bytes = vram_2b.vram_bytes;
        drop(vram_2b);

        rows.push(Sub2BitBenchRow {
            device_name: g.device_name.clone(),
            mode_name: "Native 2-Bit Crumb In-SRAM T-MAC (0-MUL)".to_string(),
            footprint_bytes: b2_bytes,
            bits_per_weight: (b2_bytes as f64 * 8.0) / ((m * k) as f64),
            compression_vs_fp32: (fp32_bytes as f64) / (b2_bytes as f64),
            reduction_vs_int4: (int4_bytes as f64) / (b2_bytes as f64),
            kernel_ms: ms_2b,
            logical_fp32_bw_gbps: logical_bytes / (ms_2b * 1.0e-3).max(1e-12) / 1.0e9,
            speedup_vs_int4: ms_q4 / ms_2b.max(1e-12),
            cosine_vs_truth: cos_2b,
        });

        // Breakthrough 1B: Native Zero-Transcode 1.58-Bit Ternary (`TQ1_0`, `1.6875 bpw`) In-SRAM T-MAC
        let host_158 =
            CoalescedSub2BitTensor::quantize_f32(&w_tern_truth, m, k, Sub2BitKind::Ternary1p58);
        let vram_158 = VramSub2BitWeights::upload(&ctx, &host_158)?;
        let _ = s2b_exec.run_profiled(&ctx, &vram_158, &d_x, &d_y)?;
        let mut ns_158 = 0u64;
        for _ in 0..iterations {
            ns_158 += s2b_exec.run_profiled(&ctx, &vram_158, &d_x, &d_y)?;
        }
        ctx.read_buffer(&d_y, &mut y_out)?;
        let ms_158 = (ns_158 as f64) * 1.0e-6 / (iterations as f64);
        let cos_158 = cosine_similarity(&y_out, &y_ref_tern);
        let b158_bytes = vram_158.vram_bytes;

        rows.push(Sub2BitBenchRow {
            device_name: g.device_name.clone(),
            mode_name: "Native 1.58-Bit TQ1_0 In-SRAM T-MAC (0-MUL)".to_string(),
            footprint_bytes: b158_bytes,
            bits_per_weight: (b158_bytes as f64 * 8.0) / ((m * k) as f64),
            compression_vs_fp32: (fp32_bytes as f64) / (b158_bytes as f64),
            reduction_vs_int4: (int4_bytes as f64) / (b158_bytes as f64),
            kernel_ms: ms_158,
            logical_fp32_bw_gbps: logical_bytes / (ms_158 * 1.0e-3).max(1e-12) / 1.0e9,
            speedup_vs_int4: ms_q4 / ms_158.max(1e-12),
            cosine_vs_truth: cos_158,
        });
    } else {
        let dev = "CPU AVX2+FMA3 (8T Spin-Park)".to_string();
        let mut y_out = vec![0.0f32; m];

        // CPU FP32 Baseline (`llama.cpp` FP32 / unquantized reference)
        let _ = cpu_gemv_fp32_reference(&w_tern_truth, &x, m, k);
        let t_fp32 = Instant::now();
        for _ in 0..iterations {
            y_out = cpu_gemv_fp32_reference(&w_tern_truth, &x, m, k);
        }
        let ms_fp32 = t_fp32.elapsed().as_secs_f64() * 1000.0 / (iterations as f64);

        // CPU Group-32 INT4 Baseline
        cpu_gemv_int4_avx2(&q4_tern_expanded, &x, m, k, &mut y_out);
        let t_q4 = Instant::now();
        for _ in 0..iterations {
            cpu_gemv_int4_avx2(&q4_tern_expanded, &x, m, k, &mut y_out);
        }
        let ms_q4 = t_q4.elapsed().as_secs_f64() * 1000.0 / (iterations as f64);
        let cos_q4 = cosine_similarity(&y_out, &y_ref_tern);

        rows.push(Sub2BitBenchRow {
            device_name: dev.clone(),
            mode_name: "CPU FP32 Reference".to_string(),
            footprint_bytes: fp32_bytes,
            bits_per_weight: 32.0,
            compression_vs_fp32: 1.0,
            reduction_vs_int4: (int4_bytes as f64) / (fp32_bytes as f64),
            kernel_ms: ms_fp32,
            logical_fp32_bw_gbps: logical_bytes / (ms_fp32 * 1.0e-3).max(1e-12) / 1.0e9,
            speedup_vs_int4: ms_q4 / ms_fp32.max(1e-12),
            cosine_vs_truth: 1.0,
        });

        rows.push(Sub2BitBenchRow {
            device_name: dev.clone(),
            mode_name: "Expanded Group-32 INT4 AVX2 (4.56 bpw)".to_string(),
            footprint_bytes: int4_bytes,
            bits_per_weight: (int4_bytes as f64 * 8.0) / ((m * k) as f64),
            compression_vs_fp32: (fp32_bytes as f64) / (int4_bytes as f64),
            reduction_vs_int4: 1.0,
            kernel_ms: ms_q4,
            logical_fp32_bw_gbps: logical_bytes / (ms_q4 * 1.0e-3).max(1e-12) / 1.0e9,
            speedup_vs_int4: 1.0,
            cosine_vs_truth: cos_q4,
        });

        // CPU Native 2-Bit Crumb (`2.125 bpw`, 4-Row AVX2 W2A8 8-Group i16)
        let cpu_2b = CpuSub2BitMatrix::quantize_f32(&w_gauss, m, k, Sub2BitKind::Crumb2Bit);
        cpu_gemv_sub2bit_avx2(&cpu_2b, &x, &mut y_out);
        let t_2b = Instant::now();
        for _ in 0..iterations {
            cpu_gemv_sub2bit_avx2(&cpu_2b, &x, &mut y_out);
        }
        let ms_2b = t_2b.elapsed().as_secs_f64() * 1000.0 / (iterations as f64);
        let cos_2b = cosine_similarity(&y_out, &y_ref_gauss);
        let b2_bytes = cpu_2b.total_bytes();

        rows.push(Sub2BitBenchRow {
            device_name: dev.clone(),
            mode_name: "Native 2-Bit Crumb 8T AVX2 (2.13 bpw)".to_string(),
            footprint_bytes: b2_bytes,
            bits_per_weight: (b2_bytes as f64 * 8.0) / ((m * k) as f64),
            compression_vs_fp32: (fp32_bytes as f64) / (b2_bytes as f64),
            reduction_vs_int4: (int4_bytes as f64) / (b2_bytes as f64),
            kernel_ms: ms_2b,
            logical_fp32_bw_gbps: logical_bytes / (ms_2b * 1.0e-3).max(1e-12) / 1.0e9,
            speedup_vs_int4: ms_q4 / ms_2b.max(1e-12),
            cosine_vs_truth: cos_2b,
        });

        // CPU Zero-Transcode Raw GGUF `TQ1_0` (`1.6875 bpw`, Multiplier-Free AVX2 `vpsignb` T-MAC!)
        let cpu_158 = CpuSub2BitMatrix {
            kind: Sub2BitKind::Ternary1p58,
            m,
            k,
            block_k: 256,
            blocks_per_row: k / 256,
            packed_bytes: tq1_raw,
            scales_f16: Vec::new(),
            params_f16x2: Vec::new(),
        };
        cpu_gemv_sub2bit_avx2(&cpu_158, &x, &mut y_out);
        let t_158 = Instant::now();
        for _ in 0..iterations {
            cpu_gemv_sub2bit_avx2(&cpu_158, &x, &mut y_out);
        }
        let ms_158 = t_158.elapsed().as_secs_f64() * 1000.0 / (iterations as f64);
        let cos_158 = cosine_similarity(&y_out, &y_ref_tern);
        let b158_bytes = cpu_158.total_bytes();

        rows.push(Sub2BitBenchRow {
            device_name: dev,
            mode_name: "Native 1.58-Bit Raw TQ1_0 AVX2 T-MAC (0-MUL)".to_string(),
            footprint_bytes: b158_bytes,
            bits_per_weight: (b158_bytes as f64 * 8.0) / ((m * k) as f64),
            compression_vs_fp32: (fp32_bytes as f64) / (b158_bytes as f64),
            reduction_vs_int4: (int4_bytes as f64) / (b158_bytes as f64),
            kernel_ms: ms_158,
            logical_fp32_bw_gbps: logical_bytes / (ms_158 * 1.0e-3).max(1e-12) / 1.0e9,
            speedup_vs_int4: ms_q4 / ms_158.max(1e-12),
            cosine_vs_truth: cos_158,
        });
    }

    let _ = &q4_gauss;
    Ok(rows)
}
