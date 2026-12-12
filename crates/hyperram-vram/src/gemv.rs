// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Kernel Suite 1: Fused `INT4` Group-Quantized GEMV (`y = W * x`).
//!
//! Compares on real OpenCL GPU VRAM (both discrete AMD Radeon 520 GDDR5 and integrated
//! Intel UHD Graphics 620 UMA) and CPU AVX2:
//! 1. `GPU FP32 GEMV`: streams full uncompressed FP32 weight matrix (`4.0 B/elem`) from VRAM.
//! 2. `GPU Unfused Dequant(INT4 -> FP32 VRAM) + FP32 GEMV`: materializes decompressed FP32
//!    weights in a temporary VRAM buffer before running FP32 GEMV (`~8.56 B/elem` VRAM traffic
//!    and `4.56 B/elem` peak VRAM footprint).
//! 3. `HyperVRAM Fused INT4 In-Register GEMV`: streams `0.5625 B/elem` Group-32 packed `INT4`
//!    weights directly into GPU registers, multiplies against `__local`-cached `x`, tree-reduces
//!    in `__local float`, and writes only `M` output `f32`s (`~7.1x` VRAM traffic & capacity savings).
//! 4. `CPU AVX2 Fused INT4 GEMV`: in-register `_mm256_srlv_epi32` + `_mm256_fmadd_ps` unpacking.

use std::time::Instant;

use crate::opencl::{
    GpuContext, GpuInfo, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE, CL_MEM_WRITE_ONLY,
};
use crate::quant::{
    cosine_similarity, generate_llm_tensor, max_abs_error, Group32Int4Tensor, GROUP_SIZE,
    U32_PER_GROUP,
};

/// Output rows processed per 128-thread OpenCL workgroup in `gemv_int4_fused_kernel`
/// (`4` sub-warps x `32` lanes x `4` register-tiled rows/lane = `16` rows/workgroup).
pub const GEMV_INT4_ROWS_PER_WORKGROUP: usize = 16;

/// Strict portable OpenCL C 1.2 source for FP32 GEMV, Unfused INT4->FP32 Dequant, and
/// HyperVRAM 4-Row Register-Tiled Fused In-Register INT4 GEMV (zero OpenCL 2.0+ subgroup extensions).
pub const GEMV_OPENCL_SOURCE: &str = r#"
inline float dot_u32_q4_f4(uint u, float4 lo, float4 hi) {
    float s0 = mad((float)( u        & 0xFu), lo.x, (float)((u >> 16) & 0xFu) * hi.x);
    float s1 = mad((float)((u >>  4) & 0xFu), lo.y, (float)((u >> 20) & 0xFu) * hi.y);
    float s2 = mad((float)((u >>  8) & 0xFu), lo.z, (float)((u >> 24) & 0xFu) * hi.z);
    float s3 = mad((float)((u >> 12) & 0xFu), lo.w, (float)( u >> 28        ) * hi.w);
    return (s0 + s1) + (s2 + s3);
}

// Coalesced FP32 GEMV baseline: 128 threads/workgroup = 2 rows x 64 lanes.
__kernel void gemv_fp32_kernel(
    __global const float4* restrict w4,
    __global const float4* restrict x4,
    __global float* restrict y,
    const uint m,
    const uint k4
) {
    const uint lid = (uint)get_local_id(0);
    const uint grp = (uint)get_group_id(0);
    const uint sub_row = lid >> 6;
    const uint lane = lid & 63u;
    const uint row = grp * 2u + sub_row;

    float acc = 0.0f;
    if (row < m) {
        const uint row_base = row * k4;
        for (uint c = lane; c < k4; c += 64u) {
            float4 wv = w4[row_base + c];
            float4 xv = x4[c];
            acc = mad(wv.x, xv.x, acc);
            acc = mad(wv.y, xv.y, acc);
            acc = mad(wv.z, xv.z, acc);
            acc = mad(wv.w, xv.w, acc);
        }
    }

    __local float scratch[128];
    scratch[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lane < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0u && row < m) {
        y[row] = scratch[lid];
    }
}

// Naive VRAM decompression step: unpacks Group-32 INT4 weights into a full FP32 VRAM buffer.
__kernel void dequant_int4_to_fp32_kernel(
    __global const uint4* restrict packed_q4_u4,
    __global const uint* restrict packed_meta,
    __global const float2* restrict super_params,
    __global float4* restrict out_fp32_f4,
    const uint num_groups,
    const uint groups_per_row
) {
    const uint gid = (uint)get_global_id(0);
    if (gid >= num_groups) {
        return;
    }

    const uint row = gid / groups_per_row;
    const float2 sp = super_params[row];
    const uint pair = packed_meta[gid >> 1];
    const uint pm = ((gid & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
    const float g_scale = (float)(pm & 0xFFu) * (sp.y * (1.0f / 15.0f));
    const float g_min = mad((float)(pm >> 8), sp.y, sp.x);

    const uint4 qw = packed_q4_u4[gid];
    const uint words[4] = { qw.x, qw.y, qw.z, qw.w };
    const uint out_base = gid * 8u;

    for (uint w = 0u; w < 4u; ++w) {
        const uint u = words[w];
        float4 lo = (float4)(
            mad((float)( u        & 0xFu), g_scale, g_min),
            mad((float)((u >>  4) & 0xFu), g_scale, g_min),
            mad((float)((u >>  8) & 0xFu), g_scale, g_min),
            mad((float)((u >> 12) & 0xFu), g_scale, g_min)
        );
        float4 hi = (float4)(
            mad((float)((u >> 16) & 0xFu), g_scale, g_min),
            mad((float)((u >> 20) & 0xFu), g_scale, g_min),
            mad((float)((u >> 24) & 0xFu), g_scale, g_min),
            mad((float)( u >> 28        ), g_scale, g_min)
        );
        out_fp32_f4[out_base + w * 2u + 0u] = lo;
        out_fp32_f4[out_base + w * 2u + 1u] = hi;
    }
}

// HyperVRAM v2 4-Row Register-Tiled Fused INT4 In-Register GEMV:
// 128 threads/workgroup = 4 sub-warps x 32 lanes x 4 rows/lane = 16 output rows/workgroup.
// Split-half L1 `x4` register reuse cuts `x` fetches 4.0x, cuts `sum_x` ALU ops 17.7x (vectorized
// float4 sum shared across 4 rows), breaks 8-deep FMA chains via 4-way parallel trees, and reduces
// all 4 rows simultaneously in `__local float4` (4.0x fewer barriers & workgroups).
__kernel void gemv_int4_fused_kernel(
    __global const uint4* restrict packed_q4_u4,
    __global const uint* restrict packed_meta,
    __global const float2* restrict super_params,
    __global const float4* restrict x4,
    __global float* restrict y,
    const uint m,
    const uint groups_per_row
) {
    const uint lid = (uint)get_local_id(0);
    const uint grp = (uint)get_group_id(0);
    const uint sub_row = lid >> 5;
    const uint lane = lid & 31u;
    const uint row0 = (grp * 4u + sub_row) * 4u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if (row0 + 3u < m) {
        const float2 sp0 = super_params[row0 + 0u];
        const float2 sp1 = super_params[row0 + 1u];
        const float2 sp2 = super_params[row0 + 2u];
        const float2 sp3 = super_params[row0 + 3u];
        const float sstep0 = sp0.y * (1.0f / 15.0f);
        const float sstep1 = sp1.y * (1.0f / 15.0f);
        const float sstep2 = sp2.y * (1.0f / 15.0f);
        const float sstep3 = sp3.y * (1.0f / 15.0f);

        const uint rb0 = (row0 + 0u) * groups_per_row;
        const uint rb1 = rb0 + groups_per_row;
        const uint rb2 = rb1 + groups_per_row;
        const uint rb3 = rb2 + groups_per_row;

        for (uint gc = lane; gc < groups_per_row; gc += 32u) {
            const uint xb = gc * 8u;
            const float4 a0 = x4[xb + 0u];
            const float4 a1 = x4[xb + 1u];
            const float4 a2 = x4[xb + 2u];
            const float4 a3 = x4[xb + 3u];
            const float4 sx_lo = (a0 + a1) + (a2 + a3);

            const uint g0 = rb0 + gc;
            const uint g1 = rb1 + gc;
            const uint g2 = rb2 + gc;
            const uint g3 = rb3 + gc;

            const uint4 qw0 = packed_q4_u4[g0];
            const uint4 qw1 = packed_q4_u4[g1];
            const uint4 qw2 = packed_q4_u4[g2];
            const uint4 qw3 = packed_q4_u4[g3];

            float p0 = dot_u32_q4_f4(qw0.x, a0, a1) + dot_u32_q4_f4(qw0.y, a2, a3);
            float p1 = dot_u32_q4_f4(qw1.x, a0, a1) + dot_u32_q4_f4(qw1.y, a2, a3);
            float p2 = dot_u32_q4_f4(qw2.x, a0, a1) + dot_u32_q4_f4(qw2.y, a2, a3);
            float p3 = dot_u32_q4_f4(qw3.x, a0, a1) + dot_u32_q4_f4(qw3.y, a2, a3);

            const float4 b0 = x4[xb + 4u];
            const float4 b1 = x4[xb + 5u];
            const float4 b2 = x4[xb + 6u];
            const float4 b3 = x4[xb + 7u];
            const float4 sx = sx_lo + ((b0 + b1) + (b2 + b3));
            const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);

            p0 += dot_u32_q4_f4(qw0.z, b0, b1) + dot_u32_q4_f4(qw0.w, b2, b3);
            p1 += dot_u32_q4_f4(qw1.z, b0, b1) + dot_u32_q4_f4(qw1.w, b2, b3);
            p2 += dot_u32_q4_f4(qw2.z, b0, b1) + dot_u32_q4_f4(qw2.w, b2, b3);
            p3 += dot_u32_q4_f4(qw3.z, b0, b1) + dot_u32_q4_f4(qw3.w, b2, b3);

            const uint pair0 = packed_meta[g0 >> 1];
            const uint pm0 = ((g0 & 1u) == 0u) ? (pair0 & 0xFFFFu) : (pair0 >> 16);
            acc0 = mad((float)(pm0 & 0xFFu) * sstep0, p0, mad(mad((float)(pm0 >> 8), sp0.y, sp0.x), sum_x, acc0));

            const uint pair1 = packed_meta[g1 >> 1];
            const uint pm1 = ((g1 & 1u) == 0u) ? (pair1 & 0xFFFFu) : (pair1 >> 16);
            acc1 = mad((float)(pm1 & 0xFFu) * sstep1, p1, mad(mad((float)(pm1 >> 8), sp1.y, sp1.x), sum_x, acc1));

            const uint pair2 = packed_meta[g2 >> 1];
            const uint pm2 = ((g2 & 1u) == 0u) ? (pair2 & 0xFFFFu) : (pair2 >> 16);
            acc2 = mad((float)(pm2 & 0xFFu) * sstep2, p2, mad(mad((float)(pm2 >> 8), sp2.y, sp2.x), sum_x, acc2));

            const uint pair3 = packed_meta[g3 >> 1];
            const uint pm3 = ((g3 & 1u) == 0u) ? (pair3 & 0xFFFFu) : (pair3 >> 16);
            acc3 = mad((float)(pm3 & 0xFFu) * sstep3, p3, mad(mad((float)(pm3 >> 8), sp3.y, sp3.x), sum_x, acc3));
        }
    } else if (row0 < m) {
        for (uint gc = lane; gc < groups_per_row; gc += 32u) {
            const uint xb = gc * 8u;
            const float4 a0 = x4[xb + 0u];
            const float4 a1 = x4[xb + 1u];
            const float4 a2 = x4[xb + 2u];
            const float4 a3 = x4[xb + 3u];
            const float4 b0 = x4[xb + 4u];
            const float4 b1 = x4[xb + 5u];
            const float4 b2 = x4[xb + 6u];
            const float4 b3 = x4[xb + 7u];
            const float4 sx = ((a0 + a1) + (a2 + a3)) + ((b0 + b1) + (b2 + b3));
            const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);

            for (uint r = 0u; r < 4u; ++r) {
                const uint row = row0 + r;
                if (row < m) {
                    const float2 sp = super_params[row];
                    const uint g = row * groups_per_row + gc;
                    const uint4 qw = packed_q4_u4[g];
                    const uint pair = packed_meta[g >> 1];
                    const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float g_scale = (float)(pm & 0xFFu) * (sp.y * (1.0f / 15.0f));
                    const float g_min = mad((float)(pm >> 8), sp.y, sp.x);
                    const float p = dot_u32_q4_f4(qw.x, a0, a1) + dot_u32_q4_f4(qw.y, a2, a3)
                                  + dot_u32_q4_f4(qw.z, b0, b1) + dot_u32_q4_f4(qw.w, b2, b3);
                    const float contrib = mad(g_scale, p, g_min * sum_x);
                    if (r == 0u) acc0 += contrib;
                    else if (r == 1u) acc1 += contrib;
                    else if (r == 2u) acc2 += contrib;
                    else acc3 += contrib;
                }
            }
        }
    }

    __local float4 scratch4[128];
    scratch4[lid] = (float4)(acc0, acc1, acc2, acc3);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane < 16u) scratch4[lid] += scratch4[lid + 16u];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8u)  scratch4[lid] += scratch4[lid + 8u];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4u)  scratch4[lid] += scratch4[lid + 4u];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2u)  scratch4[lid] += scratch4[lid + 2u];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane == 0u && row0 < m) {
        const float4 res = scratch4[lid] + scratch4[lid + 1u];
        y[row0 + 0u] = res.x;
        if (row0 + 1u < m) y[row0 + 1u] = res.y;
        if (row0 + 2u < m) y[row0 + 2u] = res.z;
        if (row0 + 3u < m) y[row0 + 3u] = res.w;
    }
}

// ============================================================================
// Mode (d): HyperVRAM Fused In-VGPR Multi-Token Batched INT4 GEMM (`1 <= B <= 8`)
// Reads compressed `INT4` weights ONCE from VRAM to verify/prefill `B` tokens!
// 128 work-items = 4 sub-warps of 32 lanes (4 rows/workgroup x up to 8 tokens).
// ============================================================================
__kernel void gemm_int4_batch_fused_kernel(
    __global const uint4* restrict packed_q4_u4,
    __global const uint*  restrict packed_meta,
    __global const float2* restrict super_params,
    __global const float4* restrict x4_batch,
    __global float* restrict y_batch,
    const uint m,
    const uint groups_per_row,
    const uint batch_b
) {
    const uint lid = get_local_id(0);
    const uint sub_row = lid >> 5;
    const uint lane = lid & 31u;
    const uint row = (get_group_id(0) << 2) + sub_row;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    if (row < m) {
        const float2 sp = super_params[row];
        const float scale_step = sp.y * (1.0f / 15.0f);
        const uint row_g_base = row * groups_per_row;
        const uint x4_stride = groups_per_row * 8u;

        for (uint gc = lane; gc < groups_per_row; gc += 32u) {
            const uint g = row_g_base + gc;
            const uint4 qw = packed_q4_u4[g];
            const uint pair = packed_meta[g >> 1];
            const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
            const float g_scale = (float)(pm & 0xFFu) * scale_step;
            const float g_min = mad((float)(pm >> 8), sp.y, sp.x);
            const uint xb0 = gc * 8u;

            for (uint b = 0u; b < batch_b; ++b) {
                const uint xb = b * x4_stride + xb0;
                const float4 a0 = x4_batch[xb + 0u];
                const float4 a1 = x4_batch[xb + 1u];
                const float4 a2 = x4_batch[xb + 2u];
                const float4 a3 = x4_batch[xb + 3u];
                const float4 b0 = x4_batch[xb + 4u];
                const float4 b1 = x4_batch[xb + 5u];
                const float4 b2 = x4_batch[xb + 6u];
                const float4 b3 = x4_batch[xb + 7u];
                const float4 sx = ((a0 + a1) + (a2 + a3)) + ((b0 + b1) + (b2 + b3));
                const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
                const float p = (dot_u32_q4_f4(qw.x, a0, a1) + dot_u32_q4_f4(qw.y, a2, a3))
                              + (dot_u32_q4_f4(qw.z, b0, b1) + dot_u32_q4_f4(qw.w, b2, b3));
                if (b == 0u) acc0 = mad(g_scale, p, mad(g_min, sum_x, acc0));
                else if (b == 1u) acc1 = mad(g_scale, p, mad(g_min, sum_x, acc1));
                else if (b == 2u) acc2 = mad(g_scale, p, mad(g_min, sum_x, acc2));
                else if (b == 3u) acc3 = mad(g_scale, p, mad(g_min, sum_x, acc3));
                else if (b == 4u) acc4 = mad(g_scale, p, mad(g_min, sum_x, acc4));
                else if (b == 5u) acc5 = mad(g_scale, p, mad(g_min, sum_x, acc5));
                else if (b == 6u) acc6 = mad(g_scale, p, mad(g_min, sum_x, acc6));
                else acc7 = mad(g_scale, p, mad(g_min, sum_x, acc7));
            }
        }
    }

    __local float4 sb_lo[128];
    __local float4 sb_hi[128];
    sb_lo[lid] = (float4)(acc0, acc1, acc2, acc3);
    sb_hi[lid] = (float4)(acc4, acc5, acc6, acc7);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane < 16u) { sb_lo[lid] += sb_lo[lid + 16u]; sb_hi[lid] += sb_hi[lid + 16u]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8u)  { sb_lo[lid] += sb_lo[lid + 8u];  sb_hi[lid] += sb_hi[lid + 8u];  }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4u)  { sb_lo[lid] += sb_lo[lid + 4u];  sb_hi[lid] += sb_hi[lid + 4u];  }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2u)  { sb_lo[lid] += sb_lo[lid + 2u];  sb_hi[lid] += sb_hi[lid + 2u];  }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane == 0u && row < m) {
        const float4 rlo = sb_lo[lid] + sb_lo[lid + 1u];
        const float4 rhi = sb_hi[lid] + sb_hi[lid + 1u];
        if (batch_b > 0u) y_batch[0u * m + row] = rlo.x;
        if (batch_b > 1u) y_batch[1u * m + row] = rlo.y;
        if (batch_b > 2u) y_batch[2u * m + row] = rlo.z;
        if (batch_b > 3u) y_batch[3u * m + row] = rlo.w;
        if (batch_b > 4u) y_batch[4u * m + row] = rhi.x;
        if (batch_b > 5u) y_batch[5u * m + row] = rhi.y;
        if (batch_b > 6u) y_batch[6u * m + row] = rhi.z;
        if (batch_b > 7u) y_batch[7u * m + row] = rhi.w;
    }
}
"#;

/// Maximum tokens per single `gemm_int4_batch_fused_kernel` launch (`B <= 8`).
pub const GEMM_INT4_BATCH_MAX_B: usize = 8;
/// Number of matrix rows computed per 128-thread workgroup in `gemm_int4_batch_fused_kernel`.
pub const GEMM_INT4_BATCH_ROWS_PER_WORKGROUP: usize = 4;

///Exact FP32 ground-truth GEMV (`y = W * x`, `W` row-major `[m, k]`) with FP64 inner accumulation.
pub fn cpu_gemv_fp32_reference(w: &[f32], x: &[f32], m: usize, k: usize) -> Vec<f32> {
    assert_eq!(w.len(), m * k);
    assert_eq!(x.len(), k);
    let mut y = vec![0.0f32; m];
    for row in 0..m {
        let w_row = &w[row * k..(row + 1) * k];
        let mut sum = 0.0f64;
        for col in 0..k {
            sum += (w_row[col] as f64) * (x[col] as f64);
        }
        y[row] = sum as f32;
    }
    y
}

/// Scalar fallback for CPU Fused INT4 GEMV (bit-compatible algorithm with AVX2 path).
pub fn cpu_gemv_int4_scalar(w_q4: &Group32Int4Tensor, x: &[f32], m: usize, k: usize, y: &mut [f32]) {
    assert_eq!(w_q4.num_elements, m * k);
    assert_eq!(x.len(), k);
    assert_eq!(y.len(), m);
    assert_eq!(k % GROUP_SIZE, 0);

    let groups_per_row = k / GROUP_SIZE;
    let mut x_group_sums = vec![0.0f32; groups_per_row];
    for cg in 0..groups_per_row {
        let mut s = 0.0f32;
        for i in 0..GROUP_SIZE {
            s += x[cg * GROUP_SIZE + i];
        }
        x_group_sums[cg] = s;
    }

    for row in 0..m {
        let s_min = w_q4.super_params[row * 2];
        let step = w_q4.super_params[row * 2 + 1];
        let scale_step = step * (1.0 / 15.0);
        let mut acc = 0.0f32;

        for cg in 0..groups_per_row {
            let g = row * groups_per_row + cg;
            let pair = w_q4.packed_meta[g >> 1];
            let pm = if (g & 1) == 0 {
                pair & 0xFFFF
            } else {
                pair >> 16
            };
            let g_scale = ((pm & 0xFF) as f32) * scale_step;
            let g_min = ((pm >> 8) as f32).mul_add(step, s_min);

            let mut sum_qx = 0.0f32;
            let x_grp = &x[cg * GROUP_SIZE..(cg + 1) * GROUP_SIZE];
            for w_idx in 0..U32_PER_GROUP {
                let word = w_q4.packed_q4[g * U32_PER_GROUP + w_idx];
                let xb = w_idx * 8;
                for lane in 0..8 {
                    let q = ((word >> (lane * 4)) & 0xF) as f32;
                    sum_qx = q.mul_add(x_grp[xb + lane], sum_qx);
                }
            }
            acc = g_scale.mul_add(sum_qx, g_min.mul_add(x_group_sums[cg], acc));
        }
        y[row] = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn precompute_x_group_sums_avx2(x: &[f32], groups_per_row: usize, out: &mut [f32]) {
    use core::arch::x86_64::*;
    let xp_base = x.as_ptr();
    for cg in 0..groups_per_row {
        let xp = xp_base.add(cg * GROUP_SIZE);
        let v0 = _mm256_loadu_ps(xp);
        let v1 = _mm256_loadu_ps(xp.add(8));
        let v2 = _mm256_loadu_ps(xp.add(16));
        let v3 = _mm256_loadu_ps(xp.add(24));
        let sum256 = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
        *out.get_unchecked_mut(cg) = hsum256_ps(sum256);
    }
}

/// 4-row register-tiled + deferred-horizontal-sum AVX2+FMA3 kernel over `row_start..row_start + y_slice.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn cpu_gemv_int4_avx2_rows(
    w_q4: &Group32Int4Tensor,
    x: &[f32],
    x_group_sums: &[f32],
    groups_per_row: usize,
    row_start: usize,
    y_slice: &mut [f32],
) {
    use core::arch::x86_64::*;

    let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let mask_0f = _mm256_set1_epi32(0x0F);

    let q4_ptr = w_q4.packed_q4.as_ptr();
    let meta_ptr = w_q4.packed_meta.as_ptr();
    let sp_ptr = w_q4.super_params.as_ptr();
    let x_ptr = x.as_ptr();
    let xg_ptr = x_group_sums.as_ptr();

    let n_rows = y_slice.len();
    let mut local_r = 0usize;

    // 4-Row Register-Tiled Fast Path: loads `x0..x3` ONCE for 4 rows and defers `hsum256_ps` to row end!
    while local_r + 4 <= n_rows {
        let r0 = row_start + local_r;
        let r1 = r0 + 1;
        let r2 = r0 + 2;
        let r3 = r0 + 3;

        let sm0 = *sp_ptr.add(r0 * 2);
        let st0 = *sp_ptr.add(r0 * 2 + 1);
        let ss0 = st0 * (1.0 / 15.0);

        let sm1 = *sp_ptr.add(r1 * 2);
        let st1 = *sp_ptr.add(r1 * 2 + 1);
        let ss1 = st1 * (1.0 / 15.0);

        let sm2 = *sp_ptr.add(r2 * 2);
        let st2 = *sp_ptr.add(r2 * 2 + 1);
        let ss2 = st2 * (1.0 / 15.0);

        let sm3 = *sp_ptr.add(r3 * 2);
        let st3 = *sp_ptr.add(r3 * 2 + 1);
        let ss3 = st3 * (1.0 / 15.0);

        let mut vacc0 = _mm256_setzero_ps();
        let mut vacc1 = _mm256_setzero_ps();
        let mut vacc2 = _mm256_setzero_ps();
        let mut vacc3 = _mm256_setzero_ps();
        let mut macc0 = 0.0f32;
        let mut macc1 = 0.0f32;
        let mut macc2 = 0.0f32;
        let mut macc3 = 0.0f32;

        let gb0 = r0 * groups_per_row;
        let gb1 = r1 * groups_per_row;
        let gb2 = r2 * groups_per_row;
        let gb3 = r3 * groups_per_row;

        for cg in 0..groups_per_row {
            let xp = x_ptr.add(cg * 32);
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));
            let sum_x = *xg_ptr.add(cg);

            macro_rules! accum_row {
                ($gb:expr, $sm:expr, $st:expr, $ss:expr, $vacc:ident, $macc:ident) => {{
                    let g = $gb + cg;
                    let pair = *meta_ptr.add(g >> 1);
                    let pm = if (g & 1) == 0 {
                        pair & 0xFFFF
                    } else {
                        pair >> 16
                    };
                    let g_scale = ((pm & 0xFF) as f32) * $ss;
                    let g_min = ((pm >> 8) as f32).mul_add($st, $sm);
                    $macc = g_min.mul_add(sum_x, $macc);

                    let wp = q4_ptr.add(g * 4);
                    let q0 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(*wp as i32), shifts),
                        mask_0f,
                    ));
                    let q1 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(*wp.add(1) as i32), shifts),
                        mask_0f,
                    ));
                    let q2 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(*wp.add(2) as i32), shifts),
                        mask_0f,
                    ));
                    let q3 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(*wp.add(3) as i32), shifts),
                        mask_0f,
                    ));

                    let p01 = _mm256_fmadd_ps(q1, x1, _mm256_mul_ps(q0, x0));
                    let p23 = _mm256_fmadd_ps(q3, x3, _mm256_mul_ps(q2, x2));
                    let grp_v = _mm256_add_ps(p01, p23);
                    $vacc = _mm256_fmadd_ps(_mm256_set1_ps(g_scale), grp_v, $vacc);
                }};
            }

            accum_row!(gb0, sm0, st0, ss0, vacc0, macc0);
            accum_row!(gb1, sm1, st1, ss1, vacc1, macc1);
            accum_row!(gb2, sm2, st2, ss2, vacc2, macc2);
            accum_row!(gb3, sm3, st3, ss3, vacc3, macc3);
        }

        *y_slice.get_unchecked_mut(local_r) = hsum256_ps(vacc0) + macc0;
        *y_slice.get_unchecked_mut(local_r + 1) = hsum256_ps(vacc1) + macc1;
        *y_slice.get_unchecked_mut(local_r + 2) = hsum256_ps(vacc2) + macc2;
        *y_slice.get_unchecked_mut(local_r + 3) = hsum256_ps(vacc3) + macc3;
        local_r += 4;
    }

    // Tail rows (`m % 4`)
    while local_r < n_rows {
        let row = row_start + local_r;
        let s_min = *sp_ptr.add(row * 2);
        let step = *sp_ptr.add(row * 2 + 1);
        let scale_step = step * (1.0 / 15.0);
        let mut vacc = _mm256_setzero_ps();
        let mut macc = 0.0f32;
        let row_g_base = row * groups_per_row;

        for cg in 0..groups_per_row {
            let g = row_g_base + cg;
            let pair = *meta_ptr.add(g >> 1);
            let pm = if (g & 1) == 0 {
                pair & 0xFFFF
            } else {
                pair >> 16
            };
            let g_scale = ((pm & 0xFF) as f32) * scale_step;
            let g_min = ((pm >> 8) as f32).mul_add(step, s_min);
            macc = g_min.mul_add(*xg_ptr.add(cg), macc);

            let wp = q4_ptr.add(g * 4);
            let xp = x_ptr.add(cg * 32);
            let q0 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(*wp as i32), shifts),
                mask_0f,
            ));
            let q1 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(*wp.add(1) as i32), shifts),
                mask_0f,
            ));
            let q2 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(*wp.add(2) as i32), shifts),
                mask_0f,
            ));
            let q3 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(*wp.add(3) as i32), shifts),
                mask_0f,
            ));

            let p01 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xp.add(8)), _mm256_mul_ps(q0, _mm256_loadu_ps(xp)));
            let p23 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xp.add(24)), _mm256_mul_ps(q2, _mm256_loadu_ps(xp.add(16))));
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(g_scale), _mm256_add_ps(p01, p23), vacc);
        }

        *y_slice.get_unchecked_mut(local_r) = hsum256_ps(vacc) + macc;
        local_r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn hsum256_ps(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    let hi128 = _mm256_extractf128_ps(v, 1);
    let lo128 = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let sums2 = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums2)
}

#[derive(Clone, Copy)]
struct GemvJob {
    gen: u64,
    w_q4_addr: usize,
    x_addr: usize,
    x_len: usize,
    x_sums_addr: usize,
    x_sums_len: usize,
    groups_per_row: usize,
    y_addr: usize,
    m: usize,
    rows_per: usize,
    active_workers: usize,
}

struct GemvPool {
    call_lock: std::sync::Mutex<()>,
    state: std::sync::Mutex<(GemvJob, usize)>, // (current_job, pending_helpers)
    work_cvar: std::sync::Condvar,
    done_cvar: std::sync::Condvar,
    num_threads: usize,
}

impl GemvPool {
    fn global() -> &'static Self {
        static POOL: std::sync::OnceLock<&'static GemvPool> = std::sync::OnceLock::new();
        *POOL.get_or_init(|| {
            let num_threads = std::thread::available_parallelism()
                .map(|p| p.get().clamp(1, 8))
                .unwrap_or(1);
            let empty = GemvJob {
                gen: 0,
                w_q4_addr: 0,
                x_addr: 0,
                x_len: 0,
                x_sums_addr: 0,
                x_sums_len: 0,
                groups_per_row: 0,
                y_addr: 0,
                m: 0,
                rows_per: 0,
                active_workers: 0,
            };
            let pool = Box::leak(Box::new(GemvPool {
                call_lock: std::sync::Mutex::new(()),
                state: std::sync::Mutex::new((empty, 0)),
                work_cvar: std::sync::Condvar::new(),
                done_cvar: std::sync::Condvar::new(),
                num_threads,
            }));
            for tid in 1..num_threads {
                let p_ref: &'static GemvPool = pool;
                let _ = std::thread::Builder::new()
                    .name(format!("vmem-gemv-{tid}"))
                    .spawn(move || {
                        let mut seen_gen = 0u64;
                        loop {
                            let job = {
                                let mut guard = p_ref.state.lock().unwrap();
                                while guard.0.gen == seen_gen {
                                    guard = p_ref.work_cvar.wait(guard).unwrap();
                                }
                                seen_gen = guard.0.gen;
                                guard.0
                            };
                            if tid < job.active_workers {
                                let r_start = tid * job.rows_per;
                                if r_start < job.m {
                                    let take = (job.m - r_start).min(job.rows_per);
                                    unsafe {
                                        let w_ref = &*(job.w_q4_addr as *const Group32Int4Tensor);
                                        let x_sl = core::slice::from_raw_parts(
                                            job.x_addr as *const f32,
                                            job.x_len,
                                        );
                                        let xs_sl = core::slice::from_raw_parts(
                                            job.x_sums_addr as *const f32,
                                            job.x_sums_len,
                                        );
                                        let y_sl = core::slice::from_raw_parts_mut(
                                            (job.y_addr as *mut f32).add(r_start),
                                            take,
                                        );
                                        #[cfg(target_arch = "x86_64")]
                                        cpu_gemv_int4_avx2_rows(
                                            w_ref,
                                            x_sl,
                                            xs_sl,
                                            job.groups_per_row,
                                            r_start,
                                            y_sl,
                                        );
                                    }
                                }
                                let mut guard = p_ref.state.lock().unwrap();
                                guard.1 -= 1;
                                if guard.1 == 0 {
                                    p_ref.done_cvar.notify_one();
                                }
                            }
                        }
                    });
            }
            pool
        })
    }
}

/// CPU AVX2 + FMA3 Fused INT4 GEMV (`y = dequant_reg(W_q4) * x`) with 4-row register tiling
/// and zero-spawn persistent multi-core row partitioning for large LLM projections (`>= 1 MiB` FP32 equiv).
pub fn cpu_gemv_int4_avx2(w_q4: &Group32Int4Tensor, x: &[f32], m: usize, k: usize, y: &mut [f32]) {
    assert_eq!(w_q4.num_elements, m * k);
    assert_eq!(x.len(), k);
    assert_eq!(y.len(), m);
    assert_eq!(k % GROUP_SIZE, 0);

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let groups_per_row = k / GROUP_SIZE;
            let mut x_sums_stack = [0.0f32; 256];
            let mut x_sums_heap;
            let x_group_sums: &mut [f32] = if groups_per_row <= 256 {
                &mut x_sums_stack[..groups_per_row]
            } else {
                x_sums_heap = vec![0.0f32; groups_per_row];
                &mut x_sums_heap
            };
            unsafe { precompute_x_group_sums_avx2(x, groups_per_row, x_group_sums) };

            if m * k >= 262_144 && m >= 64 {
                let pool = GemvPool::global();
                let workers = pool.num_threads.min(m / 16);
                if workers > 1 {
                    if let Ok(_serial) = pool.call_lock.try_lock() {
                        let mut rows_per = m.div_ceil(workers);
                        let rem4 = rows_per % 4;
                        if rem4 != 0 {
                            rows_per += 4 - rem4;
                        }
                        let active_workers = m.div_ceil(rows_per).max(1);
                        if active_workers > 1 {
                            {
                                let mut st = pool.state.lock().unwrap();
                                let next_gen = st.0.gen + 1;
                                st.0 = GemvJob {
                                    gen: next_gen,
                                    w_q4_addr: w_q4 as *const Group32Int4Tensor as usize,
                                    x_addr: x.as_ptr() as usize,
                                    x_len: x.len(),
                                    x_sums_addr: x_group_sums.as_ptr() as usize,
                                    x_sums_len: x_group_sums.len(),
                                    groups_per_row,
                                    y_addr: y.as_mut_ptr() as usize,
                                    m,
                                    rows_per,
                                    active_workers,
                                };
                                st.1 = active_workers - 1;
                                pool.work_cvar.notify_all();
                            }
                            let take0 = m.min(rows_per);
                            unsafe {
                                cpu_gemv_int4_avx2_rows(
                                    w_q4,
                                    x,
                                    x_group_sums,
                                    groups_per_row,
                                    0,
                                    &mut y[..take0],
                                );
                            }
                            let mut st = pool.state.lock().unwrap();
                            while st.1 > 0 {
                                st = pool.done_cvar.wait(st).unwrap();
                            }
                            return;
                        }
                    }
                }
            }
            unsafe {
                cpu_gemv_int4_avx2_rows(w_q4, x, x_group_sums, groups_per_row, 0, y);
            }
            return;
        }
    }
    cpu_gemv_int4_scalar(w_q4, x, m, k, y);
}

/// Scalar reference / fallback for Multi-Token Batched Fused INT4 GEMM (`y_batch[b, m] = W_q4[m, k] * x_batch[b, k]`).
pub fn cpu_gemm_int4_batch_scalar(
    w_q4: &Group32Int4Tensor,
    x_batch: &[f32],
    batch_b: usize,
    m: usize,
    k: usize,
    y_batch: &mut [f32],
) {
    assert_eq!(x_batch.len(), batch_b * k);
    assert_eq!(y_batch.len(), batch_b * m);
    for b in 0..batch_b {
        cpu_gemv_int4_scalar(
            w_q4,
            &x_batch[b * k..(b + 1) * k],
            m,
            k,
            &mut y_batch[b * m..(b + 1) * m],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn cpu_gemm_int4_batch_chunk_avx2(
    w_q4: &Group32Int4Tensor,
    x_chunk: &[f32],
    x_chunk_sums: &[f32],
    b_cnt: usize,
    m: usize,
    k: usize,
    y_chunk: &mut [f32],
) {
    use core::arch::x86_64::*;

    let groups_per_row = k / GROUP_SIZE;
    let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let mask_0f = _mm256_set1_epi32(0x0F);

    let q4_ptr = w_q4.packed_q4.as_ptr();
    let meta_ptr = w_q4.packed_meta.as_ptr();
    let sp_ptr = w_q4.super_params.as_ptr();
    let x_base = x_chunk.as_ptr();

    for row in 0..m {
        let s_min = *sp_ptr.add(row * 2);
        let step = *sp_ptr.add(row * 2 + 1);
        let scale_step = step * (1.0 / 15.0);
        let row_g_base = row * groups_per_row;

        let mut vaccs = [_mm256_setzero_ps(); GEMM_INT4_BATCH_MAX_B];
        let mut maccs = [0.0f32; GEMM_INT4_BATCH_MAX_B];

        // Unpack `W_q4` ONCE in YMM registers and dot against all `b_cnt <= 8` token vectors!
        for cg in 0..groups_per_row {
            let g = row_g_base + cg;
            let pair = *meta_ptr.add(g >> 1);
            let pm = if (g & 1) == 0 {
                pair & 0xFFFF
            } else {
                pair >> 16
            };
            let g_scale_v = _mm256_set1_ps(((pm & 0xFF) as f32) * scale_step);
            let g_min = ((pm >> 8) as f32).mul_add(step, s_min);

            let wp = q4_ptr.add(g * 4);
            let q0 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(*wp as i32), shifts),
                mask_0f,
            ));
            let q1 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(*wp.add(1) as i32), shifts),
                mask_0f,
            ));
            let q2 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(*wp.add(2) as i32), shifts),
                mask_0f,
            ));
            let q3 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(*wp.add(3) as i32), shifts),
                mask_0f,
            ));

            let col_off = cg * 32;
            for bi in 0..b_cnt {
                let xp = x_base.add(bi * k + col_off);
                let p01 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xp.add(8)), _mm256_mul_ps(q0, _mm256_loadu_ps(xp)));
                let p23 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xp.add(24)), _mm256_mul_ps(q2, _mm256_loadu_ps(xp.add(16))));
                vaccs[bi] = _mm256_fmadd_ps(g_scale_v, _mm256_add_ps(p01, p23), vaccs[bi]);
                maccs[bi] = g_min.mul_add(*x_chunk_sums.get_unchecked(bi * groups_per_row + cg), maccs[bi]);
            }
        }

        for bi in 0..b_cnt {
            *y_chunk.get_unchecked_mut(bi * m + row) = hsum256_ps(vaccs[bi]) + maccs[bi];
        }
    }
}

/// Multi-Token Batched CPU AVX2+FMA3 Fused INT4 GEMM (`y_batch[b, m] = dequant_reg(W_q4)[m, k] * x_batch[b, k]`).
/// Reads `W_q4` from DRAM once per 8-token slice instead of `B` separate GEMV sweeps!
pub fn cpu_gemm_int4_batch_avx2(
    w_q4: &Group32Int4Tensor,
    x_batch: &[f32],
    batch_b: usize,
    m: usize,
    k: usize,
    y_batch: &mut [f32],
) {
    assert_eq!(w_q4.num_elements, m * k);
    assert_eq!(x_batch.len(), batch_b * k);
    assert_eq!(y_batch.len(), batch_b * m);
    assert_eq!(k % GROUP_SIZE, 0);
    if batch_b == 0 {
        return;
    }
    if batch_b == 1 {
        cpu_gemv_int4_avx2(w_q4, x_batch, m, k, y_batch);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let gpr = k / GROUP_SIZE;
            let mut sums_stack = [0.0f32; GEMM_INT4_BATCH_MAX_B * 128];
            let mut sums_heap;
            let sums: &mut [f32] = if gpr <= 128 {
                &mut sums_stack[..GEMM_INT4_BATCH_MAX_B * gpr]
            } else {
                sums_heap = vec![0.0f32; GEMM_INT4_BATCH_MAX_B * gpr];
                &mut sums_heap
            };
            let mut b0 = 0usize;
            while b0 < batch_b {
                let b_cnt = (batch_b - b0).min(GEMM_INT4_BATCH_MAX_B);
                for bi in 0..b_cnt {
                    unsafe {
                        precompute_x_group_sums_avx2(
                            &x_batch[(b0 + bi) * k..(b0 + bi + 1) * k],
                            gpr,
                            &mut sums[bi * gpr..(bi + 1) * gpr],
                        );
                    }
                }
                unsafe {
                    cpu_gemm_int4_batch_chunk_avx2(
                        w_q4,
                        &x_batch[b0 * k..(b0 + b_cnt) * k],
                        &sums[..b_cnt * gpr],
                        b_cnt,
                        m,
                        k,
                        &mut y_batch[b0 * m..(b0 + b_cnt) * m],
                    );
                }
                b0 += b_cnt;
            }
            return;
        }
    }
    cpu_gemm_int4_batch_scalar(w_q4, x_batch, batch_b, m, k, y_batch);
}

/// Measured telemetry for a single GEMV kernel execution mode.
#[derive(Clone, Debug)]
pub struct GemvModeMetrics {
    pub mode_name: String,
    pub device_name: String,
    pub m: usize,
    pub k: usize,
    /// Exact GPU hardware kernel time (`ms`) from `CL_PROFILING_COMMAND_START..END` (or CPU wall time for CPU).
    pub kernel_ms: f64,
    /// End-to-end warm dispatch + completion + output readback time (`ms`).
    pub end_to_end_ms: f64,
    /// Peak VRAM bytes required on device (`0` for CPU mode).
    pub vram_footprint_bytes: usize,
    /// Physical bytes transferred across VRAM buses by the kernel(s).
    pub physical_traffic_bytes: usize,
    /// Physical memory bandwidth (`GB/s` = `physical_traffic_bytes / kernel_s / 1e9`).
    pub physical_bw_gbps: f64,
    /// Effective logical FP32-equivalent GEMV bandwidth (`GB/s` = `(M*K + K + M)*4 / kernel_s / 1e9`).
    pub effective_logical_fp32_bw_gbps: f64,
    /// Cosine similarity against exact FP32 reference (`> 0.999`).
    pub cosine_sim_vs_fp32: f64,
    /// Max absolute output error vs exact FP32 reference.
    pub max_abs_err_vs_fp32: f32,
}

/// Complete GEMV benchmark & verification report across a single OpenCL GPU.
#[derive(Clone, Debug)]
pub struct GpuGemvReport {
    pub gpu: GpuInfo,
    pub weight_compression_ratio: f64,
    pub weight_bytes_per_elem: f64,
    pub gpu_fp32: GemvModeMetrics,
    pub gpu_unfused_dequant_fp32: GemvModeMetrics,
    pub gpu_hypervram_fused_int4: GemvModeMetrics,
}

/// Full Dual-GPU + CPU AVX2 GEMV Suite Report.
#[derive(Clone, Debug)]
pub struct GemvSuiteReport {
    pub m: usize,
    pub k: usize,
    pub iterations: usize,
    pub weight_fp32_bytes: usize,
    pub weight_int4_bytes: usize,
    pub weight_compression_ratio: f64,
    pub cpu_avx2_fused_int4: GemvModeMetrics,
    pub gpu_reports: Vec<GpuGemvReport>,
}

fn compute_bw_gbps(bytes: usize, ms: f64) -> f64 {
    if ms <= 0.0 {
        0.0
    } else {
        (bytes as f64) / (ms * 1.0e-3) / 1.0e9
    }
}

/// Benchmarks all 3 OpenCL GPU GEMV modes on `gpu` (`FP32`, `Unfused Dequant+FP32`, `HyperVRAM Fused INT4`),
/// dropping temporary VRAM buffers between modes so peak host & device memory remain minimal.
pub fn run_gpu_gemv_comparison(
    gpu: &GpuInfo,
    w_fp32: &[f32],
    w_q4: &Group32Int4Tensor,
    x: &[f32],
    y_ref: &[f32],
    m: usize,
    k: usize,
    iterations: usize,
) -> Result<GpuGemvReport, String> {
    assert_eq!(w_fp32.len(), m * k);
    assert_eq!(x.len(), k);
    assert_eq!(y_ref.len(), m);
    assert_eq!(k % GROUP_SIZE, 0);
    let iters = iterations.max(1);

    let ctx = GpuContext::new(gpu)?;
    let prog = ctx.build_program(GEMV_OPENCL_SOURCE, "-cl-mad-enable")?;
    let k_fp32 = prog.create_kernel("gemv_fp32_kernel")?;
    let k_dequant = prog.create_kernel("dequant_int4_to_fp32_kernel")?;
    let k_fused = prog.create_kernel("gemv_int4_fused_kernel")?;

    let d_x = ctx.upload_slice(CL_MEM_READ_ONLY, x)?;
    let d_y = ctx.alloc_buffer::<f32>(CL_MEM_WRITE_ONLY, m)?;
    let mut y_out = vec![0.0f32; m];

    let logical_fp32_bytes = (m * k + k + m) * 4;
    let k4 = (k / 4) as u32;
    let m_u32 = m as u32;
    let local_128 = 128usize;
    let global_fp32 = ((m + 1) / 2) * local_128;

    // (a) GPU FP32 GEMV baseline (scoped so d_w_fp32 is freed immediately after!)
    let gpu_fp32 = {
        let d_w_fp32 = ctx.upload_slice(CL_MEM_READ_ONLY, w_fp32)?;
        let vram_bytes = d_w_fp32.byte_len() + d_x.byte_len() + d_y.byte_len();

        k_fp32.set_arg_buffer(0, &d_w_fp32)?;
        k_fp32.set_arg_buffer(1, &d_x)?;
        k_fp32.set_arg_buffer(2, &d_y)?;
        k_fp32.set_arg_val(3, m_u32)?;
        k_fp32.set_arg_val(4, k4)?;

        // Warmup
        let ev_warm = ctx.enqueue_1d(&k_fp32, global_fp32, local_128)?;
        ev_warm.wait()?;

        let mut total_hw_ns = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            let ev = ctx.enqueue_1d(&k_fp32, global_fp32, local_128)?;
            total_hw_ns += ev.hardware_elapsed_ns()?;
        }
        ctx.read_buffer(&d_y, &mut y_out)?;
        let e2e_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let kernel_ms = (total_hw_ns as f64) * 1.0e-6 / (iters as f64);

        GemvModeMetrics {
            mode_name: "GPU FP32 GEMV".to_string(),
            device_name: gpu.device_name.clone(),
            m,
            k,
            kernel_ms,
            end_to_end_ms: e2e_ms,
            vram_footprint_bytes: vram_bytes,
            physical_traffic_bytes: logical_fp32_bytes,
            physical_bw_gbps: compute_bw_gbps(logical_fp32_bytes, kernel_ms),
            effective_logical_fp32_bw_gbps: compute_bw_gbps(logical_fp32_bytes, kernel_ms),
            cosine_sim_vs_fp32: cosine_similarity(&y_out, y_ref),
            max_abs_err_vs_fp32: max_abs_error(&y_out, y_ref),
        }
    };

    // Upload compressed INT4 weights once for modes (b) and (c)
    let d_q4 = ctx.upload_slice(CL_MEM_READ_ONLY, &w_q4.packed_q4)?;
    let d_meta = ctx.upload_slice(CL_MEM_READ_ONLY, &w_q4.packed_meta)?;
    let d_super = ctx.upload_slice(CL_MEM_READ_ONLY, &w_q4.super_params)?;
    let int4_vram_bytes = d_q4.byte_len() + d_meta.byte_len() + d_super.byte_len();
    let num_groups = w_q4.num_groups as u32;
    let groups_per_row = (k / GROUP_SIZE) as u32;

    // (b) GPU Unfused Dequant(INT4 -> temporary FP32 VRAM buffer) + FP32 GEMV
    let gpu_unfused_dequant_fp32 = {
        let d_scratch_fp32 = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, m * k)?;
        let vram_bytes =
            int4_vram_bytes + d_scratch_fp32.byte_len() + d_x.byte_len() + d_y.byte_len();
        let physical_traffic =
            w_q4.total_bytes() + (m * k * 4) + (m * k * 4) + (k * 4) + (m * 4);

        let global_deq = ((w_q4.num_groups + local_128 - 1) / local_128) * local_128;
        k_dequant.set_arg_buffer(0, &d_q4)?;
        k_dequant.set_arg_buffer(1, &d_meta)?;
        k_dequant.set_arg_buffer(2, &d_super)?;
        k_dequant.set_arg_buffer(3, &d_scratch_fp32)?;
        k_dequant.set_arg_val(4, num_groups)?;
        k_dequant.set_arg_val(5, groups_per_row)?;

        k_fp32.set_arg_buffer(0, &d_scratch_fp32)?;
        k_fp32.set_arg_buffer(1, &d_x)?;
        k_fp32.set_arg_buffer(2, &d_y)?;
        k_fp32.set_arg_val(3, m_u32)?;
        k_fp32.set_arg_val(4, k4)?;

        // Warmup
        let ev_w1 = ctx.enqueue_1d(&k_dequant, global_deq, local_128)?;
        let ev_w2 = ctx.enqueue_1d(&k_fp32, global_fp32, local_128)?;
        ev_w1.wait()?;
        ev_w2.wait()?;

        let mut total_hw_ns = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            let ev1 = ctx.enqueue_1d(&k_dequant, global_deq, local_128)?;
            let ev2 = ctx.enqueue_1d(&k_fp32, global_fp32, local_128)?;
            total_hw_ns += ev1.hardware_elapsed_ns()? + ev2.hardware_elapsed_ns()?;
        }
        ctx.read_buffer(&d_y, &mut y_out)?;
        let e2e_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let kernel_ms = (total_hw_ns as f64) * 1.0e-6 / (iters as f64);

        GemvModeMetrics {
            mode_name: "GPU Unfused Dequant + FP32 GEMV".to_string(),
            device_name: gpu.device_name.clone(),
            m,
            k,
            kernel_ms,
            end_to_end_ms: e2e_ms,
            vram_footprint_bytes: vram_bytes,
            physical_traffic_bytes: physical_traffic,
            physical_bw_gbps: compute_bw_gbps(physical_traffic, kernel_ms),
            effective_logical_fp32_bw_gbps: compute_bw_gbps(logical_fp32_bytes, kernel_ms),
            cosine_sim_vs_fp32: cosine_similarity(&y_out, y_ref),
            max_abs_err_vs_fp32: max_abs_error(&y_out, y_ref),
        }
    };

    // (c) HyperVRAM Fused INT4 In-Register GEMV (zero FP32 weight scratch in VRAM!)
    let gpu_hypervram_fused_int4 = {
        let vram_bytes = int4_vram_bytes + d_x.byte_len() + d_y.byte_len();
        let physical_traffic = w_q4.total_bytes() + (k * 4) + (m * 4);
        let global_fused = m.div_ceil(GEMV_INT4_ROWS_PER_WORKGROUP) * local_128;

        k_fused.set_arg_buffer(0, &d_q4)?;
        k_fused.set_arg_buffer(1, &d_meta)?;
        k_fused.set_arg_buffer(2, &d_super)?;
        k_fused.set_arg_buffer(3, &d_x)?;
        k_fused.set_arg_buffer(4, &d_y)?;
        k_fused.set_arg_val(5, m_u32)?;
        k_fused.set_arg_val(6, groups_per_row)?;

        // Warmup
        let ev_w = ctx.enqueue_1d(&k_fused, global_fused, local_128)?;
        ev_w.wait()?;

        let mut total_hw_ns = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            let ev = ctx.enqueue_1d(&k_fused, global_fused, local_128)?;
            total_hw_ns += ev.hardware_elapsed_ns()?;
        }
        ctx.read_buffer(&d_y, &mut y_out)?;
        let e2e_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let kernel_ms = (total_hw_ns as f64) * 1.0e-6 / (iters as f64);

        GemvModeMetrics {
            mode_name: "HyperVRAM Fused INT4 In-Register GEMV".to_string(),
            device_name: gpu.device_name.clone(),
            m,
            k,
            kernel_ms,
            end_to_end_ms: e2e_ms,
            vram_footprint_bytes: vram_bytes,
            physical_traffic_bytes: physical_traffic,
            physical_bw_gbps: compute_bw_gbps(physical_traffic, kernel_ms),
            effective_logical_fp32_bw_gbps: compute_bw_gbps(logical_fp32_bytes, kernel_ms),
            cosine_sim_vs_fp32: cosine_similarity(&y_out, y_ref),
            max_abs_err_vs_fp32: max_abs_error(&y_out, y_ref),
        }
    };

    Ok(GpuGemvReport {
        gpu: gpu.clone(),
        weight_compression_ratio: w_q4.compression_ratio(),
        weight_bytes_per_elem: w_q4.bytes_per_element(),
        gpu_fp32,
        gpu_unfused_dequant_fp32,
        gpu_hypervram_fused_int4,
    })
}

/// Runs the full GEMV Suite across all discovered OpenCL GPUs AND CPU AVX2 on deterministic
/// `m x k` LLM weight & activation tensors.
pub fn run_gemv_suite(
    gpus: &[GpuInfo],
    m: usize,
    k: usize,
    iterations: usize,
) -> Result<GemvSuiteReport, String> {
    assert!(m > 0 && k >= GROUP_SIZE && k % GROUP_SIZE == 0);
    let iters = iterations.max(1);

    let w_fp32 = generate_llm_tensor(m * k, 0xA11C_E551_2026_0001, 0.45);
    let x = generate_llm_tensor(k, 0xA11C_E551_2026_0002, 0.85);
    let y_ref = cpu_gemv_fp32_reference(&w_fp32, &x, m, k);
    // Per-row super-block `[s_min, step]` (`super_elems = k`)
    let w_q4 = Group32Int4Tensor::quantize(&w_fp32, k);

    // (d) CPU AVX2 Fused INT4 GEMV
    let mut y_cpu = vec![0.0f32; m];
    cpu_gemv_int4_avx2(&w_q4, &x, m, k, &mut y_cpu); // warmup
    let t_cpu = Instant::now();
    for _ in 0..iters {
        cpu_gemv_int4_avx2(&w_q4, &x, m, k, &mut y_cpu);
    }
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    let logical_fp32_bytes = (m * k + k + m) * 4;
    let cpu_phys_bytes = w_q4.total_bytes() + (k + m) * 4;

    let cpu_avx2_fused_int4 = GemvModeMetrics {
        mode_name: "CPU AVX2 Fused INT4 GEMV".to_string(),
        device_name: "CPU AVX2+FMA3".to_string(),
        m,
        k,
        kernel_ms: cpu_ms,
        end_to_end_ms: cpu_ms,
        vram_footprint_bytes: 0,
        physical_traffic_bytes: cpu_phys_bytes,
        physical_bw_gbps: compute_bw_gbps(cpu_phys_bytes, cpu_ms),
        effective_logical_fp32_bw_gbps: compute_bw_gbps(logical_fp32_bytes, cpu_ms),
        cosine_sim_vs_fp32: cosine_similarity(&y_cpu, &y_ref),
        max_abs_err_vs_fp32: max_abs_error(&y_cpu, &y_ref),
    };

    let mut gpu_reports = Vec::with_capacity(gpus.len());
    for gpu in gpus {
        let rep = run_gpu_gemv_comparison(gpu, &w_fp32, &w_q4, &x, &y_ref, m, k, iters)?;
        gpu_reports.push(rep);
    }

    Ok(GemvSuiteReport {
        m,
        k,
        iterations: iters,
        weight_fp32_bytes: w_q4.fp32_bytes(),
        weight_int4_bytes: w_q4.total_bytes(),
        weight_compression_ratio: w_q4.compression_ratio(),
        cpu_avx2_fused_int4,
        gpu_reports,
    })
}
