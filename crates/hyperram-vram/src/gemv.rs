// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Kernel Suite 1: Fused `INT4` Group-Quantized GEMV & Batched GEMM (`y = W * x`).
//!
//! v5 Silicon-Ceiling Upgrades:
//! - Eliminates stride-128B `__global x4` L1 thrashing by staging unit-stride `x` / `Q8_1`
//!   (`i8[32] + scale + sum`) cooperatively into `__local` SRAM (`1x` `sum_x` precompute per WG).
//! - Adaptive High-Occupancy (`4` rows/WG = `512` WGs @ `M=2048`) + 2D Split-K dispatch for
//!   small/medium `M <= 2048` + on-GPU `Q8_1` integer dot path.
//! - 3-Vendor Specialized Inner Loops & Reductions:
//!   - **NVIDIA (`sm_61+` / `sm_75` Tesla T4)**: inline PTX `dp4a.u32.s32` + 0-barrier `shfl.sync.bfly.b32`.
//!   - **Intel (`UHD 620` / `Arc`)**: `cl_intel_subgroups` (`intel_sub_group_shuffle_xor`) + `cl_khr_fp16`.
//!   - **AMD (`Radeon 520` GCN / RDNA)**: `cl_amd_media_ops2` single-cycle `amd_bfe` + 1-barrier 4-lane LDS reduce.
//! - Multi-Token `gemm_int4_batch_fused_kernel`: supports arbitrary `B > 8` tiling in a single launch
//!   with unit-stride `__local` `x4_batch` staging.
//! - CPU `cpu_gemv_int4_avx2` & `cpu_gemm_int4_batch_avx2`: both parallelized across the `< 80 ns`
//!   lock-free `AtomicU64` Spin-Park [`GemvPool`](crate::cpu_kernels::GemvPool).

use std::time::Instant;

use crate::cpu_kernels::GemvPool;
use crate::opencl::{
    ClBuffer, ClKernelGuard, ClProgramGuard, GpuContext, GpuInfo, CL_MEM_READ_ONLY,
    CL_MEM_READ_WRITE, CL_MEM_WRITE_ONLY,
};
use crate::quant::{
    cosine_similarity, generate_llm_tensor, max_abs_error, Group32Int4Tensor, GROUP_SIZE,
    U32_PER_GROUP,
};

/// Output rows processed per 128-thread OpenCL workgroup in `gemv_int4_fused_kernel`
/// (`4` sub-warps x `32` lanes x `4` register-tiled rows/lane = `16` rows/workgroup).
pub const GEMV_INT4_ROWS_PER_WORKGROUP: usize = 16;

/// Output rows processed per 128-thread OpenCL workgroup in high-occupancy Split-K kernels (`4` rows/WG).
pub const GEMV_HIGH_OCC_ROWS_PER_WORKGROUP: usize = 4;

/// Maximum tokens per inner register tile in `gemm_int4_batch_fused_kernel` (`8` tokens/tile;
/// arbitrary `batch_b > 8` is now handled automatically inside the kernel via outer `b_tile += 8`!).
pub const GEMM_INT4_BATCH_MAX_B: usize = 8;
/// Number of matrix rows computed per 128-thread workgroup in `gemm_int4_batch_fused_kernel`.
pub const GEMM_INT4_BATCH_ROWS_PER_WORKGROUP: usize = 4;

/// Portable OpenCL C 1.2 + Vendor-Specialized (`NVIDIA PTX dp4a`, `Intel Subgroups/FP16`, `AMD amd_bfe`)
/// source for FP32 GEMV, Unfused Dequant, Unit-Stride `__local`-Staged Fused INT4 GEMV,
/// Adaptive 2D Split-K (`FP32` & `Q8_1`), and `B > 8` Tiled Batched INT4 GEMM.
pub const GEMV_OPENCL_SOURCE: &str = r#"
#if defined(VMEM_AMD_MEDIA_OPS2) || defined(VMEM_AMD_MEDIA_OPS)
#pragma OPENCL EXTENSION cl_amd_media_ops : enable
#pragma OPENCL EXTENSION cl_amd_media_ops2 : enable
#define VMEM_NIB0(u)     amd_bfe((u), 0u, 4u)
#define VMEM_NIB(u, sh)  amd_bfe((u), (sh), 4u)
#define VMEM_NIB7(u)     ((u) >> 28)
#else
#define VMEM_NIB0(u)     ((u) & 0xFu)
#define VMEM_NIB(u, sh)  (((u) >> (sh)) & 0xFu)
#define VMEM_NIB7(u)     ((u) >> 28)
#endif

#ifdef VMEM_INTEL_SUBGROUPS
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif

#ifdef VMEM_HAS_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

inline float dot_u32_q4_f4(uint u, float4 lo, float4 hi) {
    float s0 = mad((float)VMEM_NIB0(u),     lo.x, (float)VMEM_NIB(u, 16u) * hi.x);
    float s1 = mad((float)VMEM_NIB(u,  4u), lo.y, (float)VMEM_NIB(u, 20u) * hi.y);
    float s2 = mad((float)VMEM_NIB(u,  8u), lo.z, (float)VMEM_NIB(u, 24u) * hi.z);
    float s3 = mad((float)VMEM_NIB(u, 12u), lo.w, (float)VMEM_NIB7(u)     * hi.w);
    return (s0 + s1) + (s2 + s3);
}

inline int dot_u32_q4_q8_eo(uint u, uint xe_packed, uint xo_packed) {
#ifdef VMEM_NV_DP4A
    uint u_even = u & 0x0F0F0F0Fu;
    uint u_odd  = (u >> 4) & 0x0F0F0F0Fu;
    int acc = 0;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(acc) : "r"(u_even), "r"(xe_packed), "r"(acc));
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(acc) : "r"(u_odd),  "r"(xo_packed), "r"(acc));
    return acc;
#else
    int e0 = ((int)xe_packed << 24) >> 24;
    int e1 = ((int)xe_packed << 16) >> 24;
    int e2 = ((int)xe_packed <<  8) >> 24;
    int e3 = ((int)xe_packed      ) >> 24;
    int o0 = ((int)xo_packed << 24) >> 24;
    int o1 = ((int)xo_packed << 16) >> 24;
    int o2 = ((int)xo_packed <<  8) >> 24;
    int o3 = ((int)xo_packed      ) >> 24;
    int s0 = (int)VMEM_NIB0(u)     * e0 + (int)VMEM_NIB(u,  4u) * o0;
    int s1 = (int)VMEM_NIB(u,  8u) * e1 + (int)VMEM_NIB(u, 12u) * o1;
    int s2 = (int)VMEM_NIB(u, 16u) * e2 + (int)VMEM_NIB(u, 20u) * o2;
    int s3 = (int)VMEM_NIB(u, 24u) * e3 + (int)VMEM_NIB7(u)     * o3;
    return (s0 + s1) + (s2 + s3);
#endif
}

#ifdef VMEM_NV_SUBGROUP
inline float nv_warp_reduce_sum32(float v) {
    float t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1,  8, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1,  4, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1,  2, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1,  1, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v += t;
    return v;
}
#endif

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
            mad((float)VMEM_NIB0(u),     g_scale, g_min),
            mad((float)VMEM_NIB(u,  4u), g_scale, g_min),
            mad((float)VMEM_NIB(u,  8u), g_scale, g_min),
            mad((float)VMEM_NIB(u, 12u), g_scale, g_min)
        );
        float4 hi = (float4)(
            mad((float)VMEM_NIB(u, 16u), g_scale, g_min),
            mad((float)VMEM_NIB(u, 20u), g_scale, g_min),
            mad((float)VMEM_NIB(u, 24u), g_scale, g_min),
            mad((float)VMEM_NIB7(u),     g_scale, g_min)
        );
        out_fp32_f4[out_base + w * 2u + 0u] = lo;
        out_fp32_f4[out_base + w * 2u + 1u] = hi;
    }
}

// ============================================================================
// HyperVRAM v5 Unit-Stride `__local`-Staged 4-Row Register-Tiled Fused INT4 GEMV
// (`16` output rows/WG, backwards-compatible 7-arg signature):
// - Eliminates stride-128B global `x4` gathers by loading 32 groups (`256` float4 = 4 KiB)
//   cooperatively with unit-stride `16 B` coalesced reads into `__local float4 x_tile[256]`.
// - Computes `x_sum_tile[32]` ONCE per workgroup instead of 4x across sub-warps.
// - Reduces via 0-barrier PTX `shfl.sync` (NVIDIA), SIMD16 `intel_sub_group_shuffle_xor` (Intel),
//   or 1-barrier 4-lane bank-conflict-free LDS reduction (AMD GCN / Portable OpenCL 1.2).
// ============================================================================
#ifdef VMEM_INTEL_SUBGROUPS
__attribute__((intel_reqd_sub_group_size(16)))
#endif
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

    __local float4 x_tile[256];
    __local float x_sum_tile[32];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    float2 sp0 = (float2)(0.0f, 0.0f);
    float2 sp1 = (float2)(0.0f, 0.0f);
    float2 sp2 = (float2)(0.0f, 0.0f);
    float2 sp3 = (float2)(0.0f, 0.0f);
    if (row0 + 0u < m) sp0 = super_params[row0 + 0u];
    if (row0 + 1u < m) sp1 = super_params[row0 + 1u];
    if (row0 + 2u < m) sp2 = super_params[row0 + 2u];
    if (row0 + 3u < m) sp3 = super_params[row0 + 3u];
    const float sstep0 = sp0.y * (1.0f / 15.0f);
    const float sstep1 = sp1.y * (1.0f / 15.0f);
    const float sstep2 = sp2.y * (1.0f / 15.0f);
    const float sstep3 = sp3.y * (1.0f / 15.0f);

    const uint rb0 = (row0 + 0u) * groups_per_row;
    const uint rb1 = rb0 + groups_per_row;
    const uint rb2 = rb1 + groups_per_row;
    const uint rb3 = rb2 + groups_per_row;
    const int full4 = (row0 + 3u < m) ? 1 : 0;

    for (uint g_tile = 0u; g_tile < groups_per_row; g_tile += 32u) {
        const uint rem_g = groups_per_row - g_tile;
        const uint tile_groups = (rem_g < 32u) ? rem_g : 32u;
        const uint tile_f4 = tile_groups * 8u;
        const uint x4_base = g_tile * 8u;

        // 1. Unit-stride 16B coalesced global load into __local SRAM!
        for (uint idx = lid; idx < tile_f4; idx += 128u) {
            x_tile[idx] = x4[x4_base + idx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2. Cooperative 1x group-sum precomputation across 32 threads
        if (lid < tile_groups) {
            const uint b = lid * 8u;
            const float4 sx = ((x_tile[b + 0u] + x_tile[b + 1u]) + (x_tile[b + 2u] + x_tile[b + 3u]))
                            + ((x_tile[b + 4u] + x_tile[b + 5u]) + (x_tile[b + 6u] + x_tile[b + 7u]));
            x_sum_tile[lid] = (sx.x + sx.y) + (sx.z + sx.w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. 4-row register-tiled dot product against __local x_tile
        if (lane < tile_groups) {
            const uint gc = g_tile + lane;
            const uint lb = lane * 8u;
            const float4 a0 = x_tile[lb + 0u];
            const float4 a1 = x_tile[lb + 1u];
            const float4 a2 = x_tile[lb + 2u];
            const float4 a3 = x_tile[lb + 3u];
            const float4 b0 = x_tile[lb + 4u];
            const float4 b1 = x_tile[lb + 5u];
            const float4 b2 = x_tile[lb + 6u];
            const float4 b3 = x_tile[lb + 7u];
            const float sum_x = x_sum_tile[lane];

            if (full4) {
                const uint g0 = rb0 + gc;
                const uint g1 = rb1 + gc;
                const uint g2 = rb2 + gc;
                const uint g3 = rb3 + gc;

                const uint4 qw0 = packed_q4_u4[g0];
                const uint4 qw1 = packed_q4_u4[g1];
                const uint4 qw2 = packed_q4_u4[g2];
                const uint4 qw3 = packed_q4_u4[g3];

                const float p0 = (dot_u32_q4_f4(qw0.x, a0, a1) + dot_u32_q4_f4(qw0.y, a2, a3))
                               + (dot_u32_q4_f4(qw0.z, b0, b1) + dot_u32_q4_f4(qw0.w, b2, b3));
                const float p1 = (dot_u32_q4_f4(qw1.x, a0, a1) + dot_u32_q4_f4(qw1.y, a2, a3))
                               + (dot_u32_q4_f4(qw1.z, b0, b1) + dot_u32_q4_f4(qw1.w, b2, b3));
                const float p2 = (dot_u32_q4_f4(qw2.x, a0, a1) + dot_u32_q4_f4(qw2.y, a2, a3))
                               + (dot_u32_q4_f4(qw2.z, b0, b1) + dot_u32_q4_f4(qw2.w, b2, b3));
                const float p3 = (dot_u32_q4_f4(qw3.x, a0, a1) + dot_u32_q4_f4(qw3.y, a2, a3))
                               + (dot_u32_q4_f4(qw3.z, b0, b1) + dot_u32_q4_f4(qw3.w, b2, b3));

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
            } else if (row0 < m) {
                for (uint r = 0u; r < 4u; ++r) {
                    const uint row = row0 + r;
                    if (row < m) {
                        const float2 sp = (r == 0u) ? sp0 : ((r == 1u) ? sp1 : ((r == 2u) ? sp2 : sp3));
                        const uint g = row * groups_per_row + gc;
                        const uint4 qw = packed_q4_u4[g];
                        const uint pair = packed_meta[g >> 1];
                        const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                        const float g_scale = (float)(pm & 0xFFu) * (sp.y * (1.0f / 15.0f));
                        const float g_min = mad((float)(pm >> 8), sp.y, sp.x);
                        const float p = (dot_u32_q4_f4(qw.x, a0, a1) + dot_u32_q4_f4(qw.y, a2, a3))
                                      + (dot_u32_q4_f4(qw.z, b0, b1) + dot_u32_q4_f4(qw.w, b2, b3));
                        const float contrib = mad(g_scale, p, g_min * sum_x);
                        if (r == 0u) acc0 += contrib;
                        else if (r == 1u) acc1 += contrib;
                        else if (r == 2u) acc2 += contrib;
                        else acc3 += contrib;
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

#ifdef VMEM_NV_SUBGROUP
    acc0 = nv_warp_reduce_sum32(acc0);
    acc1 = nv_warp_reduce_sum32(acc1);
    acc2 = nv_warp_reduce_sum32(acc2);
    acc3 = nv_warp_reduce_sum32(acc3);
    if (lane == 0u && row0 < m) {
        y[row0 + 0u] = acc0;
        if (row0 + 1u < m) y[row0 + 1u] = acc1;
        if (row0 + 2u < m) y[row0 + 2u] = acc2;
        if (row0 + 3u < m) y[row0 + 3u] = acc3;
    }
#elif defined(VMEM_INTEL_SUBGROUPS)
    acc0 += intel_sub_group_shuffle_xor(acc0, 8u);
    acc1 += intel_sub_group_shuffle_xor(acc1, 8u);
    acc2 += intel_sub_group_shuffle_xor(acc2, 8u);
    acc3 += intel_sub_group_shuffle_xor(acc3, 8u);
    acc0 += intel_sub_group_shuffle_xor(acc0, 4u);
    acc1 += intel_sub_group_shuffle_xor(acc1, 4u);
    acc2 += intel_sub_group_shuffle_xor(acc2, 4u);
    acc3 += intel_sub_group_shuffle_xor(acc3, 4u);
    acc0 += intel_sub_group_shuffle_xor(acc0, 2u);
    acc1 += intel_sub_group_shuffle_xor(acc1, 2u);
    acc2 += intel_sub_group_shuffle_xor(acc2, 2u);
    acc3 += intel_sub_group_shuffle_xor(acc3, 2u);
    acc0 += intel_sub_group_shuffle_xor(acc0, 1u);
    acc1 += intel_sub_group_shuffle_xor(acc1, 1u);
    acc2 += intel_sub_group_shuffle_xor(acc2, 1u);
    acc3 += intel_sub_group_shuffle_xor(acc3, 1u);

    __local float4 sg_half[8];
    if ((lane & 15u) == 0u) {
        sg_half[sub_row * 2u + (lane >> 4)] = (float4)(acc0, acc1, acc2, acc3);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0u && row0 < m) {
        const float4 res = sg_half[sub_row * 2u] + sg_half[sub_row * 2u + 1u];
        y[row0 + 0u] = res.x;
        if (row0 + 1u < m) y[row0 + 1u] = res.y;
        if (row0 + 2u < m) y[row0 + 2u] = res.z;
        if (row0 + 3u < m) y[row0 + 3u] = res.w;
    }
#else
    // Single-barrier 4-lane bank-conflict-free (stride-33) parallel LDS reduction!
    __local float row_scratch[16][33];
    const uint sb = sub_row * 4u;
    row_scratch[sb + 0u][lane] = acc0;
    row_scratch[sb + 1u][lane] = acc1;
    row_scratch[sb + 2u][lane] = acc2;
    row_scratch[sb + 3u][lane] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane < 4u) {
        const uint out_row = row0 + lane;
        if (out_row < m) {
            __local const float* sp = &row_scratch[sb + lane][0];
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint j = 0u; j < 32u; j += 4u) {
                s0 += sp[j + 0u];
                s1 += sp[j + 1u];
                s2 += sp[j + 2u];
                s3 += sp[j + 3u];
            }
            y[out_row] = (s0 + s1) + (s2 + s3);
        }
    }
#endif
}

// ============================================================================
// On-GPU `Q8_1` Activation Quantizer (`i8[32]` even/odd packed + `float2(d_x, sum_x)`)
// Unlocks native `dp4a.u32.s32` + `4x` smaller `__local` SRAM activation footprint!
// ============================================================================
__kernel void quantize_x_to_q8_1_kernel(
    __global const float4* restrict x4,
    __global uint8* restrict out_q8_eo,
    __global float2* restrict out_d_sum,
    const uint num_groups
) {
    const uint g = (uint)get_global_id(0);
    if (g >= num_groups) {
        return;
    }
    const uint xb = g * 8u;
    const float4 v0 = x4[xb + 0u];
    const float4 v1 = x4[xb + 1u];
    const float4 v2 = x4[xb + 2u];
    const float4 v3 = x4[xb + 3u];
    const float4 v4 = x4[xb + 4u];
    const float4 v5 = x4[xb + 5u];
    const float4 v6 = x4[xb + 6u];
    const float4 v7 = x4[xb + 7u];

    const float4 sx4 = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
    const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);

    const float4 am4 = fmax(
        fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3))),
        fmax(fmax(fabs(v4), fabs(v5)), fmax(fabs(v6), fabs(v7)))
    );
    const float amax = fmax(fmax(am4.x, am4.y), fmax(am4.z, am4.w));
    const float d_x = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 1.0e-30f) ? (127.0f / amax) : 0.0f;

    float4 pairs_lo[4] = { v0, v2, v4, v6 };
    float4 pairs_hi[4] = { v1, v3, v5, v7 };
    uint eo[8];
    for (uint w = 0u; w < 4u; ++w) {
        int4 ql = convert_int4_rte(clamp(pairs_lo[w] * inv_d, -127.0f, 127.0f));
        int4 qh = convert_int4_rte(clamp(pairs_hi[w] * inv_d, -127.0f, 127.0f));
        eo[w] = ((uint)(ql.x & 0xFF))
              | ((uint)(ql.z & 0xFF) << 8)
              | ((uint)(qh.x & 0xFF) << 16)
              | ((uint)(qh.z & 0xFF) << 24);
        eo[4u + w] = ((uint)(ql.y & 0xFF))
                   | ((uint)(ql.w & 0xFF) << 8)
                   | ((uint)(qh.y & 0xFF) << 16)
                   | ((uint)(qh.w & 0xFF) << 24);
    }
    out_q8_eo[g] = (uint8)(eo[0], eo[1], eo[2], eo[3], eo[4], eo[5], eo[6], eo[7]);
    out_d_sum[g] = (float2)(d_x, sum_x);
}

// ============================================================================
// High-Occupancy (`4` rows/WG = `512` WGs @ `M=2048`) + 2D Split-K Fused INT4 GEMV
// (`global = [m.div_ceil(4) * 128, split_k]`, `local = [128, 1]`):
// Eliminates SM starvation at `M <= 2048` (`32 -> 512+` WGs) while staging unit-stride `x4` in `__local`!
// ============================================================================
#ifdef VMEM_INTEL_SUBGROUPS
__attribute__((intel_reqd_sub_group_size(16)))
#endif
__kernel void gemv_int4_high_occ_splitk_kernel(
    __global const uint4* restrict packed_q4_u4,
    __global const uint* restrict packed_meta,
    __global const float2* restrict super_params,
    __global const float4* restrict x4,
    __global float* restrict y_out_or_partial,
    const uint m,
    const uint groups_per_row,
    const uint groups_per_split
) {
    const uint lid = (uint)get_local_id(0);
    const uint wg_row = (uint)get_group_id(0);
    const uint split_idx = (uint)get_group_id(1);
    const uint sub_row = lid >> 5;
    const uint lane = lid & 31u;
    const uint row = wg_row * 4u + sub_row;

    const uint g_split_start = split_idx * groups_per_split;
    if (g_split_start >= groups_per_row) {
        if (lane == 0u && row < m) {
            y_out_or_partial[split_idx * m + row] = 0.0f;
        }
        return;
    }
    const uint g_split_end_raw = g_split_start + groups_per_split;
    const uint g_split_end = (g_split_end_raw < groups_per_row) ? g_split_end_raw : groups_per_row;

    __local float4 x_tile[256];
    __local float x_sum_tile[32];

    float acc = 0.0f;
    float2 sp = (float2)(0.0f, 0.0f);
    if (row < m) {
        sp = super_params[row];
    }
    const float sstep = sp.y * (1.0f / 15.0f);
    const uint row_g_base = row * groups_per_row;

    for (uint g_tile = g_split_start; g_tile < g_split_end; g_tile += 32u) {
        const uint rem_g = g_split_end - g_tile;
        const uint tile_groups = (rem_g < 32u) ? rem_g : 32u;
        const uint tile_f4 = tile_groups * 8u;
        const uint x4_base = g_tile * 8u;

        for (uint idx = lid; idx < tile_f4; idx += 128u) {
            x_tile[idx] = x4[x4_base + idx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < tile_groups) {
            const uint b = lid * 8u;
            const float4 sx = ((x_tile[b + 0u] + x_tile[b + 1u]) + (x_tile[b + 2u] + x_tile[b + 3u]))
                            + ((x_tile[b + 4u] + x_tile[b + 5u]) + (x_tile[b + 6u] + x_tile[b + 7u]));
            x_sum_tile[lid] = (sx.x + sx.y) + (sx.z + sx.w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (row < m && lane < tile_groups) {
            const uint gc = g_tile + lane;
            const uint g = row_g_base + gc;
            const uint4 qw = packed_q4_u4[g];
            const uint lb = lane * 8u;
            const float p = (dot_u32_q4_f4(qw.x, x_tile[lb + 0u], x_tile[lb + 1u])
                           + dot_u32_q4_f4(qw.y, x_tile[lb + 2u], x_tile[lb + 3u]))
                          + (dot_u32_q4_f4(qw.z, x_tile[lb + 4u], x_tile[lb + 5u])
                           + dot_u32_q4_f4(qw.w, x_tile[lb + 6u], x_tile[lb + 7u]));
            const uint pair = packed_meta[g >> 1];
            const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
            acc = mad((float)(pm & 0xFFu) * sstep, p, mad(mad((float)(pm >> 8), sp.y, sp.x), x_sum_tile[lane], acc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

#ifdef VMEM_NV_SUBGROUP
    acc = nv_warp_reduce_sum32(acc);
    if (lane == 0u && row < m) {
        y_out_or_partial[split_idx * m + row] = acc;
    }
#elif defined(VMEM_INTEL_SUBGROUPS)
    acc += intel_sub_group_shuffle_xor(acc, 8u);
    acc += intel_sub_group_shuffle_xor(acc, 4u);
    acc += intel_sub_group_shuffle_xor(acc, 2u);
    acc += intel_sub_group_shuffle_xor(acc, 1u);
    __local float sg_h[8];
    if ((lane & 15u) == 0u) {
        sg_h[sub_row * 2u + (lane >> 4)] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0u && row < m) {
        y_out_or_partial[split_idx * m + row] = sg_h[sub_row * 2u] + sg_h[sub_row * 2u + 1u];
    }
#else
    __local float scratch[4][33];
    scratch[sub_row][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0u && row < m) {
        __local const float* sp_l = &scratch[sub_row][0];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint j = 0u; j < 32u; j += 4u) {
            s0 += sp_l[j + 0u];
            s1 += sp_l[j + 1u];
            s2 += sp_l[j + 2u];
            s3 += sp_l[j + 3u];
        }
        y_out_or_partial[split_idx * m + row] = (s0 + s1) + (s2 + s3);
    }
#endif
}

// ============================================================================
// High-Occupancy `W4A8` (`Q8_1` + `dp4a.u32.s32`) 2D Split-K Kernel
// Stages compact 40B/group `Q8_1` (`1,280 B` total `__local` SRAM per 32-group tile!).
// ============================================================================
#ifdef VMEM_INTEL_SUBGROUPS
__attribute__((intel_reqd_sub_group_size(16)))
#endif
__kernel void gemv_int4_q8_1_splitk_kernel(
    __global const uint4* restrict packed_q4_u4,
    __global const uint* restrict packed_meta,
    __global const float2* restrict super_params,
    __global const uint8* restrict x_q8_eo,
    __global const float2* restrict x_d_sum,
    __global float* restrict y_out_or_partial,
    const uint m,
    const uint groups_per_row,
    const uint groups_per_split
) {
    const uint lid = (uint)get_local_id(0);
    const uint wg_row = (uint)get_group_id(0);
    const uint split_idx = (uint)get_group_id(1);
    const uint sub_row = lid >> 5;
    const uint lane = lid & 31u;
    const uint row = wg_row * 4u + sub_row;

    const uint g_split_start = split_idx * groups_per_split;
    if (g_split_start >= groups_per_row) {
        if (lane == 0u && row < m) {
            y_out_or_partial[split_idx * m + row] = 0.0f;
        }
        return;
    }
    const uint g_split_end_raw = g_split_start + groups_per_split;
    const uint g_split_end = (g_split_end_raw < groups_per_row) ? g_split_end_raw : groups_per_row;

    __local uint8 xq_tile[32];
    __local float2 xds_tile[32];

    float acc = 0.0f;
    float2 sp = (float2)(0.0f, 0.0f);
    if (row < m) {
        sp = super_params[row];
    }
    const float sstep = sp.y * (1.0f / 15.0f);
    const uint row_g_base = row * groups_per_row;

    for (uint g_tile = g_split_start; g_tile < g_split_end; g_tile += 32u) {
        const uint rem_g = g_split_end - g_tile;
        const uint tile_groups = (rem_g < 32u) ? rem_g : 32u;

        if (lid < tile_groups) {
            xq_tile[lid] = x_q8_eo[g_tile + lid];
            xds_tile[lid] = x_d_sum[g_tile + lid];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (row < m && lane < tile_groups) {
            const uint gc = g_tile + lane;
            const uint g = row_g_base + gc;
            const uint4 qw = packed_q4_u4[g];
            const uint8 xq = xq_tile[lane];
            const float2 xds = xds_tile[lane];

            const int idot = (dot_u32_q4_q8_eo(qw.x, xq.s0, xq.s4) + dot_u32_q4_q8_eo(qw.y, xq.s1, xq.s5))
                           + (dot_u32_q4_q8_eo(qw.z, xq.s2, xq.s6) + dot_u32_q4_q8_eo(qw.w, xq.s3, xq.s7));

            const uint pair = packed_meta[g >> 1];
            const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
            const float g_scale_dx = ((float)(pm & 0xFFu) * sstep) * xds.x;
            const float g_min = mad((float)(pm >> 8), sp.y, sp.x);
            acc = mad(g_scale_dx, (float)idot, mad(g_min, xds.y, acc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

#ifdef VMEM_NV_SUBGROUP
    acc = nv_warp_reduce_sum32(acc);
    if (lane == 0u && row < m) {
        y_out_or_partial[split_idx * m + row] = acc;
    }
#elif defined(VMEM_INTEL_SUBGROUPS)
    acc += intel_sub_group_shuffle_xor(acc, 8u);
    acc += intel_sub_group_shuffle_xor(acc, 4u);
    acc += intel_sub_group_shuffle_xor(acc, 2u);
    acc += intel_sub_group_shuffle_xor(acc, 1u);
    __local float sg_h[8];
    if ((lane & 15u) == 0u) {
        sg_h[sub_row * 2u + (lane >> 4)] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0u && row < m) {
        y_out_or_partial[split_idx * m + row] = sg_h[sub_row * 2u] + sg_h[sub_row * 2u + 1u];
    }
#else
    __local float scratch[4][33];
    scratch[sub_row][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0u && row < m) {
        __local const float* sp_l = &scratch[sub_row][0];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint j = 0u; j < 32u; j += 4u) {
            s0 += sp_l[j + 0u];
            s1 += sp_l[j + 1u];
            s2 += sp_l[j + 2u];
            s3 += sp_l[j + 3u];
        }
        y_out_or_partial[split_idx * m + row] = (s0 + s1) + (s2 + s3);
    }
#endif
}

__kernel void gemv_splitk_reduce_kernel(
    __global const float* restrict y_partial,
    __global float* restrict y_out,
    const uint m,
    const uint split_k
) {
    const uint row = (uint)get_global_id(0);
    if (row >= m) {
        return;
    }
    float sum = 0.0f;
    for (uint s = 0u; s < split_k; ++s) {
        sum += y_partial[s * m + row];
    }
    y_out[row] = sum;
}

// ============================================================================
// Mode (d): HyperVRAM v5 Unit-Stride `__local`-Staged Multi-Token Batched INT4 GEMM
// Supports ARBITRARY `batch_b >= 1` (`B <= 8` AND `B > 8` via outer `b_tile += 8` tiling!)
// Stages `8` tokens x `16` groups (`16 KiB` `__local float4`) with unit-stride coalesced loads,
// precomputes `sum_x` ONCE per workgroup (`0` `sum_x` FADD ops in weight loop!), and reduces in 1 barrier!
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
    const uint lid = (uint)get_local_id(0);
    const uint sub_row = lid >> 5;
    const uint lane = lid & 31u;
    const uint row = ((uint)get_group_id(0) << 2) + sub_row;

    __local float4 x_batch_tile[8][128]; // 8 tokens x 16 groups x 8 float4 = 16 KiB
    __local float x_batch_sums[8][16];   // 512 B
    __local float b_scratch[4][8][33];   // 4,224 B (total 20.75 KiB < 32 KiB GCN LDS!)

    float2 sp = (float2)(0.0f, 0.0f);
    if (row < m) {
        sp = super_params[row];
    }
    const float scale_step = sp.y * (1.0f / 15.0f);
    const uint row_g_base = row * groups_per_row;
    const uint x4_stride = groups_per_row * 8u;

    for (uint b_base = 0u; b_base < batch_b; b_base += 8u) {
        const uint rem_b = batch_b - b_base;
        const uint b_cnt = (rem_b < 8u) ? rem_b : 8u;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        for (uint g_tile = 0u; g_tile < groups_per_row; g_tile += 16u) {
            const uint rem_g = groups_per_row - g_tile;
            const uint tile_groups = (rem_g < 16u) ? rem_g : 16u;
            const uint tile_f4 = tile_groups * 8u;
            const uint x4_off = g_tile * 8u;

            // Unit-stride 16B coalesced load of `b_cnt` activation rows into __local SRAM!
            if (lid < tile_f4) {
                for (uint bi = 0u; bi < b_cnt; ++bi) {
                    x_batch_tile[bi][lid] = x4_batch[(b_base + bi) * x4_stride + x4_off + lid];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // Cooperative sum_x precomputation (128 threads = 8 tokens x 16 groups!)
            const uint s_bi = lid >> 4;
            const uint s_gi = lid & 15u;
            if (s_bi < b_cnt && s_gi < tile_groups) {
                const uint lb = s_gi * 8u;
                const float4 sx = ((x_batch_tile[s_bi][lb + 0u] + x_batch_tile[s_bi][lb + 1u])
                                 + (x_batch_tile[s_bi][lb + 2u] + x_batch_tile[s_bi][lb + 3u]))
                                + ((x_batch_tile[s_bi][lb + 4u] + x_batch_tile[s_bi][lb + 5u])
                                 + (x_batch_tile[s_bi][lb + 6u] + x_batch_tile[s_bi][lb + 7u]));
                x_batch_sums[s_bi][s_gi] = (sx.x + sx.y) + (sx.z + sx.w);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // Stream INT4 weights once for all `b_cnt <= 8` tokens across all 32 lanes
            // (`g_lane = lane & 15u` selects group 0..15; `half_w = lane >> 4` splits low/high 16 weights!)
            const uint g_lane = lane & 15u;
            const uint half_w = lane >> 4;
            if (row < m && g_lane < tile_groups) {
                const uint gc = g_tile + g_lane;
                const uint g = row_g_base + gc;
                const uint4 qw = packed_q4_u4[g];
                const uint pair = packed_meta[g >> 1];
                const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float g_scale = (float)(pm & 0xFFu) * scale_step;
                const float g_min = (half_w == 0u) ? mad((float)(pm >> 8), sp.y, sp.x) : 0.0f;
                const uint w_a = (half_w == 0u) ? qw.x : qw.z;
                const uint w_b = (half_w == 0u) ? qw.y : qw.w;
                const uint lb = g_lane * 8u + half_w * 4u;

                for (uint bi = 0u; bi < b_cnt; ++bi) {
                    const float p = dot_u32_q4_f4(w_a, x_batch_tile[bi][lb + 0u], x_batch_tile[bi][lb + 1u])
                                  + dot_u32_q4_f4(w_b, x_batch_tile[bi][lb + 2u], x_batch_tile[bi][lb + 3u]);
                    const float contrib = mad(g_scale, p, g_min * x_batch_sums[bi][g_lane]);
                    if (bi == 0u) acc0 += contrib;
                    else if (bi == 1u) acc1 += contrib;
                    else if (bi == 2u) acc2 += contrib;
                    else if (bi == 3u) acc3 += contrib;
                    else if (bi == 4u) acc4 += contrib;
                    else if (bi == 5u) acc5 += contrib;
                    else if (bi == 6u) acc6 += contrib;
                    else acc7 += contrib;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        b_scratch[sub_row][0][lane] = acc0;
        b_scratch[sub_row][1][lane] = acc1;
        b_scratch[sub_row][2][lane] = acc2;
        b_scratch[sub_row][3][lane] = acc3;
        b_scratch[sub_row][4][lane] = acc4;
        b_scratch[sub_row][5][lane] = acc5;
        b_scratch[sub_row][6][lane] = acc6;
        b_scratch[sub_row][7][lane] = acc7;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lane < b_cnt && row < m) {
            __local const float* sp_l = &b_scratch[sub_row][lane][0];
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint j = 0u; j < 32u; j += 4u) {
                s0 += sp_l[j + 0u];
                s1 += sp_l[j + 1u];
                s2 += sp_l[j + 2u];
                s3 += sp_l[j + 3u];
            }
            y_batch[(b_base + lane) * m + row] = (s0 + s1) + (s2 + s3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
"#;

/// Computes optimal `(use_high_occ_4row, split_k, use_q8_1_dp4a)` GEMV execution plan for `gpu` at `(m, k)`.
pub fn choose_gpu_gemv_plan(gpu: &GpuInfo, m: usize, k: usize) -> (bool, usize, bool) {
    let groups_per_row = k / GROUP_SIZE;
    let cu = (gpu.compute_units as usize).max(1);
    let use_q8_1_dp4a = gpu.nv_sm_code() >= 61 && groups_per_row >= 32;

    // Hardware wave/EU saturation threshold for 128-thread workgroups:
    // - Intel Gen9.5/Xe EUs (8 SIMD16 HW threads/WG vs 7 HW threads/EU): `cu * 2` WGs saturates 100% of EUs,
    //   preserving 4-row VGPR register reuse (`16` rows/WG) at `M >= 768` on 24-EU UHD 620.
    // - NVIDIA SMs (`40` SMs on T4 -> `160` WGs) & AMD CUs: `cu * 4` WGs; at `M <= 2048` on T4 (`128 < 160`),
    //   switches to 4-row/WG + Split-K (`512` WGs) to saturate all 40 SMs!
    let min_full_wgs = if gpu.vendor_id == 0x8086 {
        (cu * 2).max(16)
    } else {
        (cu * 4).max(16)
    };
    let wgs_16 = m.div_ceil(GEMV_INT4_ROWS_PER_WORKGROUP);
    let use_high_occ = use_q8_1_dp4a || wgs_16 < min_full_wgs;
    if !use_high_occ {
        return (false, 1, false);
    }

    let wgs_4 = m.div_ceil(GEMV_HIGH_OCC_ROWS_PER_WORKGROUP);
    let target_wgs = (min_full_wgs * 2).max(64);
    let mut split_k = 1usize;
    if wgs_4 < target_wgs && groups_per_row >= 64 {
        let desired = target_wgs.div_ceil(wgs_4).next_power_of_two().min(8);
        let max_by_k = (groups_per_row / 32).max(1);
        split_k = desired.min(max_by_k).clamp(1, 8);
    }
    (true, split_k, use_q8_1_dp4a)
}

/// Pre-compiled bundle of v5 adaptive GEMV kernels & reusable Split-K / `Q8_1` scratch buffers.
pub struct AdaptiveGpuGemvExecutor {
    pub k_fused_16row: ClKernelGuard,
    pub k_high_occ_splitk: ClKernelGuard,
    pub k_quant_q8_1: ClKernelGuard,
    pub k_q8_1_splitk: ClKernelGuard,
    pub k_splitk_reduce: ClKernelGuard,
    max_m: usize,
    max_k: usize,
    d_partial: ClBuffer<f32>,
    d_xq8_eo: ClBuffer<u32>,
    d_xd_sum: ClBuffer<f32>,
}

impl AdaptiveGpuGemvExecutor {
    pub fn new(ctx: &GpuContext, prog: &ClProgramGuard, max_m: usize, max_k: usize) -> Result<Self, String> {
        let max_groups = max_k.div_ceil(GROUP_SIZE).max(1);
        Ok(Self {
            k_fused_16row: prog.create_kernel("gemv_int4_fused_kernel")?,
            k_high_occ_splitk: prog.create_kernel("gemv_int4_high_occ_splitk_kernel")?,
            k_quant_q8_1: prog.create_kernel("quantize_x_to_q8_1_kernel")?,
            k_q8_1_splitk: prog.create_kernel("gemv_int4_q8_1_splitk_kernel")?,
            k_splitk_reduce: prog.create_kernel("gemv_splitk_reduce_kernel")?,
            max_m,
            max_k,
            d_partial: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, (max_m * 8).max(64))?,
            d_xq8_eo: ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, (max_groups * 8).max(8))?,
            d_xd_sum: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, (max_groups * 2).max(2))?,
        })
    }

    fn validate_dims(&self, m: usize, k: usize) -> Result<(), String> {
        if k < GROUP_SIZE || k % GROUP_SIZE != 0 {
            return Err(format!("AdaptiveGpuGemvExecutor requires k ({k}) to be a positive multiple of {GROUP_SIZE}"));
        }
        if m > self.max_m || k > self.max_k {
            return Err(format!(
                "AdaptiveGpuGemvExecutor shape ({m} x {k}) exceeds allocated capacity ({} x {})",
                self.max_m, self.max_k
            ));
        }
        Ok(())
    }

    pub fn scratch_vram_bytes(&self, split_k: usize, use_q8_1: bool) -> usize {
        let mut b = 0usize;
        if split_k > 1 {
            b += self.d_partial.byte_len();
        }
        if use_q8_1 {
            b += self.d_xq8_eo.byte_len() + self.d_xd_sum.byte_len();
        }
        b
    }

    /// Executes adaptive GEMV on the profiled queue and returns total hardware kernel nanoseconds.
    #[allow(clippy::too_many_arguments)]
    pub fn run_profiled(
        &self,
        ctx: &GpuContext,
        d_q4: &ClBuffer<u32>,
        d_meta: &ClBuffer<u32>,
        d_super: &ClBuffer<f32>,
        d_x: &ClBuffer<f32>,
        d_y: &ClBuffer<f32>,
        m: usize,
        k: usize,
    ) -> Result<u64, String> {
        if m == 0 {
            return Ok(0);
        }
        self.validate_dims(m, k)?;
        let (use_high_occ, split_k, use_q8_1) = choose_gpu_gemv_plan(&ctx.info, m, k);
        let gpr = (k / GROUP_SIZE) as u32;
        let m_u32 = m as u32;
        let local_128 = 128usize;

        if !use_high_occ {
            let global = m.div_ceil(GEMV_INT4_ROWS_PER_WORKGROUP) * local_128;
            self.k_fused_16row.set_arg_buffer(0, d_q4)?;
            self.k_fused_16row.set_arg_buffer(1, d_meta)?;
            self.k_fused_16row.set_arg_buffer(2, d_super)?;
            self.k_fused_16row.set_arg_buffer(3, d_x)?;
            self.k_fused_16row.set_arg_buffer(4, d_y)?;
            self.k_fused_16row.set_arg_val(5, m_u32)?;
            self.k_fused_16row.set_arg_val(6, gpr)?;
            let ev = ctx.enqueue_1d(&self.k_fused_16row, global, local_128)?;
            return ev.hardware_elapsed_ns();
        }

        let gps_raw = (k / GROUP_SIZE).div_ceil(split_k);
        let groups_per_split = gps_raw.div_ceil(32) * 32;
        let row_wgs = m.div_ceil(GEMV_HIGH_OCC_ROWS_PER_WORKGROUP);
        let out_target = if split_k > 1 { &self.d_partial } else { d_y };
        let mut hw_ns = 0u64;

        if use_q8_1 {
            let q_local = 64usize;
            let q_global = (gpr as usize).div_ceil(q_local) * q_local;
            self.k_quant_q8_1.set_arg_buffer(0, d_x)?;
            self.k_quant_q8_1.set_arg_buffer(1, &self.d_xq8_eo)?;
            self.k_quant_q8_1.set_arg_buffer(2, &self.d_xd_sum)?;
            self.k_quant_q8_1.set_arg_val(3, gpr)?;
            let ev_q = ctx.enqueue_1d(&self.k_quant_q8_1, q_global, q_local)?;

            self.k_q8_1_splitk.set_arg_buffer(0, d_q4)?;
            self.k_q8_1_splitk.set_arg_buffer(1, d_meta)?;
            self.k_q8_1_splitk.set_arg_buffer(2, d_super)?;
            self.k_q8_1_splitk.set_arg_buffer(3, &self.d_xq8_eo)?;
            self.k_q8_1_splitk.set_arg_buffer(4, &self.d_xd_sum)?;
            self.k_q8_1_splitk.set_arg_buffer(5, out_target)?;
            self.k_q8_1_splitk.set_arg_val(6, m_u32)?;
            self.k_q8_1_splitk.set_arg_val(7, gpr)?;
            self.k_q8_1_splitk.set_arg_val(8, groups_per_split as u32)?;
            let ev_m = ctx.enqueue_2d(
                &self.k_q8_1_splitk,
                [row_wgs * local_128, split_k],
                [local_128, 1],
            )?;
            hw_ns += ev_q.hardware_elapsed_ns()? + ev_m.hardware_elapsed_ns()?;
        } else {
            self.k_high_occ_splitk.set_arg_buffer(0, d_q4)?;
            self.k_high_occ_splitk.set_arg_buffer(1, d_meta)?;
            self.k_high_occ_splitk.set_arg_buffer(2, d_super)?;
            self.k_high_occ_splitk.set_arg_buffer(3, d_x)?;
            self.k_high_occ_splitk.set_arg_buffer(4, out_target)?;
            self.k_high_occ_splitk.set_arg_val(5, m_u32)?;
            self.k_high_occ_splitk.set_arg_val(6, gpr)?;
            self.k_high_occ_splitk
                .set_arg_val(7, groups_per_split as u32)?;
            let ev_m = ctx.enqueue_2d(
                &self.k_high_occ_splitk,
                [row_wgs * local_128, split_k],
                [local_128, 1],
            )?;
            hw_ns += ev_m.hardware_elapsed_ns()?;
        }

        if split_k > 1 {
            let r_local = 128usize;
            let r_global = m.div_ceil(r_local) * r_local;
            self.k_splitk_reduce.set_arg_buffer(0, &self.d_partial)?;
            self.k_splitk_reduce.set_arg_buffer(1, d_y)?;
            self.k_splitk_reduce.set_arg_val(2, m_u32)?;
            self.k_splitk_reduce.set_arg_val(3, split_k as u32)?;
            let ev_r = ctx.enqueue_1d(&self.k_splitk_reduce, r_global, r_local)?;
            hw_ns += ev_r.hardware_elapsed_ns()?;
        }
        Ok(hw_ns)
    }

    /// Executes adaptive GEMV on the zero-profiling fast production queue (`properties = 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_fast(
        &self,
        ctx: &GpuContext,
        d_q4: &ClBuffer<u32>,
        d_meta: &ClBuffer<u32>,
        d_super: &ClBuffer<f32>,
        d_x: &ClBuffer<f32>,
        d_y: &ClBuffer<f32>,
        m: usize,
        k: usize,
    ) -> Result<(), String> {
        if m == 0 {
            return Ok(());
        }
        self.validate_dims(m, k)?;
        let (use_high_occ, split_k, use_q8_1) = choose_gpu_gemv_plan(&ctx.info, m, k);
        let gpr = (k / GROUP_SIZE) as u32;
        let m_u32 = m as u32;
        let local_128 = 128usize;

        if !use_high_occ {
            let global = m.div_ceil(GEMV_INT4_ROWS_PER_WORKGROUP) * local_128;
            self.k_fused_16row.set_arg_buffer(0, d_q4)?;
            self.k_fused_16row.set_arg_buffer(1, d_meta)?;
            self.k_fused_16row.set_arg_buffer(2, d_super)?;
            self.k_fused_16row.set_arg_buffer(3, d_x)?;
            self.k_fused_16row.set_arg_buffer(4, d_y)?;
            self.k_fused_16row.set_arg_val(5, m_u32)?;
            self.k_fused_16row.set_arg_val(6, gpr)?;
            return ctx.enqueue_1d_fast(&self.k_fused_16row, global, local_128);
        }

        let gps_raw = (k / GROUP_SIZE).div_ceil(split_k);
        let groups_per_split = gps_raw.div_ceil(32) * 32;
        let row_wgs = m.div_ceil(GEMV_HIGH_OCC_ROWS_PER_WORKGROUP);
        let out_target = if split_k > 1 { &self.d_partial } else { d_y };

        if use_q8_1 {
            let q_local = 64usize;
            let q_global = (gpr as usize).div_ceil(q_local) * q_local;
            self.k_quant_q8_1.set_arg_buffer(0, d_x)?;
            self.k_quant_q8_1.set_arg_buffer(1, &self.d_xq8_eo)?;
            self.k_quant_q8_1.set_arg_buffer(2, &self.d_xd_sum)?;
            self.k_quant_q8_1.set_arg_val(3, gpr)?;
            ctx.enqueue_1d_fast(&self.k_quant_q8_1, q_global, q_local)?;

            self.k_q8_1_splitk.set_arg_buffer(0, d_q4)?;
            self.k_q8_1_splitk.set_arg_buffer(1, d_meta)?;
            self.k_q8_1_splitk.set_arg_buffer(2, d_super)?;
            self.k_q8_1_splitk.set_arg_buffer(3, &self.d_xq8_eo)?;
            self.k_q8_1_splitk.set_arg_buffer(4, &self.d_xd_sum)?;
            self.k_q8_1_splitk.set_arg_buffer(5, out_target)?;
            self.k_q8_1_splitk.set_arg_val(6, m_u32)?;
            self.k_q8_1_splitk.set_arg_val(7, gpr)?;
            self.k_q8_1_splitk.set_arg_val(8, groups_per_split as u32)?;
            ctx.enqueue_2d_fast(
                &self.k_q8_1_splitk,
                [row_wgs * local_128, split_k],
                [local_128, 1],
            )?;
        } else {
            self.k_high_occ_splitk.set_arg_buffer(0, d_q4)?;
            self.k_high_occ_splitk.set_arg_buffer(1, d_meta)?;
            self.k_high_occ_splitk.set_arg_buffer(2, d_super)?;
            self.k_high_occ_splitk.set_arg_buffer(3, d_x)?;
            self.k_high_occ_splitk.set_arg_buffer(4, out_target)?;
            self.k_high_occ_splitk.set_arg_val(5, m_u32)?;
            self.k_high_occ_splitk.set_arg_val(6, gpr)?;
            self.k_high_occ_splitk
                .set_arg_val(7, groups_per_split as u32)?;
            ctx.enqueue_2d_fast(
                &self.k_high_occ_splitk,
                [row_wgs * local_128, split_k],
                [local_128, 1],
            )?;
        }

        if split_k > 1 {
            let r_local = 128usize;
            let r_global = m.div_ceil(r_local) * r_local;
            self.k_splitk_reduce.set_arg_buffer(0, &self.d_partial)?;
            self.k_splitk_reduce.set_arg_buffer(1, d_y)?;
            self.k_splitk_reduce.set_arg_val(2, m_u32)?;
            self.k_splitk_reduce.set_arg_val(3, split_k as u32)?;
            ctx.enqueue_1d_fast(&self.k_splitk_reduce, r_global, r_local)?;
        }
        Ok(())
    }
}

/// Exact FP32 ground-truth GEMV (`y = W * x`, `W` row-major `[m, k]`) with FP64 inner accumulation.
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
        let xp = unsafe { xp_base.add(cg * GROUP_SIZE) };
        let v0 = unsafe { _mm256_loadu_ps(xp) };
        let v1 = unsafe { _mm256_loadu_ps(xp.add(8)) };
        let v2 = unsafe { _mm256_loadu_ps(xp.add(16)) };
        let v3 = unsafe { _mm256_loadu_ps(xp.add(24)) };
        let sum256 = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
        unsafe { *out.get_unchecked_mut(cg) = hsum256_ps(sum256) };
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

    while local_r + 4 <= n_rows {
        let r0 = row_start + local_r;
        let r1 = r0 + 1;
        let r2 = r0 + 2;
        let r3 = r0 + 3;

        let sm0 = unsafe { *sp_ptr.add(r0 * 2) };
        let st0 = unsafe { *sp_ptr.add(r0 * 2 + 1) };
        let ss0 = st0 * (1.0 / 15.0);

        let sm1 = unsafe { *sp_ptr.add(r1 * 2) };
        let st1 = unsafe { *sp_ptr.add(r1 * 2 + 1) };
        let ss1 = st1 * (1.0 / 15.0);

        let sm2 = unsafe { *sp_ptr.add(r2 * 2) };
        let st2 = unsafe { *sp_ptr.add(r2 * 2 + 1) };
        let ss2 = st2 * (1.0 / 15.0);

        let sm3 = unsafe { *sp_ptr.add(r3 * 2) };
        let st3 = unsafe { *sp_ptr.add(r3 * 2 + 1) };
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
            let xp = unsafe { x_ptr.add(cg * 32) };
            let x0 = unsafe { _mm256_loadu_ps(xp) };
            let x1 = unsafe { _mm256_loadu_ps(xp.add(8)) };
            let x2 = unsafe { _mm256_loadu_ps(xp.add(16)) };
            let x3 = unsafe { _mm256_loadu_ps(xp.add(24)) };
            let sum_x = unsafe { *xg_ptr.add(cg) };

            macro_rules! accum_row {
                ($gb:expr, $sm:expr, $st:expr, $ss:expr, $vacc:ident, $macc:ident) => {{
                    let g = $gb + cg;
                    let pair = unsafe { *meta_ptr.add(g >> 1) };
                    let pm = if (g & 1) == 0 {
                        pair & 0xFFFF
                    } else {
                        pair >> 16
                    };
                    let g_scale = ((pm & 0xFF) as f32) * $ss;
                    let g_min = ((pm >> 8) as f32).mul_add($st, $sm);
                    $macc = g_min.mul_add(sum_x, $macc);

                    let wp = unsafe { q4_ptr.add(g * 4) };
                    let q0 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *wp } as i32), shifts),
                        mask_0f,
                    ));
                    let q1 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *wp.add(1) } as i32), shifts),
                        mask_0f,
                    ));
                    let q2 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *wp.add(2) } as i32), shifts),
                        mask_0f,
                    ));
                    let q3 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *wp.add(3) } as i32), shifts),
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

        unsafe {
            *y_slice.get_unchecked_mut(local_r) = hsum256_ps(vacc0) + macc0;
            *y_slice.get_unchecked_mut(local_r + 1) = hsum256_ps(vacc1) + macc1;
            *y_slice.get_unchecked_mut(local_r + 2) = hsum256_ps(vacc2) + macc2;
            *y_slice.get_unchecked_mut(local_r + 3) = hsum256_ps(vacc3) + macc3;
        }
        local_r += 4;
    }

    while local_r < n_rows {
        let row = row_start + local_r;
        let s_min = unsafe { *sp_ptr.add(row * 2) };
        let step = unsafe { *sp_ptr.add(row * 2 + 1) };
        let scale_step = step * (1.0 / 15.0);
        let mut vacc = _mm256_setzero_ps();
        let mut macc = 0.0f32;
        let row_g_base = row * groups_per_row;

        for cg in 0..groups_per_row {
            let g = row_g_base + cg;
            let pair = unsafe { *meta_ptr.add(g >> 1) };
            let pm = if (g & 1) == 0 {
                pair & 0xFFFF
            } else {
                pair >> 16
            };
            let g_scale = ((pm & 0xFF) as f32) * scale_step;
            let g_min = ((pm >> 8) as f32).mul_add(step, s_min);
            macc = g_min.mul_add(unsafe { *xg_ptr.add(cg) }, macc);

            let wp = unsafe { q4_ptr.add(g * 4) };
            let xp = unsafe { x_ptr.add(cg * 32) };
            let q0 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *wp } as i32), shifts),
                mask_0f,
            ));
            let q1 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *wp.add(1) } as i32), shifts),
                mask_0f,
            ));
            let q2 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *wp.add(2) } as i32), shifts),
                mask_0f,
            ));
            let q3 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *wp.add(3) } as i32), shifts),
                mask_0f,
            ));

            let p01 = _mm256_fmadd_ps(
                q1,
                unsafe { _mm256_loadu_ps(xp.add(8)) },
                _mm256_mul_ps(q0, unsafe { _mm256_loadu_ps(xp) }),
            );
            let p23 = _mm256_fmadd_ps(
                q3,
                unsafe { _mm256_loadu_ps(xp.add(24)) },
                _mm256_mul_ps(q2, unsafe { _mm256_loadu_ps(xp.add(16)) }),
            );
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(g_scale), _mm256_add_ps(p01, p23), vacc);
        }

        unsafe { *y_slice.get_unchecked_mut(local_r) = hsum256_ps(vacc) + macc };
        local_r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn hsum256_ps(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    let hi128 = _mm256_extractf128_ps::<1>(v);
    let lo128 = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let sums2 = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums2)
}

/// CPU AVX2 + FMA3 Fused INT4 GEMV (`y = dequant_reg(W_q4) * x`) with 4-row register tiling
/// and `< 80 ns` lock-free Spin-Park multi-core dispatch via [`GemvPool`].
pub fn cpu_gemv_int4_avx2(w_q4: &Group32Int4Tensor, x: &[f32], m: usize, k: usize, y: &mut [f32]) {
    assert_eq!(w_q4.num_elements, m * k);
    assert_eq!(x.len(), k);
    assert_eq!(y.len(), m);
    assert!(k >= GROUP_SIZE && k % GROUP_SIZE == 0);
    if m == 0 {
        return;
    }
    let total_groups = (m * k) / GROUP_SIZE;
    assert!(w_q4.packed_q4.len() >= total_groups * U32_PER_GROUP);
    assert!(w_q4.packed_meta.len() >= total_groups.div_ceil(2));
    assert!(w_q4.super_params.len() >= m * 2);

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

            if m * k >= 131_072 && m >= 32 {
                let pool = GemvPool::global();
                let workers = pool.num_threads().min(m / 16).max(1);
                if workers > 1 {
                    let mut rows_per = m.div_ceil(workers);
                    if rows_per % 4 != 0 {
                        rows_per += 4 - (rows_per % 4);
                    }
                    let active = m.div_ceil(rows_per).max(1);
                    if active > 1 {
                        let xs_ref: &[f32] = x_group_sums;
                        let y_addr = y.as_mut_ptr() as usize;
                        pool.execute_parallel(active, |tid, _| {
                            let r_start = tid * rows_per;
                            if r_start < m {
                                let take = (m - r_start).min(rows_per);
                                let y_sl = unsafe {
                                    core::slice::from_raw_parts_mut(
                                        (y_addr as *mut f32).add(r_start),
                                        take,
                                    )
                                };
                                unsafe {
                                    cpu_gemv_int4_avx2_rows(
                                        w_q4,
                                        x,
                                        xs_ref,
                                        groups_per_row,
                                        r_start,
                                        y_sl,
                                    );
                                }
                            }
                        });
                        return;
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
#[allow(clippy::too_many_arguments)]
unsafe fn cpu_gemm_int4_batch_rows_avx2(
    w_q4: &Group32Int4Tensor,
    x_chunk: &[f32],
    x_chunk_sums: &[f32],
    b_cnt: usize,
    m: usize,
    k: usize,
    row_start: usize,
    row_count: usize,
    y_chunk_base: *mut f32,
) {
    use core::arch::x86_64::*;

    let groups_per_row = k / GROUP_SIZE;
    let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let mask_0f = _mm256_set1_epi32(0x0F);

    let q4_ptr = w_q4.packed_q4.as_ptr();
    let meta_ptr = w_q4.packed_meta.as_ptr();
    let sp_ptr = w_q4.super_params.as_ptr();
    let x_base = x_chunk.as_ptr();

    for row in row_start..(row_start + row_count) {
        let s_min = unsafe { *sp_ptr.add(row * 2) };
        let step = unsafe { *sp_ptr.add(row * 2 + 1) };
        let scale_step = step * (1.0 / 15.0);
        let row_g_base = row * groups_per_row;

        let mut vaccs = [_mm256_setzero_ps(); GEMM_INT4_BATCH_MAX_B];
        let mut maccs = [0.0f32; GEMM_INT4_BATCH_MAX_B];

        // Unpack `W_q4` ONCE in YMM registers and dot against all `b_cnt <= 8` token vectors!
        for cg in 0..groups_per_row {
            let g = row_g_base + cg;
            let pair = unsafe { *meta_ptr.add(g >> 1) };
            let pm = if (g & 1) == 0 {
                pair & 0xFFFF
            } else {
                pair >> 16
            };
            let g_scale_v = _mm256_set1_ps(((pm & 0xFF) as f32) * scale_step);
            let g_min = ((pm >> 8) as f32).mul_add(step, s_min);

            let wp = unsafe { q4_ptr.add(g * 4) };
            let q0 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *wp } as i32), shifts),
                mask_0f,
            ));
            let q1 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *wp.add(1) } as i32), shifts),
                mask_0f,
            ));
            let q2 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *wp.add(2) } as i32), shifts),
                mask_0f,
            ));
            let q3 = _mm256_cvtepi32_ps(_mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *wp.add(3) } as i32), shifts),
                mask_0f,
            ));

            let col_off = cg * 32;
            for bi in 0..b_cnt {
                let xp = unsafe { x_base.add(bi * k + col_off) };
                let p01 = _mm256_fmadd_ps(
                    q1,
                    unsafe { _mm256_loadu_ps(xp.add(8)) },
                    _mm256_mul_ps(q0, unsafe { _mm256_loadu_ps(xp) }),
                );
                let p23 = _mm256_fmadd_ps(
                    q3,
                    unsafe { _mm256_loadu_ps(xp.add(24)) },
                    _mm256_mul_ps(q2, unsafe { _mm256_loadu_ps(xp.add(16)) }),
                );
                vaccs[bi] = _mm256_fmadd_ps(g_scale_v, _mm256_add_ps(p01, p23), vaccs[bi]);
                maccs[bi] = g_min.mul_add(
                    unsafe { *x_chunk_sums.get_unchecked(bi * groups_per_row + cg) },
                    maccs[bi],
                );
            }
        }

        for bi in 0..b_cnt {
            unsafe { *y_chunk_base.add(bi * m + row) = hsum256_ps(vaccs[bi]) + maccs[bi] };
        }
    }
}

/// Multi-Token Batched CPU AVX2+FMA3 Fused INT4 GEMM (`y_batch[b, m] = dequant_reg(W_q4)[m, k] * x_batch[b, k]`).
///
/// v5 Upgrade: Parallelized across all threads of the `< 80 ns` lock-free Spin-Park [`GemvPool`]
/// while reading `W_q4` once per 8-token register tile!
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
    assert!(k >= GROUP_SIZE && k % GROUP_SIZE == 0);
    if batch_b == 0 || m == 0 {
        return;
    }
    if batch_b == 1 {
        cpu_gemv_int4_avx2(w_q4, x_batch, m, k, y_batch);
        return;
    }
    let total_groups = (m * k) / GROUP_SIZE;
    assert!(w_q4.packed_q4.len() >= total_groups * U32_PER_GROUP);
    assert!(w_q4.packed_meta.len() >= total_groups.div_ceil(2));
    assert!(w_q4.super_params.len() >= m * 2);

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

            let pool = GemvPool::global();
            let workers = if m * k * batch_b >= 65_536 && m >= 16 {
                pool.num_threads().min(m / 4).max(1)
            } else {
                1
            };
            let rows_per = m.div_ceil(workers);
            let active = m.div_ceil(rows_per).max(1);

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

                let x_chunk = &x_batch[b0 * k..(b0 + b_cnt) * k];
                let sums_ref: &[f32] = &sums[..b_cnt * gpr];
                let y_chunk_addr = unsafe { y_batch.as_mut_ptr().add(b0 * m) } as usize;

                if active > 1 {
                    pool.execute_parallel(active, |tid, _| {
                        let r_start = tid * rows_per;
                        if r_start < m {
                            let take = (m - r_start).min(rows_per);
                            unsafe {
                                cpu_gemm_int4_batch_rows_avx2(
                                    w_q4,
                                    x_chunk,
                                    sums_ref,
                                    b_cnt,
                                    m,
                                    k,
                                    r_start,
                                    take,
                                    y_chunk_addr as *mut f32,
                                );
                            }
                        }
                    });
                } else {
                    unsafe {
                        cpu_gemm_int4_batch_rows_avx2(
                            w_q4,
                            x_chunk,
                            sums_ref,
                            b_cnt,
                            m,
                            k,
                            0,
                            m,
                            y_chunk_addr as *mut f32,
                        );
                    }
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
#[allow(clippy::too_many_arguments)]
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

    let d_x = ctx.upload_slice(CL_MEM_READ_ONLY, x)?;
    let d_y = ctx.alloc_buffer::<f32>(CL_MEM_WRITE_ONLY, m)?;
    let mut y_out = vec![0.0f32; m];

    let logical_fp32_bytes = (m * k + k + m) * 4;
    let k4 = (k / 4) as u32;
    let m_u32 = m as u32;
    let local_128 = 128usize;
    let global_fp32 = m.div_ceil(2) * local_128;

    // (a) GPU FP32 GEMV baseline (scoped so d_w_fp32 is freed immediately after!)
    let gpu_fp32 = {
        let d_w_fp32 = ctx.upload_slice(CL_MEM_READ_ONLY, w_fp32)?;
        let vram_bytes = d_w_fp32.byte_len() + d_x.byte_len() + d_y.byte_len();

        k_fp32.set_arg_buffer(0, &d_w_fp32)?;
        k_fp32.set_arg_buffer(1, &d_x)?;
        k_fp32.set_arg_buffer(2, &d_y)?;
        k_fp32.set_arg_val(3, m_u32)?;
        k_fp32.set_arg_val(4, k4)?;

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

        let global_deq = w_q4.num_groups.div_ceil(local_128) * local_128;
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

    // (c) HyperVRAM v5 Adaptive Unit-Stride `__local`-Staged / Split-K Fused INT4 In-Register GEMV
    let gpu_hypervram_fused_int4 = {
        let (_, split_k, use_q8_1) = choose_gpu_gemv_plan(&ctx.info, m, k);
        let exec = AdaptiveGpuGemvExecutor::new(&ctx, &prog, m, k)?;
        let vram_bytes = int4_vram_bytes
            + d_x.byte_len()
            + d_y.byte_len()
            + exec.scratch_vram_bytes(split_k, use_q8_1);
        let physical_traffic = w_q4.total_bytes() + (k * 4) + (m * 4);

        let _ = exec.run_profiled(&ctx, &d_q4, &d_meta, &d_super, &d_x, &d_y, m, k)?;

        let mut total_hw_ns = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            total_hw_ns += exec.run_profiled(&ctx, &d_q4, &d_meta, &d_super, &d_x, &d_y, m, k)?;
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
    let w_q4 = Group32Int4Tensor::quantize(&w_fp32, k);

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
