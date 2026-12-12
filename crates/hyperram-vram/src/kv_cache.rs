// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Kernel Suite 2: Compressed LLM `KV-Cache` Multi-Head / Grouped-Query Flash-Decoding & Sub-Linear Context.
//!
//! v5 Silicon-Ceiling Upgrades:
//! - **2D `(kv_group, split_k)` GQA Query-Group Co-Tiling** (`flash_decode_kv_int4_gqa_splitk_kernel`
//!   + `flash_decode_kv_splitk_reduce_kernel`): reads `K_q4` and `V_q4` **once** per GQA query group
//!   (`4x–8x` fewer VRAM reads!) while saturating all GPU SMs/CUs via `split_k` sequence parallelism.
//! - **Zero (`0`) Inner-Loop Barriers + `512 B` Unit-Stride Coalesced 8-Nibble `V_q4` Pass-2**:
//!   eliminates the `188`-barrier/head storm and `8x` discarded nibble reads.
//! - **Coalesced Head-Dim-Major Transposed `V` Kernel** (`flash_decode_kv_int4_transposed_v_kernel`
//!   over [`TransposedVq4Tensor`]).
//! - **2D Tiled Causal Batch Prefill** (`flash_prefill_kv_int4_gqa_tiled_kernel`): co-tiles
//!   `4` causal query tokens x `4` GQA heads per workgroup, avoiding $O(B^2)$ global KV re-reads.
//! - **`FWHT + 2-bit KIVI + 1-bit QJL` (`14x+` Context)** ([`cpu_attention_kv_fwht_kivi_qjl`]) and
//!   **`Quest` `FP16` (`F16C`) Per-Page Bounding-Box Sub-Linear Pruning** ([`cpu_attention_kv_int4_quest_pruned`]
//!   & GPU `flash_decode_kv_int4_quest_kernel`).
//! - **8T Multithreaded `GemvPool` Zero-Alloc CPU Online-Softmax** with `< 1 ULP` AVX2 `fast_exp256_ps`
//!   and GQA register co-tiling (`0` heap allocations per attention call!).

use std::time::Instant;

use crate::cpu_kernels::GemvPool;
use crate::gemv::hsum256_ps;
use crate::opencl::{
    ClBuffer, ClKernelGuard, ClProgramGuard, GpuContext, GpuInfo, CL_MEM_READ_ONLY,
    CL_MEM_READ_WRITE, CL_MEM_WRITE_ONLY,
};
use crate::quant::{
    cosine_similarity, fwht_inplace, fwht_rademacher_forward, fwht_rademacher_inverse,
    generate_llm_tensor, max_abs_error, FwhtKiviQjlKvCache, Group32Int4Tensor,
    QuestPageBoundsIndex, TransposedVq4Tensor, GROUP_SIZE, U32_PER_GROUP,
};

/// Power-of-two KV super-page token granularity (`256` tokens = `1 << 8`).
pub const KV_PAGE_SHIFT: u32 = 8;
pub const KV_PAGE_TOKENS: usize = 1 << KV_PAGE_SHIFT; // 256 tokens

/// Maximum GQA query heads co-tiled inside a single 2D `(kv_group, split_k)` GPU workgroup.
pub const KV_GQA_MAX_GROUP_TILE: usize = 4;

/// Portable OpenCL C 1.2 + Vendor-Specialized (`NVIDIA PTX shfl.sync`, `Intel Subgroups/FP16`,
/// `AMD amd_bfe`) source for FP32 KV, Backwards-Compatible INT4 KV & Causal-Batch INT4 KV,
/// 2D `(kv_group, split_k)` GQA Co-Tiled Flash-Decoding, 2D Tiled Causal Batch Prefill,
/// Coalesced Transposed-`V`, and `Quest` Sub-Linear Page-Pruned Flash-Decoding.
pub const KV_ATTENTION_OPENCL_SOURCE: &str = r#"
#if defined(VMEM_AMD_MEDIA_OPS2) || defined(VMEM_AMD_MEDIA_OPS)
#pragma OPENCL EXTENSION cl_amd_media_ops : enable
#pragma OPENCL EXTENSION cl_amd_media_ops2 : enable
#define VMEM_KV_NIB0(u)     amd_bfe((u), 0u, 4u)
#define VMEM_KV_NIB(u, sh)  amd_bfe((u), (sh), 4u)
#define VMEM_KV_NIB7(u)     ((u) >> 28)
#else
#define VMEM_KV_NIB0(u)     ((u) & 0xFu)
#define VMEM_KV_NIB(u, sh)  (((u) >> (sh)) & 0xFu)
#define VMEM_KV_NIB7(u)     ((u) >> 28)
#endif

#ifdef VMEM_INTEL_SUBGROUPS
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif

#ifdef VMEM_HAS_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

#ifdef VMEM_NV_SUBGROUP
inline float kv_nv_warp_max32(float v) {
    float t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v = fmax(v, t);
    asm volatile("shfl.sync.bfly.b32 %0, %1,  8, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v = fmax(v, t);
    asm volatile("shfl.sync.bfly.b32 %0, %1,  4, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v = fmax(v, t);
    asm volatile("shfl.sync.bfly.b32 %0, %1,  2, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v = fmax(v, t);
    asm volatile("shfl.sync.bfly.b32 %0, %1,  1, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v = fmax(v, t);
    return v;
}
inline float kv_nv_warp_sum32(float v) {
    float t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1,  8, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1,  4, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1,  2, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1,  1, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v)); v += t;
    return v;
}
#endif

inline float kv_dot_u32_q4(uint u, __local const float* qp) {
    float s0 = mad((float)VMEM_KV_NIB0(u),     qp[0], (float)VMEM_KV_NIB(u, 16u) * qp[4]);
    float s1 = mad((float)VMEM_KV_NIB(u,  4u), qp[1], (float)VMEM_KV_NIB(u, 20u) * qp[5]);
    float s2 = mad((float)VMEM_KV_NIB(u,  8u), qp[2], (float)VMEM_KV_NIB(u, 24u) * qp[6]);
    float s3 = mad((float)VMEM_KV_NIB(u, 12u), qp[3], (float)VMEM_KV_NIB7(u)     * qp[7]);
    return (s0 + s1) + (s2 + s3);
}

inline float kv_dot32_q4_u4(uint4 kw, __local const float* qp) {
    return (kv_dot_u32_q4(kw.x, qp)      + kv_dot_u32_q4(kw.y, qp + 8))
         + (kv_dot_u32_q4(kw.z, qp + 16) + kv_dot_u32_q4(kw.w, qp + 24));
}

// Baseline GPU FP32 KV-Cache Multi-Head Flash-Decoding Attention (1 workgroup = 128 threads per query head).
__kernel void flash_decode_kv_fp32_kernel(
    __global const float* restrict q,
    __global const float4* restrict k_f4,
    __global const float* restrict v_fp32,
    __global float* restrict out,
    const uint seq_len,
    const uint head_dim,
    const uint gqa_ratio,
    const float inv_sqrt_d
) {
    const uint lid = (uint)get_local_id(0);
    const uint q_h = (uint)get_group_id(0);
    const uint kv_h = q_h / gqa_ratio;
    const uint d4 = head_dim >> 2;

    __local float q_local[256];
    __local float scores[1024];
    __local float scratch[128];

    for (uint d = lid; d < head_dim; d += 128u) {
        q_local[d] = q[q_h * head_dim + d];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_prev = -1.0e30f;
    float l_prev = 0.0f;

    for (uint t_base = 0u; t_base < seq_len; t_base += 1024u) {
        const uint rem = seq_len - t_base;
        const uint tile_len = (rem < 1024u) ? rem : 1024u;

        const uint tok_lane = lid >> 2;
        const uint sub_lane = lid & 3u;
        for (uint i_base = 0u; i_base < tile_len; i_base += 32u) {
            const uint i = i_base + tok_lane;
            float part = 0.0f;
            if (i < tile_len) {
                const uint tok_idx = kv_h * seq_len + (t_base + i);
                const uint k4_base = tok_idx * d4;
                for (uint c4 = sub_lane; c4 < d4; c4 += 4u) {
                    float4 kv = k_f4[k4_base + c4];
                    uint qb = c4 * 4u;
                    part = mad(kv.x, q_local[qb + 0u], part);
                    part = mad(kv.y, q_local[qb + 1u], part);
                    part = mad(kv.z, q_local[qb + 2u], part);
                    part = mad(kv.w, q_local[qb + 3u], part);
                }
            }
            scratch[lid] = part;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sub_lane == 0u && i < tile_len) {
                scores[i] = (scratch[lid] + scratch[lid + 1u] + scratch[lid + 2u] + scratch[lid + 3u]) * inv_sqrt_d;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        float local_max = -1.0e30f;
        for (uint i = lid; i < tile_len; i += 128u) {
            local_max = fmax(local_max, scores[i]);
        }
        scratch[lid] = local_max;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (lid < s) {
                scratch[lid] = fmax(scratch[lid], scratch[lid + s]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float m_tile = scratch[0];
        const float m_new = fmax(m_prev, m_tile);
        const float alpha = (l_prev == 0.0f) ? 0.0f : exp(m_prev - m_new);

        float local_sum = 0.0f;
        for (uint i = lid; i < tile_len; i += 128u) {
            float p = exp(scores[i] - m_new);
            scores[i] = p;
            local_sum += p;
        }
        scratch[lid] = local_sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (lid < s) {
                scratch[lid] += scratch[lid + s];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float l_tile = scratch[0];
        const float l_new = mad(l_prev, alpha, l_tile);

        acc0 *= alpha;
        acc1 *= alpha;

        const uint kv_head_base = kv_h * seq_len;
        if (lid < head_dim) {
            for (uint i = 0u; i < tile_len; ++i) {
                const float prob = scores[i];
                const uint v_idx = (kv_head_base + t_base + i) * head_dim + lid;
                acc0 = mad(prob, v_fp32[v_idx], acc0);
            }
        }
        if (lid + 128u < head_dim) {
            const uint d_hi = lid + 128u;
            for (uint i = 0u; i < tile_len; ++i) {
                const float prob = scores[i];
                const uint v_idx = (kv_head_base + t_base + i) * head_dim + d_hi;
                acc1 = mad(prob, v_fp32[v_idx], acc1);
            }
        }

        m_prev = m_new;
        l_prev = l_new;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    if (lid < head_dim) {
        out[q_h * head_dim + lid] = acc0 * inv_l;
    }
    if (lid + 128u < head_dim) {
        out[q_h * head_dim + lid + 128u] = acc1 * inv_l;
    }
}

// ============================================================================
// v5 Primary GPU Flash-Decoding Kernel:
// 2D `(kv_group, split_k)` GQA Query-Group Co-Tiling + 0-Inner-Barrier Pass-1 +
// `512 B` Unit-Stride Coalesced 8-Nibble `V_q4` Pass-2!
// - `get_group_id(0)` = `kv_group_idx` (`kv_h = kv_group_idx / sub_groups_per_kv`, co-tiling up
//   to `4` query heads sharing `kv_h` -> `4x` fewer `K_q4` & `V_q4` global memory reads!).
// - `get_group_id(1)` = `split_idx` (`0..split_k`, partitioning `seq_len` into `256`-token aligned
//   splits so all SMs/CUs are saturated even when `num_kv_heads` is small!).
// ============================================================================
__kernel void flash_decode_kv_int4_gqa_splitk_kernel(
    __global const float* restrict q,
    __global const uint4* restrict k_q4_u4,
    __global const uint* restrict k_meta,
    __global const float2* restrict k_super,
    __global const uint* restrict v_q4_u32,
    __global const uint* restrict v_meta,
    __global const float2* restrict v_super,
    __global float* restrict out_or_partial,
    __global float2* restrict partial_ml,
    const uint seq_len,
    const uint head_dim,
    const uint num_q_heads,
    const uint gqa_ratio,
    const uint gqa_tile_size,
    const uint sub_groups_per_kv,
    const uint pages_per_head,
    const uint page_shift,
    const uint tokens_per_split,
    const uint split_k,
    const float inv_sqrt_d
) {
    const uint lid = (uint)get_local_id(0);
    const uint kv_grp = (uint)get_group_id(0);
    const uint split_idx = (uint)get_group_id(1);

    const uint kv_h = kv_grp / sub_groups_per_kv;
    const uint sub_g = kv_grp - kv_h * sub_groups_per_kv;
    const uint q_h_base = kv_h * gqa_ratio + sub_g * gqa_tile_size;
    const uint q_rem_in_kv = (kv_h + 1u) * gqa_ratio - q_h_base;
    const uint g_cnt = (q_rem_in_kv < gqa_tile_size) ? q_rem_in_kv : gqa_tile_size;

    const uint t_split_start = split_idx * tokens_per_split;
    if (t_split_start >= seq_len) {
        if (split_k > 1u) {
            if (lid < g_cnt) {
                partial_ml[split_idx * num_q_heads + q_h_base + lid] = (float2)(-1.0e30f, 0.0f);
            }
            for (uint g = 0u; g < g_cnt; ++g) {
                for (uint d = lid; d < head_dim; d += 128u) {
                    out_or_partial[((split_idx * num_q_heads) + q_h_base + g) * head_dim + d] = 0.0f;
                }
            }
        }
        return;
    }
    const uint t_split_end_raw = t_split_start + tokens_per_split;
    const uint t_split_end = (t_split_end_raw < seq_len) ? t_split_end_raw : seq_len;

    const uint groups_per_tok = head_dim >> 5;
    const uint words_per_tok = head_dim >> 3;

    // Total __local SRAM = 4,224 + 128 + 16,384 + 2,048 + 96 = 22.34 KiB (< 32 KiB Radeon 520 LDS!)
    __local float q_local[4][264];
    __local float q_gsum[4][8];
    __local float part_scores[4][256][4]; // Reused as `scores[g][i] == part_scores[g][i][0]`!
    __local float red_buf[4][128];
    __local float sm_ctrl[4][4];          // [g][0: m_new, 1: alpha, 2: l_new]

    for (uint g = 0u; g < g_cnt; ++g) {
        const uint q_h = q_h_base + g;
        for (uint d = lid; d < head_dim; d += 128u) {
            q_local[g][(d >> 5) * 33u + (d & 31u)] = q[q_h * head_dim + d];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint gs_g = lid >> 3;
    const uint gs_cg = lid & 7u;
    if (gs_g < g_cnt && gs_cg < groups_per_tok) {
        float gs = 0.0f;
        const uint base = gs_cg * 33u;
        for (uint j = 0u; j < 32u; ++j) {
            gs += q_local[gs_g][base + j];
        }
        q_gsum[gs_g][gs_cg] = gs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float m_prev0 = -1.0e30f, m_prev1 = -1.0e30f, m_prev2 = -1.0e30f, m_prev3 = -1.0e30f;
    float l_prev0 = 0.0f,     l_prev1 = 0.0f,     l_prev2 = 0.0f,     l_prev3 = 0.0f;

    // Coalesced 8-nibble V accumulators when `head_dim == 128` (`words_per_tok == 16`: `t_lane = lid >> 4` in 0..7, `w_lane = lid & 15`)
    const int use_v128_coalesced = (words_per_tok == 16u) ? 1 : 0;
    float v0_0 = 0.0f, v0_1 = 0.0f, v0_2 = 0.0f, v0_3 = 0.0f, v0_4 = 0.0f, v0_5 = 0.0f, v0_6 = 0.0f, v0_7 = 0.0f;
    float v1_0 = 0.0f, v1_1 = 0.0f, v1_2 = 0.0f, v1_3 = 0.0f, v1_4 = 0.0f, v1_5 = 0.0f, v1_6 = 0.0f, v1_7 = 0.0f;
    float v2_0 = 0.0f, v2_1 = 0.0f, v2_2 = 0.0f, v2_3 = 0.0f, v2_4 = 0.0f, v2_5 = 0.0f, v2_6 = 0.0f, v2_7 = 0.0f;
    float v3_0 = 0.0f, v3_1 = 0.0f, v3_2 = 0.0f, v3_3 = 0.0f, v3_4 = 0.0f, v3_5 = 0.0f, v3_6 = 0.0f, v3_7 = 0.0f;

    // Fallback general head_dim accumulators (up to 256 dims = 2 floats/thread x 4 GQA heads)
    float gen_acc0_lo = 0.0f, gen_acc0_hi = 0.0f;
    float gen_acc1_lo = 0.0f, gen_acc1_hi = 0.0f;
    float gen_acc2_lo = 0.0f, gen_acc2_hi = 0.0f;
    float gen_acc3_lo = 0.0f, gen_acc3_hi = 0.0f;

    const uint kv_head_tok_base = kv_h * seq_len;
    const uint kv_super_base = kv_h * pages_per_head;

    // Step in 256-token tiles aligned to KV super-pages!
    for (uint t_base = t_split_start; t_base < t_split_end; t_base += 256u) {
        const uint rem = t_split_end - t_base;
        const uint tile_len = (rem < 256u) ? rem : 256u;

        // ====================================================================
        // Pass 1: ZERO-INNER-BARRIER Co-Tiled K_q4 Unpack & GQA Q*K^T Dot!
        // ====================================================================
        if (groups_per_tok == 4u) {
            const uint tok_lane = lid >> 2; // 0..31
            const uint grp_lane = lid & 3u; // 0..3

            for (uint i_base = 0u; i_base < tile_len; i_base += 32u) {
                const uint i = i_base + tok_lane;
                if (i < tile_len) {
                    const uint tok = t_base + i;
                    const float2 sp = k_super[kv_super_base + (tok >> page_shift)];
                    const float k_scale_step = sp.y * (1.0f / 15.0f);
                    const uint g_idx = (kv_head_tok_base + tok) * 4u + grp_lane;
                    // K_q4 read ONCE from VRAM for ALL `g_cnt` GQA query heads!
                    const uint4 kw = k_q4_u4[g_idx];
                    const uint pair = k_meta[g_idx >> 1];
                    const uint pm = ((g_idx & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float g_scale = (float)(pm & 0xFFu) * k_scale_step;
                    const float g_min = mad((float)(pm >> 8), sp.y, sp.x);

                    part_scores[0][i][grp_lane] = mad(g_scale, kv_dot32_q4_u4(kw, &q_local[0][grp_lane * 33u]), g_min * q_gsum[0][grp_lane]);
                    if (g_cnt > 1u) {
                        part_scores[1][i][grp_lane] = mad(g_scale, kv_dot32_q4_u4(kw, &q_local[1][grp_lane * 33u]), g_min * q_gsum[1][grp_lane]);
                    }
                    if (g_cnt > 2u) {
                        part_scores[2][i][grp_lane] = mad(g_scale, kv_dot32_q4_u4(kw, &q_local[2][grp_lane * 33u]), g_min * q_gsum[2][grp_lane]);
                    }
                    if (g_cnt > 3u) {
                        part_scores[3][i][grp_lane] = mad(g_scale, kv_dot32_q4_u4(kw, &q_local[3][grp_lane * 33u]), g_min * q_gsum[3][grp_lane]);
                    }
                }
            }
            // ONE SINGLE BARRIER after the entire 256-token Pass-1 loop!
            barrier(CLK_LOCAL_MEM_FENCE);

            for (uint i = lid; i < tile_len; i += 128u) {
                for (uint g = 0u; g < g_cnt; ++g) {
                    const float s = ((part_scores[g][i][0] + part_scores[g][i][1])
                                   + (part_scores[g][i][2] + part_scores[g][i][3])) * inv_sqrt_d;
                    part_scores[g][i][0] = s;
                }
            }
        } else {
            for (uint i = lid; i < tile_len; i += 128u) {
                const uint tok = t_base + i;
                const float2 sp = k_super[kv_super_base + (tok >> page_shift)];
                const float scale_step = sp.y * (1.0f / 15.0f);
                const uint g_tok = (kv_head_tok_base + tok) * groups_per_tok;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (uint cg = 0u; cg < groups_per_tok; ++cg) {
                    const uint g_idx = g_tok + cg;
                    const uint4 kw = k_q4_u4[g_idx];
                    const uint pair = k_meta[g_idx >> 1];
                    const uint pm = ((g_idx & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float g_scale = (float)(pm & 0xFFu) * scale_step;
                    const float g_min = mad((float)(pm >> 8), sp.y, sp.x);

                    d0 = mad(g_scale, kv_dot32_q4_u4(kw, &q_local[0][cg * 33u]), mad(g_min, q_gsum[0][cg], d0));
                    if (g_cnt > 1u) d1 = mad(g_scale, kv_dot32_q4_u4(kw, &q_local[1][cg * 33u]), mad(g_min, q_gsum[1][cg], d1));
                    if (g_cnt > 2u) d2 = mad(g_scale, kv_dot32_q4_u4(kw, &q_local[2][cg * 33u]), mad(g_min, q_gsum[2][cg], d2));
                    if (g_cnt > 3u) d3 = mad(g_scale, kv_dot32_q4_u4(kw, &q_local[3][cg * 33u]), mad(g_min, q_gsum[3][cg], d3));
                }
                part_scores[0][i][0] = d0 * inv_sqrt_d;
                if (g_cnt > 1u) part_scores[1][i][0] = d1 * inv_sqrt_d;
                if (g_cnt > 2u) part_scores[2][i][0] = d2 * inv_sqrt_d;
                if (g_cnt > 3u) part_scores[3][i][0] = d3 * inv_sqrt_d;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // ====================================================================
        // Online Softmax across all `g_cnt` co-tiled query heads (Vendor Subgroup / Parallel Tree Reduce!)
        // ====================================================================
        for (uint g = 0u; g < g_cnt; ++g) {
            float lmax = -1.0e30f;
            for (uint i = lid; i < tile_len; i += 128u) {
                lmax = fmax(lmax, part_scores[g][i][0]);
            }
#ifdef VMEM_NV_SUBGROUP
            lmax = kv_nv_warp_max32(lmax);
            if ((lid & 31u) == 0u) {
                red_buf[g][lid >> 5] = lmax;
            }
#elif defined(VMEM_INTEL_SUBGROUPS)
            const uint sgs = get_sub_group_size();
            if (sgs >= 32u) lmax = fmax(lmax, intel_sub_group_shuffle_xor(lmax, 16u));
            if (sgs >= 16u) lmax = fmax(lmax, intel_sub_group_shuffle_xor(lmax, 8u));
            lmax = fmax(lmax, intel_sub_group_shuffle_xor(lmax, 4u));
            lmax = fmax(lmax, intel_sub_group_shuffle_xor(lmax, 2u));
            lmax = fmax(lmax, intel_sub_group_shuffle_xor(lmax, 1u));
            if (get_sub_group_local_id() == 0u) {
                red_buf[g][get_sub_group_id()] = lmax;
            }
#else
            red_buf[g][lid] = lmax;
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#if !defined(VMEM_NV_SUBGROUP) && !defined(VMEM_INTEL_SUBGROUPS)
        if (lid < 32u) {
            for (uint g = 0u; g < g_cnt; ++g) {
                red_buf[g][lid] = fmax(
                    fmax(red_buf[g][lid], red_buf[g][lid + 32u]),
                    fmax(red_buf[g][lid + 64u], red_buf[g][lid + 96u])
                );
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#endif

        if (lid < g_cnt) {
            float m_tile = -1.0e30f;
#ifdef VMEM_NV_SUBGROUP
            const uint n_partials = 4u;
#elif defined(VMEM_INTEL_SUBGROUPS)
            const uint n_partials = get_num_sub_groups();
#else
            const uint n_partials = 32u;
#endif
            for (uint j = 0u; j < n_partials; ++j) {
                m_tile = fmax(m_tile, red_buf[lid][j]);
            }
            const float mp = (lid == 0u) ? m_prev0 : ((lid == 1u) ? m_prev1 : ((lid == 2u) ? m_prev2 : m_prev3));
            const float lp = (lid == 0u) ? l_prev0 : ((lid == 1u) ? l_prev1 : ((lid == 2u) ? l_prev2 : l_prev3));
            const float m_new = fmax(mp, m_tile);
            const float alpha = (lp == 0.0f) ? 0.0f : exp(mp - m_new);
            sm_ctrl[lid][0] = m_new;
            sm_ctrl[lid][1] = alpha;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint g = 0u; g < g_cnt; ++g) {
            const float mn = sm_ctrl[g][0];
            float lsum = 0.0f;
            for (uint i = lid; i < tile_len; i += 128u) {
                const float p = exp(part_scores[g][i][0] - mn);
                part_scores[g][i][0] = p;
                lsum += p;
            }
#ifdef VMEM_NV_SUBGROUP
            lsum = kv_nv_warp_sum32(lsum);
            if ((lid & 31u) == 0u) {
                red_buf[g][lid >> 5] = lsum;
            }
#elif defined(VMEM_INTEL_SUBGROUPS)
            const uint sgs = get_sub_group_size();
            if (sgs >= 32u) lsum += intel_sub_group_shuffle_xor(lsum, 16u);
            if (sgs >= 16u) lsum += intel_sub_group_shuffle_xor(lsum, 8u);
            lsum += intel_sub_group_shuffle_xor(lsum, 4u);
            lsum += intel_sub_group_shuffle_xor(lsum, 2u);
            lsum += intel_sub_group_shuffle_xor(lsum, 1u);
            if (get_sub_group_local_id() == 0u) {
                red_buf[g][get_sub_group_id()] = lsum;
            }
#else
            red_buf[g][lid] = lsum;
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#if !defined(VMEM_NV_SUBGROUP) && !defined(VMEM_INTEL_SUBGROUPS)
        if (lid < 32u) {
            for (uint g = 0u; g < g_cnt; ++g) {
                red_buf[g][lid] = (red_buf[g][lid] + red_buf[g][lid + 32u])
                                + (red_buf[g][lid + 64u] + red_buf[g][lid + 96u]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#endif

        if (lid < g_cnt) {
            float l_tile = 0.0f;
#ifdef VMEM_NV_SUBGROUP
            const uint n_partials = 4u;
#elif defined(VMEM_INTEL_SUBGROUPS)
            const uint n_partials = get_num_sub_groups();
#else
            const uint n_partials = 32u;
#endif
            for (uint j = 0u; j < n_partials; ++j) {
                l_tile += red_buf[lid][j];
            }
            const float lp = (lid == 0u) ? l_prev0 : ((lid == 1u) ? l_prev1 : ((lid == 2u) ? l_prev2 : l_prev3));
            sm_ctrl[lid][2] = mad(lp, sm_ctrl[lid][1], l_tile);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float a0 = sm_ctrl[0][1];
        m_prev0 = sm_ctrl[0][0]; l_prev0 = sm_ctrl[0][2];
        float a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (g_cnt > 1u) { a1 = sm_ctrl[1][1]; m_prev1 = sm_ctrl[1][0]; l_prev1 = sm_ctrl[1][2]; }
        if (g_cnt > 2u) { a2 = sm_ctrl[2][1]; m_prev2 = sm_ctrl[2][0]; l_prev2 = sm_ctrl[2][2]; }
        if (g_cnt > 3u) { a3 = sm_ctrl[3][1]; m_prev3 = sm_ctrl[3][0]; l_prev3 = sm_ctrl[3][2]; }

        // ====================================================================
        // Pass 2: `512 B` Unit-Stride Coalesced 8-Nibble `V_q4` Accumulation!
        // ====================================================================
        if (use_v128_coalesced) {
            v0_0 *= a0; v0_1 *= a0; v0_2 *= a0; v0_3 *= a0; v0_4 *= a0; v0_5 *= a0; v0_6 *= a0; v0_7 *= a0;
            if (g_cnt > 1u) { v1_0 *= a1; v1_1 *= a1; v1_2 *= a1; v1_3 *= a1; v1_4 *= a1; v1_5 *= a1; v1_6 *= a1; v1_7 *= a1; }
            if (g_cnt > 2u) { v2_0 *= a2; v2_1 *= a2; v2_2 *= a2; v2_3 *= a2; v2_4 *= a2; v2_5 *= a2; v2_6 *= a2; v2_7 *= a2; }
            if (g_cnt > 3u) { v3_0 *= a3; v3_1 *= a3; v3_2 *= a3; v3_3 *= a3; v3_4 *= a3; v3_5 *= a3; v3_6 *= a3; v3_7 *= a3; }

            const uint t_lane = lid >> 4;   // 0..7 (8 parallel tokens!)
            const uint w_lane = lid & 15u;  // 0..15 (16 contiguous u32 words = 128 dims!)
            const uint grp_d = w_lane >> 2; // 0..3

            for (uint i_base = 0u; i_base < tile_len; i_base += 8u) {
                const uint i = i_base + t_lane;
                if (i < tile_len) {
                    const uint tok = t_base + i;
                    const float2 vsp = v_super[kv_super_base + (tok >> page_shift)];
                    const float v_scale_step = vsp.y * (1.0f / 15.0f);
                    const uint tok_idx = kv_head_tok_base + tok;
                    // 128 threads read 128 CONTIGUOUS u32 words (512 B unit-stride coalesced!)
                    const uint vw = v_q4_u32[tok_idx * 16u + w_lane];
                    const uint g_idx = tok_idx * 4u + grp_d;
                    const uint pair = v_meta[g_idx >> 1];
                    const uint pm = ((g_idx & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float vs = (float)(pm & 0xFFu) * v_scale_step;
                    const float vm = mad((float)(pm >> 8), vsp.y, vsp.x);

                    const float dv0 = mad((float)VMEM_KV_NIB0(vw),     vs, vm);
                    const float dv1 = mad((float)VMEM_KV_NIB(vw,  4u), vs, vm);
                    const float dv2 = mad((float)VMEM_KV_NIB(vw,  8u), vs, vm);
                    const float dv3 = mad((float)VMEM_KV_NIB(vw, 12u), vs, vm);
                    const float dv4 = mad((float)VMEM_KV_NIB(vw, 16u), vs, vm);
                    const float dv5 = mad((float)VMEM_KV_NIB(vw, 20u), vs, vm);
                    const float dv6 = mad((float)VMEM_KV_NIB(vw, 24u), vs, vm);
                    const float dv7 = mad((float)VMEM_KV_NIB7(vw),     vs, vm);

                    const float p0 = part_scores[0][i][0];
                    v0_0 = mad(p0, dv0, v0_0); v0_1 = mad(p0, dv1, v0_1); v0_2 = mad(p0, dv2, v0_2); v0_3 = mad(p0, dv3, v0_3);
                    v0_4 = mad(p0, dv4, v0_4); v0_5 = mad(p0, dv5, v0_5); v0_6 = mad(p0, dv6, v0_6); v0_7 = mad(p0, dv7, v0_7);

                    if (g_cnt > 1u) {
                        const float p1 = part_scores[1][i][0];
                        v1_0 = mad(p1, dv0, v1_0); v1_1 = mad(p1, dv1, v1_1); v1_2 = mad(p1, dv2, v1_2); v1_3 = mad(p1, dv3, v1_3);
                        v1_4 = mad(p1, dv4, v1_4); v1_5 = mad(p1, dv5, v1_5); v1_6 = mad(p1, dv6, v1_6); v1_7 = mad(p1, dv7, v1_7);
                    }
                    if (g_cnt > 2u) {
                        const float p2 = part_scores[2][i][0];
                        v2_0 = mad(p2, dv0, v2_0); v2_1 = mad(p2, dv1, v2_1); v2_2 = mad(p2, dv2, v2_2); v2_3 = mad(p2, dv3, v2_3);
                        v2_4 = mad(p2, dv4, v2_4); v2_5 = mad(p2, dv5, v2_5); v2_6 = mad(p2, dv6, v2_6); v2_7 = mad(p2, dv7, v2_7);
                    }
                    if (g_cnt > 3u) {
                        const float p3 = part_scores[3][i][0];
                        v3_0 = mad(p3, dv0, v3_0); v3_1 = mad(p3, dv1, v3_1); v3_2 = mad(p3, dv2, v3_2); v3_3 = mad(p3, dv3, v3_3);
                        v3_4 = mad(p3, dv4, v3_4); v3_5 = mad(p3, dv5, v3_5); v3_6 = mad(p3, dv6, v3_6); v3_7 = mad(p3, dv7, v3_7);
                    }
                }
            }
        } else {
            gen_acc0_lo *= a0; gen_acc0_hi *= a0;
            if (g_cnt > 1u) { gen_acc1_lo *= a1; gen_acc1_hi *= a1; }
            if (g_cnt > 2u) { gen_acc2_lo *= a2; gen_acc2_hi *= a2; }
            if (g_cnt > 3u) { gen_acc3_lo *= a3; gen_acc3_hi *= a3; }

            if (lid < head_dim) {
                const uint grp_d = lid >> 5;
                const uint word_d = lid >> 3;
                const uint shift_d = (lid & 7u) * 4u;
                for (uint i = 0u; i < tile_len; ++i) {
                    const uint tok = t_base + i;
                    const float2 vsp = v_super[kv_super_base + (tok >> page_shift)];
                    const float v_scale_step = vsp.y * (1.0f / 15.0f);
                    const uint tok_idx = kv_head_tok_base + tok;
                    const uint g_idx = tok_idx * groups_per_tok + grp_d;
                    const uint pair = v_meta[g_idx >> 1];
                    const uint pm = ((g_idx & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float vs = (float)(pm & 0xFFu) * v_scale_step;
                    const float vm = mad((float)(pm >> 8), vsp.y, vsp.x);
                    const uint nib = VMEM_KV_NIB(v_q4_u32[tok_idx * words_per_tok + word_d], shift_d);
                    const float vv = mad((float)nib, vs, vm);
                    gen_acc0_lo = mad(part_scores[0][i][0], vv, gen_acc0_lo);
                    if (g_cnt > 1u) gen_acc1_lo = mad(part_scores[1][i][0], vv, gen_acc1_lo);
                    if (g_cnt > 2u) gen_acc2_lo = mad(part_scores[2][i][0], vv, gen_acc2_lo);
                    if (g_cnt > 3u) gen_acc3_lo = mad(part_scores[3][i][0], vv, gen_acc3_lo);
                }
            }
            if (lid + 128u < head_dim) {
                const uint d_hi = lid + 128u;
                const uint grp_d = d_hi >> 5;
                const uint word_d = d_hi >> 3;
                const uint shift_d = (d_hi & 7u) * 4u;
                for (uint i = 0u; i < tile_len; ++i) {
                    const uint tok = t_base + i;
                    const float2 vsp = v_super[kv_super_base + (tok >> page_shift)];
                    const float v_scale_step = vsp.y * (1.0f / 15.0f);
                    const uint tok_idx = kv_head_tok_base + tok;
                    const uint g_idx = tok_idx * groups_per_tok + grp_d;
                    const uint pair = v_meta[g_idx >> 1];
                    const uint pm = ((g_idx & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float vs = (float)(pm & 0xFFu) * v_scale_step;
                    const float vm = mad((float)(pm >> 8), vsp.y, vsp.x);
                    const uint nib = VMEM_KV_NIB(v_q4_u32[tok_idx * words_per_tok + word_d], shift_d);
                    const float vv = mad((float)nib, vs, vm);
                    gen_acc0_hi = mad(part_scores[0][i][0], vv, gen_acc0_hi);
                    if (g_cnt > 1u) gen_acc1_hi = mad(part_scores[1][i][0], vv, gen_acc1_hi);
                    if (g_cnt > 2u) gen_acc2_hi = mad(part_scores[2][i][0], vv, gen_acc2_hi);
                    if (g_cnt > 3u) gen_acc3_hi = mad(part_scores[3][i][0], vv, gen_acc3_hi);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Write out results (either final normalized output if `split_k == 1`, or unnormalized split partial + (m, l)!)
    if (split_k > 1u && lid < g_cnt) {
        const float mp = (lid == 0u) ? m_prev0 : ((lid == 1u) ? m_prev1 : ((lid == 2u) ? m_prev2 : m_prev3));
        const float lp = (lid == 0u) ? l_prev0 : ((lid == 1u) ? l_prev1 : ((lid == 2u) ? l_prev2 : l_prev3));
        partial_ml[split_idx * num_q_heads + q_h_base + lid] = (float2)(mp, lp);
    }

    if (use_v128_coalesced) {
        // Reduce the 8 `t_lane` streams into 128 output dimensions once at kernel exit (reusing `part_scores[g][t_lane * 32..][0..3]`)
        const uint t_lane = lid >> 4;
        const uint w_lane = lid & 15u;
        const uint d_base = w_lane * 8u;

        // Flatten [g][t_lane (0..7)][d (0..127)] inside `part_scores[g][t_lane * 32 + (d >> 2)][d & 3]`!
        part_scores[0][t_lane * 32u + w_lane * 2u + 0u][0] = v0_0;
        part_scores[0][t_lane * 32u + w_lane * 2u + 0u][1] = v0_1;
        part_scores[0][t_lane * 32u + w_lane * 2u + 0u][2] = v0_2;
        part_scores[0][t_lane * 32u + w_lane * 2u + 0u][3] = v0_3;
        part_scores[0][t_lane * 32u + w_lane * 2u + 1u][0] = v0_4;
        part_scores[0][t_lane * 32u + w_lane * 2u + 1u][1] = v0_5;
        part_scores[0][t_lane * 32u + w_lane * 2u + 1u][2] = v0_6;
        part_scores[0][t_lane * 32u + w_lane * 2u + 1u][3] = v0_7;

        if (g_cnt > 1u) {
            part_scores[1][t_lane * 32u + w_lane * 2u + 0u][0] = v1_0;
            part_scores[1][t_lane * 32u + w_lane * 2u + 0u][1] = v1_1;
            part_scores[1][t_lane * 32u + w_lane * 2u + 0u][2] = v1_2;
            part_scores[1][t_lane * 32u + w_lane * 2u + 0u][3] = v1_3;
            part_scores[1][t_lane * 32u + w_lane * 2u + 1u][0] = v1_4;
            part_scores[1][t_lane * 32u + w_lane * 2u + 1u][1] = v1_5;
            part_scores[1][t_lane * 32u + w_lane * 2u + 1u][2] = v1_6;
            part_scores[1][t_lane * 32u + w_lane * 2u + 1u][3] = v1_7;
        }
        if (g_cnt > 2u) {
            part_scores[2][t_lane * 32u + w_lane * 2u + 0u][0] = v2_0;
            part_scores[2][t_lane * 32u + w_lane * 2u + 0u][1] = v2_1;
            part_scores[2][t_lane * 32u + w_lane * 2u + 0u][2] = v2_2;
            part_scores[2][t_lane * 32u + w_lane * 2u + 0u][3] = v2_3;
            part_scores[2][t_lane * 32u + w_lane * 2u + 1u][0] = v2_4;
            part_scores[2][t_lane * 32u + w_lane * 2u + 1u][1] = v2_5;
            part_scores[2][t_lane * 32u + w_lane * 2u + 1u][2] = v2_6;
            part_scores[2][t_lane * 32u + w_lane * 2u + 1u][3] = v2_7;
        }
        if (g_cnt > 3u) {
            part_scores[3][t_lane * 32u + w_lane * 2u + 0u][0] = v3_0;
            part_scores[3][t_lane * 32u + w_lane * 2u + 0u][1] = v3_1;
            part_scores[3][t_lane * 32u + w_lane * 2u + 0u][2] = v3_2;
            part_scores[3][t_lane * 32u + w_lane * 2u + 0u][3] = v3_3;
            part_scores[3][t_lane * 32u + w_lane * 2u + 1u][0] = v3_4;
            part_scores[3][t_lane * 32u + w_lane * 2u + 1u][1] = v3_5;
            part_scores[3][t_lane * 32u + w_lane * 2u + 1u][2] = v3_6;
            part_scores[3][t_lane * 32u + w_lane * 2u + 1u][3] = v3_7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Thread `lid` (`0..127`) sums the 8 `t_lane` partial values for dimension `d = lid`!
        const uint d_row = lid >> 2;
        const uint d_col = lid & 3u;
        for (uint g = 0u; g < g_cnt; ++g) {
            float sum_d = 0.0f;
            for (uint tl = 0u; tl < 8u; ++tl) {
                sum_d += part_scores[g][tl * 32u + d_row][d_col];
            }
            const uint out_h_idx = (split_k > 1u) ? (split_idx * num_q_heads + q_h_base + g) : (q_h_base + g);
            if (split_k == 1u) {
                const float lp = (g == 0u) ? l_prev0 : ((g == 1u) ? l_prev1 : ((g == 2u) ? l_prev2 : l_prev3));
                sum_d *= (lp > 0.0f) ? (1.0f / lp) : 0.0f;
            }
            out_or_partial[out_h_idx * 128u + lid] = sum_d;
        }
    } else {
        for (uint g = 0u; g < g_cnt; ++g) {
            const float lp = (g == 0u) ? l_prev0 : ((g == 1u) ? l_prev1 : ((g == 2u) ? l_prev2 : l_prev3));
            const float scale = (split_k > 1u) ? 1.0f : ((lp > 0.0f) ? (1.0f / lp) : 0.0f);
            const float vlo = (g == 0u) ? gen_acc0_lo : ((g == 1u) ? gen_acc1_lo : ((g == 2u) ? gen_acc2_lo : gen_acc3_lo));
            const float vhi = (g == 0u) ? gen_acc0_hi : ((g == 1u) ? gen_acc1_hi : ((g == 2u) ? gen_acc2_hi : gen_acc3_hi));
            const uint out_h_idx = (split_k > 1u) ? (split_idx * num_q_heads + q_h_base + g) : (q_h_base + g);
            if (lid < head_dim) {
                out_or_partial[out_h_idx * head_dim + lid] = vlo * scale;
            }
            if (lid + 128u < head_dim) {
                out_or_partial[out_h_idx * head_dim + lid + 128u] = vhi * scale;
            }
        }
    }
}

// Exact Log-Sum-Exp Split-KV Reducer (`global = num_q_heads * 128`, `local = 128`).
__kernel void flash_decode_kv_splitk_reduce_kernel(
    __global const float* restrict partial_out,
    __global const float2* restrict partial_ml,
    __global float* restrict out,
    const uint num_q_heads,
    const uint head_dim,
    const uint split_k
) {
    const uint lid = (uint)get_local_id(0);
    const uint q_h = (uint)get_group_id(0);
    if (q_h >= num_q_heads) {
        return;
    }

    __local float sm_ml[2];
    if (lid == 0u) {
        float m_glob = -1.0e30f;
        for (uint s = 0u; s < split_k; ++s) {
            const float2 ml = partial_ml[s * num_q_heads + q_h];
            if (ml.y > 0.0f) {
                m_glob = fmax(m_glob, ml.x);
            }
        }
        float l_glob = 0.0f;
        for (uint s = 0u; s < split_k; ++s) {
            const float2 ml = partial_ml[s * num_q_heads + q_h];
            if (ml.y > 0.0f) {
                l_glob = mad(ml.y, exp(ml.x - m_glob), l_glob);
            }
        }
        sm_ml[0] = m_glob;
        sm_ml[1] = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float m_glob = sm_ml[0];
    const float inv_l = sm_ml[1];
    for (uint d = lid; d < head_dim; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < split_k; ++s) {
            const float2 ml = partial_ml[s * num_q_heads + q_h];
            if (ml.y > 0.0f) {
                const float w = exp(ml.x - m_glob) * inv_l;
                acc = mad(w, partial_out[(s * num_q_heads + q_h) * head_dim + d], acc);
            }
        }
        out[q_h * head_dim + d] = acc;
    }
}

// ============================================================================
// Coalesced Head-Dim-Major Transposed-V (`[num_kv_heads, seq_words8, head_dim]`)
// Flash-Decoding Kernel (`lid = 0..head_dim-1` reads 1 contiguous `u32` = 8 tokens!)
// ============================================================================
__kernel void flash_decode_kv_int4_transposed_v_kernel(
    __global const float* restrict q,
    __global const uint4* restrict k_q4_u4,
    __global const uint* restrict k_meta,
    __global const float2* restrict k_super,
    __global const uint* restrict v_trans_q4_t8_d,
    __global const uint* restrict v_trans_meta_d,
    __global const float2* restrict v_trans_super,
    __global float* restrict out,
    const uint seq_len,
    const uint seq_words8,
    const uint head_dim,
    const uint gqa_ratio,
    const uint pages_per_head,
    const uint page_shift,
    const float inv_sqrt_d
) {
    const uint lid = (uint)get_local_id(0);
    const uint q_h = (uint)get_group_id(0);
    const uint kv_h = q_h / gqa_ratio;
    const uint groups_per_tok = head_dim >> 5;

    __local float q_local[264];
    __local float q_gsum[8];
    __local float part_k[256][4];
    __local float red_s[128];

    for (uint d = lid; d < head_dim; d += 128u) {
        q_local[(d >> 5) * 33u + (d & 31u)] = q[q_h * head_dim + d];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < groups_per_tok) {
        float gs = 0.0f;
        uint base = lid * 33u;
        for (uint j = 0u; j < 32u; ++j) gs += q_local[base + j];
        q_gsum[lid] = gs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc0 = 0.0f, acc1 = 0.0f;
    float m_prev = -1.0e30f, l_prev = 0.0f;
    const uint page_toks = 1u << page_shift;
    const uint tile_cap = (page_toks < 256u) ? page_toks : 256u;

    for (uint t_base = 0u; t_base < seq_len; t_base += tile_cap) {
        const uint rem = seq_len - t_base;
        const uint tile_len = (rem < tile_cap) ? rem : tile_cap;
        const uint page_idx = t_base >> page_shift;

        if (groups_per_tok == 4u) {
            const uint tok_lane = lid >> 2;
            const uint grp_lane = lid & 3u;
            const float2 ksp = k_super[kv_h * pages_per_head + page_idx];
            const float k_ss = ksp.y * (1.0f / 15.0f);
            for (uint i_base = 0u; i_base < tile_len; i_base += 32u) {
                const uint i = i_base + tok_lane;
                if (i < tile_len) {
                    const uint g = (kv_h * seq_len + t_base + i) * 4u + grp_lane;
                    const uint4 kw = k_q4_u4[g];
                    const uint pair = k_meta[g >> 1];
                    const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float gs = (float)(pm & 0xFFu) * k_ss;
                    const float gm = mad((float)(pm >> 8), ksp.y, ksp.x);
                    part_k[i][grp_lane] = mad(gs, kv_dot32_q4_u4(kw, &q_local[grp_lane * 33u]), gm * q_gsum[grp_lane]);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint i = lid; i < tile_len; i += 128u) {
                part_k[i][0] = ((part_k[i][0] + part_k[i][1]) + (part_k[i][2] + part_k[i][3])) * inv_sqrt_d;
            }
        } else {
            const float2 ksp = k_super[kv_h * pages_per_head + page_idx];
            const float k_ss = ksp.y * (1.0f / 15.0f);
            for (uint i = lid; i < tile_len; i += 128u) {
                const uint g_tok = (kv_h * seq_len + t_base + i) * groups_per_tok;
                float d_acc = 0.0f;
                for (uint cg = 0u; cg < groups_per_tok; ++cg) {
                    const uint g = g_tok + cg;
                    const uint4 kw = k_q4_u4[g];
                    const uint pair = k_meta[g >> 1];
                    const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float gs = (float)(pm & 0xFFu) * k_ss;
                    const float gm = mad((float)(pm >> 8), ksp.y, ksp.x);
                    d_acc = mad(gs, kv_dot32_q4_u4(kw, &q_local[cg * 33u]), mad(gm, q_gsum[cg], d_acc));
                }
                part_k[i][0] = d_acc * inv_sqrt_d;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float lmax = -1.0e30f;
        for (uint i = lid; i < tile_len; i += 128u) lmax = fmax(lmax, part_k[i][0]);
        red_s[lid] = lmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (lid < s) red_s[lid] = fmax(red_s[lid], red_s[lid + s]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float m_new = fmax(m_prev, red_s[0]);
        const float alpha = (l_prev == 0.0f) ? 0.0f : exp(m_prev - m_new);

        float lsum = 0.0f;
        for (uint i = lid; i < tile_len; i += 128u) {
            float p = exp(part_k[i][0] - m_new);
            part_k[i][0] = p;
            lsum += p;
        }
        for (uint i = tile_len + lid; i < 256u; i += 128u) {
            part_k[i][0] = 0.0f;
        }
        red_s[lid] = lsum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (lid < s) red_s[lid] += red_s[lid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float l_new = mad(l_prev, alpha, red_s[0]);
        acc0 *= alpha;
        acc1 *= alpha;

        // Unit-stride coalesced Transposed-V Pass-2 (`lid = d` loads 8 tokens per single `u32`!)
        const float2 vsp = v_trans_super[kv_h * pages_per_head + page_idx];
        const uint tw_start = t_base >> 3;
        const uint tw_cnt = (tile_len + 7u) >> 3;

        if (lid < head_dim) {
            const uint mg = (kv_h * pages_per_head + page_idx) * head_dim + lid;
            const uint pair = v_trans_meta_d[mg >> 1];
            const uint pm = ((mg & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
            const float vs = (float)(pm & 0xFFu) * (vsp.y * (1.0f / 15.0f));
            const float vm = mad((float)(pm >> 8), vsp.y, vsp.x);

            float q_sum = 0.0f;
            float p_sum = 0.0f;
            for (uint tw = 0u; tw < tw_cnt; ++tw) {
                const uint vw = v_trans_q4_t8_d[(kv_h * seq_words8 + tw_start + tw) * head_dim + lid];
                const uint ib = tw * 8u;
                const float p0 = part_k[ib + 0u][0], p1 = part_k[ib + 1u][0], p2 = part_k[ib + 2u][0], p3 = part_k[ib + 3u][0];
                const float p4 = part_k[ib + 4u][0], p5 = part_k[ib + 5u][0], p6 = part_k[ib + 6u][0], p7 = part_k[ib + 7u][0];
                p_sum += ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                q_sum += mad((float)VMEM_KV_NIB0(vw),     p0, (float)VMEM_KV_NIB(vw,  4u) * p1)
                       + mad((float)VMEM_KV_NIB(vw,  8u), p2, (float)VMEM_KV_NIB(vw, 12u) * p3)
                       + mad((float)VMEM_KV_NIB(vw, 16u), p4, (float)VMEM_KV_NIB(vw, 20u) * p5)
                       + mad((float)VMEM_KV_NIB(vw, 24u), p6, (float)VMEM_KV_NIB7(vw)     * p7);
            }
            acc0 = mad(vs, q_sum, mad(vm, p_sum, acc0));
        }
        if (lid + 128u < head_dim) {
            const uint d_hi = lid + 128u;
            const uint mg = (kv_h * pages_per_head + page_idx) * head_dim + d_hi;
            const uint pair = v_trans_meta_d[mg >> 1];
            const uint pm = ((mg & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
            const float vs = (float)(pm & 0xFFu) * (vsp.y * (1.0f / 15.0f));
            const float vm = mad((float)(pm >> 8), vsp.y, vsp.x);

            float q_sum = 0.0f;
            float p_sum = 0.0f;
            for (uint tw = 0u; tw < tw_cnt; ++tw) {
                const uint vw = v_trans_q4_t8_d[(kv_h * seq_words8 + tw_start + tw) * head_dim + d_hi];
                const uint ib = tw * 8u;
                const float p0 = part_k[ib + 0u][0], p1 = part_k[ib + 1u][0], p2 = part_k[ib + 2u][0], p3 = part_k[ib + 3u][0];
                const float p4 = part_k[ib + 4u][0], p5 = part_k[ib + 5u][0], p6 = part_k[ib + 6u][0], p7 = part_k[ib + 7u][0];
                p_sum += ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                q_sum += mad((float)VMEM_KV_NIB0(vw),     p0, (float)VMEM_KV_NIB(vw,  4u) * p1)
                       + mad((float)VMEM_KV_NIB(vw,  8u), p2, (float)VMEM_KV_NIB(vw, 12u) * p3)
                       + mad((float)VMEM_KV_NIB(vw, 16u), p4, (float)VMEM_KV_NIB(vw, 20u) * p5)
                       + mad((float)VMEM_KV_NIB(vw, 24u), p6, (float)VMEM_KV_NIB7(vw)     * p7);
            }
            acc1 = mad(vs, q_sum, mad(vm, p_sum, acc1));
        }

        m_prev = m_new;
        l_prev = l_new;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    if (lid < head_dim) out[q_h * head_dim + lid] = acc0 * inv_l;
    if (lid + 128u < head_dim) out[q_h * head_dim + lid + 128u] = acc1 * inv_l;
}

// ============================================================================
// Backwards-Compatible 14-Arg Single-Kernel INT4 KV Flash-Decoding
// (Upgraded to ZERO inner-loop barriers!)
// ============================================================================
__kernel void flash_decode_kv_int4_kernel(
    __global const float* restrict q,
    __global const uint4* restrict k_q4_u4,
    __global const uint* restrict k_meta,
    __global const float2* restrict k_super,
    __global const uint* restrict v_q4_u32,
    __global const uint* restrict v_meta,
    __global const float2* restrict v_super,
    __global float* restrict out,
    const uint seq_len,
    const uint head_dim,
    const uint gqa_ratio,
    const uint pages_per_head,
    const uint page_shift,
    const float inv_sqrt_d
) {
    const uint lid = (uint)get_local_id(0);
    const uint q_h = (uint)get_group_id(0);
    const uint kv_h = q_h / gqa_ratio;
    const uint groups_per_tok = head_dim >> 5;
    const uint words_per_tok = head_dim >> 3;

    __local float q_local[264];
    __local float q_gsum[8];
    __local float part_k[256][4];
    __local float scratch[128];

    for (uint d = lid; d < head_dim; d += 128u) {
        q_local[(d >> 5) * 33u + (d & 31u)] = q[q_h * head_dim + d];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < groups_per_tok) {
        float gs = 0.0f;
        uint base = lid * 33u;
        for (uint j = 0u; j < 32u; ++j) {
            gs += q_local[base + j];
        }
        q_gsum[lid] = gs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_prev = -1.0e30f;
    float l_prev = 0.0f;

    for (uint t_base = 0u; t_base < seq_len; t_base += 256u) {
        const uint rem = seq_len - t_base;
        const uint tile_len = (rem < 256u) ? rem : 256u;

        if (groups_per_tok == 4u) {
            const uint tok_lane = lid >> 2;
            const uint grp_lane = lid & 3u;
            __local const float* qp = &q_local[grp_lane * 33u];
            const float qg_val = q_gsum[grp_lane];
            for (uint i_base = 0u; i_base < tile_len; i_base += 32u) {
                const uint i = i_base + tok_lane;
                if (i < tile_len) {
                    const uint tok = t_base + i;
                    const float2 sp = k_super[kv_h * pages_per_head + (tok >> page_shift)];
                    const float k_scale_step = sp.y * (1.0f / 15.0f);
                    const uint g = (kv_h * seq_len + tok) * 4u + grp_lane;
                    const uint4 kw = k_q4_u4[g];
                    const uint pair = k_meta[g >> 1];
                    const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float g_scale = (float)(pm & 0xFFu) * k_scale_step;
                    const float g_min = mad((float)(pm >> 8), sp.y, sp.x);
                    part_k[i][grp_lane] = mad(g_scale, kv_dot32_q4_u4(kw, qp), g_min * qg_val);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint i = lid; i < tile_len; i += 128u) {
                part_k[i][0] = ((part_k[i][0] + part_k[i][1]) + (part_k[i][2] + part_k[i][3])) * inv_sqrt_d;
            }
        } else {
            for (uint i = lid; i < tile_len; i += 128u) {
                const uint tok = t_base + i;
                const float2 sp = k_super[kv_h * pages_per_head + (tok >> page_shift)];
                const float scale_step = sp.y * (1.0f / 15.0f);
                const uint g_tok = (kv_h * seq_len + tok) * groups_per_tok;
                float dot_acc = 0.0f;
                for (uint cg = 0u; cg < groups_per_tok; ++cg) {
                    const uint g = g_tok + cg;
                    const uint4 kw = k_q4_u4[g];
                    const uint pair = k_meta[g >> 1];
                    const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float g_scale = (float)(pm & 0xFFu) * scale_step;
                    const float g_min = mad((float)(pm >> 8), sp.y, sp.x);
                    dot_acc = mad(g_scale, kv_dot32_q4_u4(kw, &q_local[cg * 33u]), mad(g_min, q_gsum[cg], dot_acc));
                }
                part_k[i][0] = dot_acc * inv_sqrt_d;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float local_max = -1.0e30f;
        for (uint i = lid; i < tile_len; i += 128u) {
            local_max = fmax(local_max, part_k[i][0]);
        }
        scratch[lid] = local_max;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (lid < s) scratch[lid] = fmax(scratch[lid], scratch[lid + s]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float m_new = fmax(m_prev, scratch[0]);
        const float alpha = (l_prev == 0.0f) ? 0.0f : exp(m_prev - m_new);

        float local_sum = 0.0f;
        for (uint i = lid; i < tile_len; i += 128u) {
            float p = exp(part_k[i][0] - m_new);
            part_k[i][0] = p;
            local_sum += p;
        }
        scratch[lid] = local_sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (lid < s) scratch[lid] += scratch[lid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float l_new = mad(l_prev, alpha, scratch[0]);

        acc0 *= alpha;
        acc1 *= alpha;

        const uint kv_head_tok_base = kv_h * seq_len;

        if (lid < head_dim) {
            const uint grp_d = lid >> 5;
            const uint word_d = lid >> 3;
            const uint shift_d = (lid & 7u) * 4u;
            for (uint i = 0u; i < tile_len; ++i) {
                const uint tok = t_base + i;
                const float2 vsp = v_super[kv_h * pages_per_head + (tok >> page_shift)];
                const float v_scale_step = vsp.y * (1.0f / 15.0f);
                const uint tok_idx = kv_head_tok_base + tok;
                const uint g = tok_idx * groups_per_tok + grp_d;
                const uint pair = v_meta[g >> 1];
                const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float v_scale = (float)(pm & 0xFFu) * v_scale_step;
                const float v_min = mad((float)(pm >> 8), vsp.y, vsp.x);
                const uint nib = VMEM_KV_NIB(v_q4_u32[tok_idx * words_per_tok + word_d], shift_d);
                acc0 = mad(part_k[i][0], mad((float)nib, v_scale, v_min), acc0);
            }
        }
        if (lid + 128u < head_dim) {
            const uint d_hi = lid + 128u;
            const uint grp_d = d_hi >> 5;
            const uint word_d = d_hi >> 3;
            const uint shift_d = (d_hi & 7u) * 4u;
            for (uint i = 0u; i < tile_len; ++i) {
                const uint tok = t_base + i;
                const float2 vsp = v_super[kv_h * pages_per_head + (tok >> page_shift)];
                const float v_scale_step = vsp.y * (1.0f / 15.0f);
                const uint tok_idx = kv_head_tok_base + tok;
                const uint g = tok_idx * groups_per_tok + grp_d;
                const uint pair = v_meta[g >> 1];
                const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float v_scale = (float)(pm & 0xFFu) * v_scale_step;
                const float v_min = mad((float)(pm >> 8), vsp.y, vsp.x);
                const uint nib = VMEM_KV_NIB(v_q4_u32[tok_idx * words_per_tok + word_d], shift_d);
                acc1 = mad(part_k[i][0], mad((float)nib, v_scale, v_min), acc1);
            }
        }

        m_prev = m_new;
        l_prev = l_new;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    if (lid < head_dim) out[q_h * head_dim + lid] = acc0 * inv_l;
    if (lid + 128u < head_dim) out[q_h * head_dim + lid + 128u] = acc1 * inv_l;
}

// ============================================================================
// Backwards-Compatible 14-Arg Batched Causal Append-Only INT4 KV Flash-Decoding
// (Upgraded to ZERO inner-loop barriers!)
// ============================================================================
__kernel void flash_decode_kv_int4_causal_batch_kernel(
    __global const float* restrict q_batch,
    __global const uint4* restrict k_q4_u4,
    __global const uint* restrict k_meta,
    __global const float2* restrict k_super,
    __global const uint* restrict v_q4_u32,
    __global const uint* restrict v_meta,
    __global const float2* restrict v_super,
    __global float* restrict out_batch,
    const uint base_pos,
    const uint kv_cap,
    const uint num_q_heads,
    const uint head_dim,
    const uint gqa_ratio,
    const float inv_sqrt_d
) {
    const uint lid = (uint)get_local_id(0);
    const uint wg = (uint)get_group_id(0);
    const uint bi = wg / num_q_heads;
    const uint q_h = wg - bi * num_q_heads;
    const uint kv_h = q_h / gqa_ratio;
    const uint seq_len = base_pos + bi + 1u;
    const uint groups_per_tok = head_dim >> 5;
    const uint words_per_tok = head_dim >> 3;

    __local float q_local[264];
    __local float q_gsum[8];
    __local float part_k[256][4];
    __local float scratch[128];

    for (uint d = lid; d < head_dim; d += 128u) {
        q_local[(d >> 5) * 33u + (d & 31u)] = q_batch[wg * head_dim + d];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < groups_per_tok) {
        float gs = 0.0f;
        uint base = lid * 33u;
        for (uint j = 0u; j < 32u; ++j) {
            gs += q_local[base + j];
        }
        q_gsum[lid] = gs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_prev = -1.0e30f;
    float l_prev = 0.0f;
    const uint kv_head_base = kv_h * kv_cap;

    for (uint t_base = 0u; t_base < seq_len; t_base += 256u) {
        const uint rem = seq_len - t_base;
        const uint tile_len = (rem < 256u) ? rem : 256u;

        if (groups_per_tok == 4u) {
            const uint tok_lane = lid >> 2;
            const uint grp_lane = lid & 3u;
            __local const float* qp = &q_local[grp_lane * 33u];
            const float qg_val = q_gsum[grp_lane];
            for (uint i_base = 0u; i_base < tile_len; i_base += 32u) {
                const uint i = i_base + tok_lane;
                if (i < tile_len) {
                    const uint tok_slot = kv_head_base + t_base + i;
                    const float2 sp = k_super[tok_slot];
                    const uint g = tok_slot * 4u + grp_lane;
                    const uint4 kw = k_q4_u4[g];
                    const uint pair = k_meta[g >> 1];
                    const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float g_scale = (float)(pm & 0xFFu) * (sp.y * (1.0f / 15.0f));
                    const float g_min = mad((float)(pm >> 8), sp.y, sp.x);
                    part_k[i][grp_lane] = mad(g_scale, kv_dot32_q4_u4(kw, qp), g_min * qg_val);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint i = lid; i < tile_len; i += 128u) {
                part_k[i][0] = ((part_k[i][0] + part_k[i][1]) + (part_k[i][2] + part_k[i][3])) * inv_sqrt_d;
            }
        } else {
            for (uint i = lid; i < tile_len; i += 128u) {
                const uint tok_slot = kv_head_base + t_base + i;
                const float2 sp = k_super[tok_slot];
                const float scale_step = sp.y * (1.0f / 15.0f);
                const uint g_tok = tok_slot * groups_per_tok;
                float dot_acc = 0.0f;
                for (uint cg = 0u; cg < groups_per_tok; ++cg) {
                    const uint g = g_tok + cg;
                    const uint4 kw = k_q4_u4[g];
                    const uint pair = k_meta[g >> 1];
                    const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float g_scale = (float)(pm & 0xFFu) * scale_step;
                    const float g_min = mad((float)(pm >> 8), sp.y, sp.x);
                    dot_acc = mad(g_scale, kv_dot32_q4_u4(kw, &q_local[cg * 33u]), mad(g_min, q_gsum[cg], dot_acc));
                }
                part_k[i][0] = dot_acc * inv_sqrt_d;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float local_max = -1.0e30f;
        for (uint i = lid; i < tile_len; i += 128u) {
            local_max = fmax(local_max, part_k[i][0]);
        }
        scratch[lid] = local_max;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (lid < s) scratch[lid] = fmax(scratch[lid], scratch[lid + s]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float m_new = fmax(m_prev, scratch[0]);
        const float alpha = (l_prev == 0.0f) ? 0.0f : exp(m_prev - m_new);

        float local_sum = 0.0f;
        for (uint i = lid; i < tile_len; i += 128u) {
            float p = exp(part_k[i][0] - m_new);
            part_k[i][0] = p;
            local_sum += p;
        }
        scratch[lid] = local_sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 64u; s > 0u; s >>= 1u) {
            if (lid < s) scratch[lid] += scratch[lid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float l_new = mad(l_prev, alpha, scratch[0]);

        acc0 *= alpha;
        acc1 *= alpha;

        if (lid < head_dim) {
            const uint grp_d = lid >> 5;
            const uint word_d = lid >> 3;
            const uint shift_d = (lid & 7u) * 4u;
            for (uint i = 0u; i < tile_len; ++i) {
                const uint tok_slot = kv_head_base + t_base + i;
                const float2 vsp = v_super[tok_slot];
                const uint g = tok_slot * groups_per_tok + grp_d;
                const uint pair = v_meta[g >> 1];
                const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float v_scale = (float)(pm & 0xFFu) * (vsp.y * (1.0f / 15.0f));
                const float v_min = mad((float)(pm >> 8), vsp.y, vsp.x);
                const uint nib = VMEM_KV_NIB(v_q4_u32[tok_slot * words_per_tok + word_d], shift_d);
                acc0 = mad(part_k[i][0], mad((float)nib, v_scale, v_min), acc0);
            }
        }
        if (lid + 128u < head_dim) {
            const uint d_hi = lid + 128u;
            const uint grp_d = d_hi >> 5;
            const uint word_d = d_hi >> 3;
            const uint shift_d = (d_hi & 7u) * 4u;
            for (uint i = 0u; i < tile_len; ++i) {
                const uint tok_slot = kv_head_base + t_base + i;
                const float2 vsp = v_super[tok_slot];
                const uint g = tok_slot * groups_per_tok + grp_d;
                const uint pair = v_meta[g >> 1];
                const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float v_scale = (float)(pm & 0xFFu) * (vsp.y * (1.0f / 15.0f));
                const float v_min = mad((float)(pm >> 8), vsp.y, vsp.x);
                const uint nib = VMEM_KV_NIB(v_q4_u32[tok_slot * words_per_tok + word_d], shift_d);
                acc1 = mad(part_k[i][0], mad((float)nib, v_scale, v_min), acc1);
            }
        }

        m_prev = m_new;
        l_prev = l_new;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    if (lid < head_dim) out_batch[wg * head_dim + lid] = acc0 * inv_l;
    if (lid + 128u < head_dim) out_batch[wg * head_dim + lid + 128u] = acc1 * inv_l;
}

// ============================================================================
// v5 FlashAttention-2 Tiled Causal Batch Prefill Kernel (`4` tokens/tile x GQA head,
// avoiding $O(B^2)$ global KV re-reads across prompt prefill & speculative verification!):
// `get_group_id(0)` = `q_h`, `get_group_id(1)` = `b_tile_idx` (`b_base = b_tile_idx * 4`).
// Streams `K_q4[kv_h, 0..base_pos + b_end]` and `V_q4` ONCE per 4-token causal block!
// ============================================================================
__kernel void flash_prefill_kv_int4_gqa_tiled_kernel(
    __global const float* restrict q_batch,
    __global const uint4* restrict k_q4_u4,
    __global const uint* restrict k_meta,
    __global const float2* restrict k_super,
    __global const uint* restrict v_q4_u32,
    __global const uint* restrict v_meta,
    __global const float2* restrict v_super,
    __global float* restrict out_batch,
    const uint base_pos,
    const uint b_len,
    const uint kv_cap,
    const uint num_q_heads,
    const uint head_dim,
    const uint gqa_ratio,
    const float inv_sqrt_d
) {
    const uint lid = (uint)get_local_id(0);
    const uint q_h = (uint)get_group_id(0);
    const uint b_tile = (uint)get_group_id(1);
    const uint b_base = b_tile * 4u;
    if (q_h >= num_q_heads || b_base >= b_len) {
        return;
    }
    const uint rem_b = b_len - b_base;
    const uint b_cnt = (rem_b < 4u) ? rem_b : 4u;
    const uint kv_h = q_h / gqa_ratio;
    const uint max_seq = base_pos + b_base + b_cnt;
    const uint groups_per_tok = head_dim >> 5;
    const uint words_per_tok = head_dim >> 3;

    __local float q_loc[4][264];
    __local float q_gs[4][8];
    __local float scores[4][128];
    __local float red_b[4][128];
    __local float ctrl[4][3];

    for (uint bi = 0u; bi < b_cnt; ++bi) {
        const uint q_off = ((b_base + bi) * num_q_heads + q_h) * head_dim;
        for (uint d = lid; d < head_dim; d += 128u) {
            q_loc[bi][(d >> 5) * 33u + (d & 31u)] = q_batch[q_off + d];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint sb_i = lid >> 3;
    const uint sb_c = lid & 7u;
    if (sb_i < b_cnt && sb_c < groups_per_tok) {
        float s = 0.0f;
        uint base = sb_c * 33u;
        for (uint j = 0u; j < 32u; ++j) s += q_loc[sb_i][base + j];
        q_gs[sb_i][sb_c] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float m0 = -1.0e30f, m1 = -1.0e30f, m2 = -1.0e30f, m3 = -1.0e30f;
    float l0 = 0.0f,     l1 = 0.0f,     l2 = 0.0f,     l3 = 0.0f;
    float o0_lo = 0.0f, o0_hi = 0.0f;
    float o1_lo = 0.0f, o1_hi = 0.0f;
    float o2_lo = 0.0f, o2_hi = 0.0f;
    float o3_lo = 0.0f, o3_hi = 0.0f;

    const uint kv_head_base = kv_h * kv_cap;

    for (uint t_base = 0u; t_base < max_seq; t_base += 128u) {
        const uint rem_t = max_seq - t_base;
        const uint tile_len = (rem_t < 128u) ? rem_t : 128u;

        // Stream K_q4 ONCE for all 4 causal queries `b_base + 0..b_cnt`!
        if (lid < tile_len) {
            const uint tok = t_base + lid;
            const uint tok_slot = kv_head_base + tok;
            const float2 sp = k_super[tok_slot];
            const float ss = sp.y * (1.0f / 15.0f);
            const uint g_tok = tok_slot * groups_per_tok;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint cg = 0u; cg < groups_per_tok; ++cg) {
                const uint g = g_tok + cg;
                const uint4 kw = k_q4_u4[g];
                const uint pair = k_meta[g >> 1];
                const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float gs = (float)(pm & 0xFFu) * ss;
                const float gm = mad((float)(pm >> 8), sp.y, sp.x);

                d0 = mad(gs, kv_dot32_q4_u4(kw, &q_loc[0][cg * 33u]), mad(gm, q_gs[0][cg], d0));
                if (b_cnt > 1u) d1 = mad(gs, kv_dot32_q4_u4(kw, &q_loc[1][cg * 33u]), mad(gm, q_gs[1][cg], d1));
                if (b_cnt > 2u) d2 = mad(gs, kv_dot32_q4_u4(kw, &q_loc[2][cg * 33u]), mad(gm, q_gs[2][cg], d2));
                if (b_cnt > 3u) d3 = mad(gs, kv_dot32_q4_u4(kw, &q_loc[3][cg * 33u]), mad(gm, q_gs[3][cg], d3));
            }
            scores[0][lid] = (tok <= base_pos + b_base + 0u) ? (d0 * inv_sqrt_d) : -1.0e30f;
            if (b_cnt > 1u) scores[1][lid] = (tok <= base_pos + b_base + 1u) ? (d1 * inv_sqrt_d) : -1.0e30f;
            if (b_cnt > 2u) scores[2][lid] = (tok <= base_pos + b_base + 2u) ? (d2 * inv_sqrt_d) : -1.0e30f;
            if (b_cnt > 3u) scores[3][lid] = (tok <= base_pos + b_base + 3u) ? (d3 * inv_sqrt_d) : -1.0e30f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint bi = 0u; bi < b_cnt; ++bi) {
            red_b[bi][lid] = (lid < tile_len) ? scores[bi][lid] : -1.0e30f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < b_cnt) {
            float mt = -1.0e30f;
            const uint valid_end = ((base_pos + b_base + lid + 1u) > t_base)
                ? min(tile_len, (base_pos + b_base + lid + 1u) - t_base)
                : 0u;
            for (uint j = 0u; j < valid_end; ++j) mt = fmax(mt, red_b[lid][j]);
            const float mp = (lid == 0u) ? m0 : ((lid == 1u) ? m1 : ((lid == 2u) ? m2 : m3));
            const float lp = (lid == 0u) ? l0 : ((lid == 1u) ? l1 : ((lid == 2u) ? l2 : l3));
            const float mn = fmax(mp, mt);
            const float al = (lp == 0.0f) ? 0.0f : exp(mp - mn);
            ctrl[lid][0] = mn;
            ctrl[lid][1] = al;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint bi = 0u; bi < b_cnt; ++bi) {
            const uint causal_lim = base_pos + b_base + bi;
            float p = 0.0f;
            if (lid < tile_len && (t_base + lid) <= causal_lim) {
                p = exp(scores[bi][lid] - ctrl[bi][0]);
            }
            if (lid < tile_len) scores[bi][lid] = p;
            red_b[bi][lid] = p;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < b_cnt) {
            float ls = 0.0f;
            for (uint j = 0u; j < tile_len; ++j) ls += red_b[lid][j];
            const float lp = (lid == 0u) ? l0 : ((lid == 1u) ? l1 : ((lid == 2u) ? l2 : l3));
            ctrl[lid][2] = mad(lp, ctrl[lid][1], ls);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float a0 = ctrl[0][1]; m0 = ctrl[0][0]; l0 = ctrl[0][2];
        o0_lo *= a0; o0_hi *= a0;
        if (b_cnt > 1u) { const float a1 = ctrl[1][1]; m1 = ctrl[1][0]; l1 = ctrl[1][2]; o1_lo *= a1; o1_hi *= a1; }
        if (b_cnt > 2u) { const float a2 = ctrl[2][1]; m2 = ctrl[2][0]; l2 = ctrl[2][2]; o2_lo *= a2; o2_hi *= a2; }
        if (b_cnt > 3u) { const float a3 = ctrl[3][1]; m3 = ctrl[3][0]; l3 = ctrl[3][2]; o3_lo *= a3; o3_hi *= a3; }

        // Stream V_q4 ONCE for all 4 causal queries!
        if (lid < head_dim) {
            const uint grp_d = lid >> 5;
            const uint word_d = lid >> 3;
            const uint shift_d = (lid & 7u) * 4u;
            for (uint i = 0u; i < tile_len; ++i) {
                const uint tok_slot = kv_head_base + t_base + i;
                const float2 vsp = v_super[tok_slot];
                const uint g = tok_slot * groups_per_tok + grp_d;
                const uint pair = v_meta[g >> 1];
                const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float vs = (float)(pm & 0xFFu) * (vsp.y * (1.0f / 15.0f));
                const float vm = mad((float)(pm >> 8), vsp.y, vsp.x);
                const uint nib = VMEM_KV_NIB(v_q4_u32[tok_slot * words_per_tok + word_d], shift_d);
                const float vv = mad((float)nib, vs, vm);
                o0_lo = mad(scores[0][i], vv, o0_lo);
                if (b_cnt > 1u) o1_lo = mad(scores[1][i], vv, o1_lo);
                if (b_cnt > 2u) o2_lo = mad(scores[2][i], vv, o2_lo);
                if (b_cnt > 3u) o3_lo = mad(scores[3][i], vv, o3_lo);
            }
        }
        if (lid + 128u < head_dim) {
            const uint d_hi = lid + 128u;
            const uint grp_d = d_hi >> 5;
            const uint word_d = d_hi >> 3;
            const uint shift_d = (d_hi & 7u) * 4u;
            for (uint i = 0u; i < tile_len; ++i) {
                const uint tok_slot = kv_head_base + t_base + i;
                const float2 vsp = v_super[tok_slot];
                const uint g = tok_slot * groups_per_tok + grp_d;
                const uint pair = v_meta[g >> 1];
                const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float vs = (float)(pm & 0xFFu) * (vsp.y * (1.0f / 15.0f));
                const float vm = mad((float)(pm >> 8), vsp.y, vsp.x);
                const uint nib = VMEM_KV_NIB(v_q4_u32[tok_slot * words_per_tok + word_d], shift_d);
                const float vv = mad((float)nib, vs, vm);
                o0_hi = mad(scores[0][i], vv, o0_hi);
                if (b_cnt > 1u) o1_hi = mad(scores[1][i], vv, o1_hi);
                if (b_cnt > 2u) o2_hi = mad(scores[2][i], vv, o2_hi);
                if (b_cnt > 3u) o3_hi = mad(scores[3][i], vv, o3_hi);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (uint bi = 0u; bi < b_cnt; ++bi) {
        const float lp = (bi == 0u) ? l0 : ((bi == 1u) ? l1 : ((bi == 2u) ? l2 : l3));
        const float inv_l = (lp > 0.0f) ? (1.0f / lp) : 0.0f;
        const float vlo = (bi == 0u) ? o0_lo : ((bi == 1u) ? o1_lo : ((bi == 2u) ? o2_lo : o3_lo));
        const float vhi = (bi == 0u) ? o0_hi : ((bi == 1u) ? o1_hi : ((bi == 2u) ? o2_hi : o3_hi));
        const uint out_off = ((b_base + bi) * num_q_heads + q_h) * head_dim;
        if (lid < head_dim) out_batch[out_off + lid] = vlo * inv_l;
        if (lid + 128u < head_dim) out_batch[out_off + lid + 128u] = vhi * inv_l;
    }
}

// ============================================================================
// v5 `Quest` Sub-Linear Page-Pruned GPU Flash-Decoding Kernel
// Streams ONLY the `selected_page_counts[kv_h]` critical pages (`<= max_page_budget`)!
// ============================================================================
__kernel void flash_decode_kv_int4_quest_kernel(
    __global const float* restrict q,
    __global const uint4* restrict k_q4_u4,
    __global const uint* restrict k_meta,
    __global const float2* restrict k_super,
    __global const uint* restrict v_q4_u32,
    __global const uint* restrict v_meta,
    __global const float2* restrict v_super,
    __global const uint* restrict selected_pages,
    __global const uint* restrict selected_counts,
    __global float* restrict out,
    const uint seq_len,
    const uint head_dim,
    const uint gqa_ratio,
    const uint kv_super_pages_per_head,
    const uint kv_super_page_shift,
    const uint quest_page_tokens,
    const uint max_page_budget,
    const float inv_sqrt_d
) {
    const uint lid = (uint)get_local_id(0);
    const uint q_h = (uint)get_group_id(0);
    const uint kv_h = q_h / gqa_ratio;
    const uint groups_per_tok = head_dim >> 5;
    const uint words_per_tok = head_dim >> 3;

    __local float q_local[264];
    __local float q_gsum[8];
    __local float part_k[256][4];
    __local float scratch[128];

    for (uint d = lid; d < head_dim; d += 128u) {
        q_local[(d >> 5) * 33u + (d & 31u)] = q[q_h * head_dim + d];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < groups_per_tok) {
        float gs = 0.0f;
        uint base = lid * 33u;
        for (uint j = 0u; j < 32u; ++j) gs += q_local[base + j];
        q_gsum[lid] = gs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc0 = 0.0f, acc1 = 0.0f;
    float m_prev = -1.0e30f, l_prev = 0.0f;
    const uint num_sel = selected_counts[kv_h];
    const uint kv_head_tok_base = kv_h * seq_len;

    for (uint pidx = 0u; pidx < num_sel; ++pidx) {
        const uint q_page = selected_pages[kv_h * max_page_budget + pidx];
        const uint page_t0 = q_page * quest_page_tokens;
        if (page_t0 >= seq_len) continue;
        const uint page_rem = seq_len - page_t0;
        const uint page_len = (page_rem < quest_page_tokens) ? page_rem : quest_page_tokens;

        // Sub-tile in <= 256-token chunks so `part_k[256][4]` never overflows `__local` SRAM
        // even when `quest_page_tokens > 256`!
        for (uint sub_off = 0u; sub_off < page_len; sub_off += 256u) {
            const uint t_base = page_t0 + sub_off;
            const uint sub_rem = page_len - sub_off;
            const uint tile_len = (sub_rem < 256u) ? sub_rem : 256u;

            for (uint i = lid; i < tile_len; i += 128u) {
                const uint tok = t_base + i;
                const float2 sp = k_super[kv_h * kv_super_pages_per_head + (tok >> kv_super_page_shift)];
                const float ss = sp.y * (1.0f / 15.0f);
                const uint g_tok = (kv_head_tok_base + tok) * groups_per_tok;
                float d_acc = 0.0f;
                for (uint cg = 0u; cg < groups_per_tok; ++cg) {
                    const uint g = g_tok + cg;
                    const uint4 kw = k_q4_u4[g];
                    const uint pair = k_meta[g >> 1];
                    const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float gs = (float)(pm & 0xFFu) * ss;
                    const float gm = mad((float)(pm >> 8), sp.y, sp.x);
                    d_acc = mad(gs, kv_dot32_q4_u4(kw, &q_local[cg * 33u]), mad(gm, q_gsum[cg], d_acc));
                }
                part_k[i][0] = d_acc * inv_sqrt_d;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            float lmax = -1.0e30f;
            for (uint i = lid; i < tile_len; i += 128u) lmax = fmax(lmax, part_k[i][0]);
            scratch[lid] = lmax;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = 64u; s > 0u; s >>= 1u) {
                if (lid < s) scratch[lid] = fmax(scratch[lid], scratch[lid + s]);
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            const float m_new = fmax(m_prev, scratch[0]);
            const float alpha = (l_prev == 0.0f) ? 0.0f : exp(m_prev - m_new);

            float lsum = 0.0f;
            for (uint i = lid; i < tile_len; i += 128u) {
                float p = exp(part_k[i][0] - m_new);
                part_k[i][0] = p;
                lsum += p;
            }
            scratch[lid] = lsum;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = 64u; s > 0u; s >>= 1u) {
                if (lid < s) scratch[lid] += scratch[lid + s];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            const float l_new = mad(l_prev, alpha, scratch[0]);
            acc0 *= alpha;
            acc1 *= alpha;

            if (lid < head_dim) {
                const uint grp_d = lid >> 5;
                const uint word_d = lid >> 3;
                const uint shift_d = (lid & 7u) * 4u;
                for (uint i = 0u; i < tile_len; ++i) {
                    const uint tok = t_base + i;
                    const uint tok_idx = kv_head_tok_base + tok;
                    const float2 vsp = v_super[kv_h * kv_super_pages_per_head + (tok >> kv_super_page_shift)];
                    const uint g = tok_idx * groups_per_tok + grp_d;
                    const uint pair = v_meta[g >> 1];
                    const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float vs = (float)(pm & 0xFFu) * (vsp.y * (1.0f / 15.0f));
                    const float vm = mad((float)(pm >> 8), vsp.y, vsp.x);
                    const uint nib = VMEM_KV_NIB(v_q4_u32[tok_idx * words_per_tok + word_d], shift_d);
                    acc0 = mad(part_k[i][0], mad((float)nib, vs, vm), acc0);
                }
            }
            if (lid + 128u < head_dim) {
                const uint d_hi = lid + 128u;
                const uint grp_d = d_hi >> 5;
                const uint word_d = d_hi >> 3;
                const uint shift_d = (d_hi & 7u) * 4u;
                for (uint i = 0u; i < tile_len; ++i) {
                    const uint tok = t_base + i;
                    const uint tok_idx = kv_head_tok_base + tok;
                    const float2 vsp = v_super[kv_h * kv_super_pages_per_head + (tok >> kv_super_page_shift)];
                    const uint g = tok_idx * groups_per_tok + grp_d;
                    const uint pair = v_meta[g >> 1];
                    const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float vs = (float)(pm & 0xFFu) * (vsp.y * (1.0f / 15.0f));
                    const float vm = mad((float)(pm >> 8), vsp.y, vsp.x);
                    const uint nib = VMEM_KV_NIB(v_q4_u32[tok_idx * words_per_tok + word_d], shift_d);
                    acc1 = mad(part_k[i][0], mad((float)nib, vs, vm), acc1);
                }
            }

            m_prev = m_new;
            l_prev = l_new;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    if (lid < head_dim) out[q_h * head_dim + lid] = acc0 * inv_l;
    if (lid + 128u < head_dim) out[q_h * head_dim + lid + 128u] = acc1 * inv_l;
}
"#;

/// Computes optimal 2D `(gqa_tile_size, sub_groups_per_kv, num_kv_groups, split_k, tokens_per_split)`
/// launch geometry for `flash_decode_kv_int4_gqa_splitk_kernel`.
pub fn choose_gpu_kv_splitk_plan(
    gpu: &GpuInfo,
    num_q_heads: usize,
    num_kv_heads: usize,
    seq_len: usize,
) -> (usize, usize, usize, usize, usize) {
    let gqa_ratio = (num_q_heads / num_kv_heads).max(1);
    let gqa_tile_size = gqa_ratio.min(KV_GQA_MAX_GROUP_TILE);
    let sub_groups_per_kv = gqa_ratio.div_ceil(gqa_tile_size);
    let num_kv_groups = num_kv_heads * sub_groups_per_kv;

    let cu = (gpu.compute_units as usize).max(1);
    let target_wgs = (cu * 4).max(32);
    let max_splits_by_pages = seq_len.div_ceil(KV_PAGE_TOKENS).clamp(1, 32);

    let split_k = if seq_len <= KV_PAGE_TOKENS || num_kv_groups >= target_wgs {
        1
    } else {
        let wanted = target_wgs.div_ceil(num_kv_groups).next_power_of_two();
        wanted.min(max_splits_by_pages).clamp(1, 32)
    };

    let pages_total = seq_len.div_ceil(KV_PAGE_TOKENS).max(1);
    let pages_per_split = pages_total.div_ceil(split_k).max(1);
    let tokens_per_split = pages_per_split * KV_PAGE_TOKENS;
    let actual_splits = seq_len.div_ceil(tokens_per_split).max(1);

    (
        gqa_tile_size,
        sub_groups_per_kv,
        num_kv_groups,
        actual_splits,
        tokens_per_split,
    )
}

/// Reusable 2D `(kv_group, split_k)` GQA Co-Tiled GPU Flash-Decoding executor.
pub struct GqaSplitKvGpuExecutor {
    pub k_gqa_splitk: ClKernelGuard,
    pub k_splitk_reduce: ClKernelGuard,
    max_q_heads: usize,
    max_head_dim: usize,
    max_split_k: usize,
    d_partial_out: ClBuffer<f32>,
    d_partial_ml: ClBuffer<f32>,
}

impl GqaSplitKvGpuExecutor {
    pub fn new(
        ctx: &GpuContext,
        prog: &ClProgramGuard,
        num_q_heads: usize,
        head_dim: usize,
        max_split_k: usize,
    ) -> Result<Self, String> {
        let sk = max_split_k.max(1);
        Ok(Self {
            k_gqa_splitk: prog.create_kernel("flash_decode_kv_int4_gqa_splitk_kernel")?,
            k_splitk_reduce: prog.create_kernel("flash_decode_kv_splitk_reduce_kernel")?,
            max_q_heads: num_q_heads,
            max_head_dim: head_dim,
            max_split_k: sk,
            d_partial_out: ctx
                .alloc_buffer::<f32>(CL_MEM_READ_WRITE, (sk * num_q_heads * head_dim).max(64))?,
            d_partial_ml: ctx
                .alloc_buffer::<f32>(CL_MEM_READ_WRITE, (sk * num_q_heads * 2).max(16))?,
        })
    }

    fn bounded_plan(
        &self,
        gpu: &GpuInfo,
        num_q_heads: usize,
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
    ) -> Result<(usize, usize, usize, usize, usize), String> {
        if num_kv_heads == 0 || num_q_heads == 0 || num_q_heads % num_kv_heads != 0 {
            return Err(format!(
                "GqaSplitKvGpuExecutor invalid head counts: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
            ));
        }
        if head_dim < GROUP_SIZE || head_dim % GROUP_SIZE != 0 || head_dim > 256 {
            return Err(format!("GqaSplitKvGpuExecutor unsupported head_dim={head_dim}"));
        }
        if num_q_heads > self.max_q_heads || head_dim > self.max_head_dim {
            return Err(format!(
                "GqaSplitKvGpuExecutor shape (q_heads={num_q_heads}, head_dim={head_dim}) exceeds capacity ({}, {})",
                self.max_q_heads, self.max_head_dim
            ));
        }
        let (gqa_tile, sub_per_kv, num_kv_groups, raw_split_k, raw_tps) =
            choose_gpu_kv_splitk_plan(gpu, num_q_heads, num_kv_heads, seq_len);
        if raw_split_k <= self.max_split_k {
            return Ok((gqa_tile, sub_per_kv, num_kv_groups, raw_split_k, raw_tps));
        }
        let capped_sk = self.max_split_k.max(1);
        let pages_total = seq_len.div_ceil(KV_PAGE_TOKENS).max(1);
        let pages_per_split = pages_total.div_ceil(capped_sk).max(1);
        let tokens_per_split = pages_per_split * KV_PAGE_TOKENS;
        let actual_splits = seq_len.div_ceil(tokens_per_split).clamp(1, capped_sk);
        Ok((
            gqa_tile,
            sub_per_kv,
            num_kv_groups,
            actual_splits,
            tokens_per_split,
        ))
    }

    /// Dispatches 2D `(kv_group, split_k)` GQA Co-Tiled Flash-Decoding on the profiled queue
    /// and returns total hardware kernel nanoseconds.
    #[allow(clippy::too_many_arguments)]
    pub fn run_profiled(
        &self,
        ctx: &GpuContext,
        d_q: &ClBuffer<f32>,
        d_kq4: &ClBuffer<u32>,
        d_kmeta: &ClBuffer<u32>,
        d_ksuper: &ClBuffer<f32>,
        d_vq4: &ClBuffer<u32>,
        d_vmeta: &ClBuffer<u32>,
        d_vsuper: &ClBuffer<f32>,
        d_out: &ClBuffer<f32>,
        num_q_heads: usize,
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
        pages_per_head: usize,
    ) -> Result<u64, String> {
        let (gqa_tile, sub_per_kv, num_kv_groups, split_k, tokens_per_split) =
            self.bounded_plan(&ctx.info, num_q_heads, num_kv_heads, seq_len, head_dim)?;
        let gqa_ratio = (num_q_heads / num_kv_heads) as u32;
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        let out_target = if split_k > 1 {
            &self.d_partial_out
        } else {
            d_out
        };

        self.k_gqa_splitk.set_arg_buffer(0, d_q)?;
        self.k_gqa_splitk.set_arg_buffer(1, d_kq4)?;
        self.k_gqa_splitk.set_arg_buffer(2, d_kmeta)?;
        self.k_gqa_splitk.set_arg_buffer(3, d_ksuper)?;
        self.k_gqa_splitk.set_arg_buffer(4, d_vq4)?;
        self.k_gqa_splitk.set_arg_buffer(5, d_vmeta)?;
        self.k_gqa_splitk.set_arg_buffer(6, d_vsuper)?;
        self.k_gqa_splitk.set_arg_buffer(7, out_target)?;
        self.k_gqa_splitk.set_arg_buffer(8, &self.d_partial_ml)?;
        self.k_gqa_splitk.set_arg_val(9, seq_len as u32)?;
        self.k_gqa_splitk.set_arg_val(10, head_dim as u32)?;
        self.k_gqa_splitk.set_arg_val(11, num_q_heads as u32)?;
        self.k_gqa_splitk.set_arg_val(12, gqa_ratio)?;
        self.k_gqa_splitk.set_arg_val(13, gqa_tile as u32)?;
        self.k_gqa_splitk.set_arg_val(14, sub_per_kv as u32)?;
        self.k_gqa_splitk.set_arg_val(15, pages_per_head as u32)?;
        self.k_gqa_splitk.set_arg_val(16, KV_PAGE_SHIFT)?;
        self.k_gqa_splitk.set_arg_val(17, tokens_per_split as u32)?;
        self.k_gqa_splitk.set_arg_val(18, split_k as u32)?;
        self.k_gqa_splitk.set_arg_val(19, inv_sqrt_d)?;

        let ev_main = ctx.enqueue_2d(
            &self.k_gqa_splitk,
            [num_kv_groups * 128, split_k],
            [128, 1],
        )?;
        let mut hw_ns = ev_main.hardware_elapsed_ns()?;

        if split_k > 1 {
            self.k_splitk_reduce
                .set_arg_buffer(0, &self.d_partial_out)?;
            self.k_splitk_reduce
                .set_arg_buffer(1, &self.d_partial_ml)?;
            self.k_splitk_reduce.set_arg_buffer(2, d_out)?;
            self.k_splitk_reduce.set_arg_val(3, num_q_heads as u32)?;
            self.k_splitk_reduce.set_arg_val(4, head_dim as u32)?;
            self.k_splitk_reduce.set_arg_val(5, split_k as u32)?;
            let ev_red =
                ctx.enqueue_1d(&self.k_splitk_reduce, num_q_heads * 128, 128)?;
            hw_ns += ev_red.hardware_elapsed_ns()?;
        }
        Ok(hw_ns)
    }

    /// Dispatches 2D `(kv_group, split_k)` GQA Co-Tiled Flash-Decoding on the zero-profiling
    /// fast production queue (`properties = 0`, zero `cl_event` / WDDM timestamp overhead).
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_fast(
        &self,
        ctx: &GpuContext,
        d_q: &ClBuffer<f32>,
        d_kq4: &ClBuffer<u32>,
        d_kmeta: &ClBuffer<u32>,
        d_ksuper: &ClBuffer<f32>,
        d_vq4: &ClBuffer<u32>,
        d_vmeta: &ClBuffer<u32>,
        d_vsuper: &ClBuffer<f32>,
        d_out: &ClBuffer<f32>,
        num_q_heads: usize,
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
        pages_per_head: usize,
    ) -> Result<(), String> {
        let (gqa_tile, sub_per_kv, num_kv_groups, split_k, tokens_per_split) =
            self.bounded_plan(&ctx.info, num_q_heads, num_kv_heads, seq_len, head_dim)?;
        let gqa_ratio = (num_q_heads / num_kv_heads) as u32;
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        let out_target = if split_k > 1 {
            &self.d_partial_out
        } else {
            d_out
        };

        self.k_gqa_splitk.set_arg_buffer(0, d_q)?;
        self.k_gqa_splitk.set_arg_buffer(1, d_kq4)?;
        self.k_gqa_splitk.set_arg_buffer(2, d_kmeta)?;
        self.k_gqa_splitk.set_arg_buffer(3, d_ksuper)?;
        self.k_gqa_splitk.set_arg_buffer(4, d_vq4)?;
        self.k_gqa_splitk.set_arg_buffer(5, d_vmeta)?;
        self.k_gqa_splitk.set_arg_buffer(6, d_vsuper)?;
        self.k_gqa_splitk.set_arg_buffer(7, out_target)?;
        self.k_gqa_splitk.set_arg_buffer(8, &self.d_partial_ml)?;
        self.k_gqa_splitk.set_arg_val(9, seq_len as u32)?;
        self.k_gqa_splitk.set_arg_val(10, head_dim as u32)?;
        self.k_gqa_splitk.set_arg_val(11, num_q_heads as u32)?;
        self.k_gqa_splitk.set_arg_val(12, gqa_ratio)?;
        self.k_gqa_splitk.set_arg_val(13, gqa_tile as u32)?;
        self.k_gqa_splitk.set_arg_val(14, sub_per_kv as u32)?;
        self.k_gqa_splitk.set_arg_val(15, pages_per_head as u32)?;
        self.k_gqa_splitk.set_arg_val(16, KV_PAGE_SHIFT)?;
        self.k_gqa_splitk.set_arg_val(17, tokens_per_split as u32)?;
        self.k_gqa_splitk.set_arg_val(18, split_k as u32)?;
        self.k_gqa_splitk.set_arg_val(19, inv_sqrt_d)?;

        ctx.enqueue_2d_fast(&self.k_gqa_splitk, [num_kv_groups * 128, split_k], [128, 1])?;

        if split_k > 1 {
            self.k_splitk_reduce
                .set_arg_buffer(0, &self.d_partial_out)?;
            self.k_splitk_reduce
                .set_arg_buffer(1, &self.d_partial_ml)?;
            self.k_splitk_reduce.set_arg_buffer(2, d_out)?;
            self.k_splitk_reduce.set_arg_val(3, num_q_heads as u32)?;
            self.k_splitk_reduce.set_arg_val(4, head_dim as u32)?;
            self.k_splitk_reduce.set_arg_val(5, split_k as u32)?;
            ctx.enqueue_1d_fast(&self.k_splitk_reduce, num_q_heads * 128, 128)?;
        }
        Ok(())
    }
}

/// Launches the 2D Tiled Causal Batch Prefill kernel (`flash_prefill_kv_int4_gqa_tiled_kernel`)
/// on the fast non-profiling queue, reading `K_q4`/`V_q4` once per 4-token causal tile instead of $O(B^2)$!
#[allow(clippy::too_many_arguments)]
pub fn enqueue_kv_int4_causal_prefill_tiled_fast(
    ctx: &GpuContext,
    k_prefill_tiled: &ClKernelGuard,
    d_q_batch: &ClBuffer<f32>,
    d_kq4: &ClBuffer<u32>,
    d_kmeta: &ClBuffer<u32>,
    d_ksuper: &ClBuffer<f32>,
    d_vq4: &ClBuffer<u32>,
    d_vmeta: &ClBuffer<u32>,
    d_vsuper: &ClBuffer<f32>,
    d_out_batch: &ClBuffer<f32>,
    base_pos: usize,
    b_len: usize,
    kv_cap: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<(), String> {
    if b_len == 0 {
        return Ok(());
    }
    let gqa_ratio = (num_q_heads / num_kv_heads) as u32;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let b_tiles = b_len.div_ceil(4);

    k_prefill_tiled.set_arg_buffer(0, d_q_batch)?;
    k_prefill_tiled.set_arg_buffer(1, d_kq4)?;
    k_prefill_tiled.set_arg_buffer(2, d_kmeta)?;
    k_prefill_tiled.set_arg_buffer(3, d_ksuper)?;
    k_prefill_tiled.set_arg_buffer(4, d_vq4)?;
    k_prefill_tiled.set_arg_buffer(5, d_vmeta)?;
    k_prefill_tiled.set_arg_buffer(6, d_vsuper)?;
    k_prefill_tiled.set_arg_buffer(7, d_out_batch)?;
    k_prefill_tiled.set_arg_val(8, base_pos as u32)?;
    k_prefill_tiled.set_arg_val(9, b_len as u32)?;
    k_prefill_tiled.set_arg_val(10, kv_cap as u32)?;
    k_prefill_tiled.set_arg_val(11, num_q_heads as u32)?;
    k_prefill_tiled.set_arg_val(12, head_dim as u32)?;
    k_prefill_tiled.set_arg_val(13, gqa_ratio)?;
    k_prefill_tiled.set_arg_val(14, inv_sqrt_d)?;

    ctx.enqueue_2d_fast(k_prefill_tiled, [num_q_heads * 128, b_tiles], [128, 1])
}

/// Launches the Coalesced Head-Dim-Major Transposed-`V` Flash-Decoding kernel over [`TransposedVq4Tensor`].
#[allow(clippy::too_many_arguments)]
pub fn run_gpu_kv_transposed_v_attention(
    ctx: &GpuContext,
    prog: &ClProgramGuard,
    q: &[f32],
    k_q4: &Group32Int4Tensor,
    v_trans: &TransposedVq4Tensor,
    num_q_heads: usize,
    num_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
) -> Result<Vec<f32>, String> {
    assert!(
        v_trans.page_tokens >= 8 && v_trans.page_tokens.is_power_of_two(),
        "TransposedVq4Tensor GPU kernel requires power-of-two page_tokens >= 8, got {}",
        v_trans.page_tokens
    );
    let gpt = head_dim / GROUP_SIZE;
    assert_eq!(
        k_q4.groups_per_super,
        v_trans.page_tokens * gpt,
        "k_q4 super-page tokens must match v_trans.page_tokens ({})",
        v_trans.page_tokens
    );
    let page_shift = v_trans.page_tokens.trailing_zeros();
    let kern = prog.create_kernel("flash_decode_kv_int4_transposed_v_kernel")?;
    let d_q = ctx.upload_slice(CL_MEM_READ_ONLY, q)?;
    let d_kq4 = ctx.upload_slice(CL_MEM_READ_ONLY, &k_q4.packed_q4)?;
    let d_km = ctx.upload_slice(CL_MEM_READ_ONLY, &k_q4.packed_meta)?;
    let d_ks = ctx.upload_slice(CL_MEM_READ_ONLY, &k_q4.super_params)?;
    let d_vt = ctx.upload_slice(CL_MEM_READ_ONLY, &v_trans.packed_q4_t8_d)?;
    let d_vtm = ctx.upload_slice(CL_MEM_READ_ONLY, &v_trans.packed_meta_d)?;
    let d_vts = ctx.upload_slice(CL_MEM_READ_ONLY, &v_trans.super_params)?;
    let d_out = ctx.alloc_buffer::<f32>(CL_MEM_WRITE_ONLY, num_q_heads * head_dim)?;

    let gqa_ratio = (num_q_heads / num_kv_heads) as u32;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    kern.set_arg_buffer(0, &d_q)?;
    kern.set_arg_buffer(1, &d_kq4)?;
    kern.set_arg_buffer(2, &d_km)?;
    kern.set_arg_buffer(3, &d_ks)?;
    kern.set_arg_buffer(4, &d_vt)?;
    kern.set_arg_buffer(5, &d_vtm)?;
    kern.set_arg_buffer(6, &d_vts)?;
    kern.set_arg_buffer(7, &d_out)?;
    kern.set_arg_val(8, seq_len as u32)?;
    kern.set_arg_val(9, v_trans.seq_words8 as u32)?;
    kern.set_arg_val(10, head_dim as u32)?;
    kern.set_arg_val(11, gqa_ratio)?;
    kern.set_arg_val(12, v_trans.pages_per_head as u32)?;
    kern.set_arg_val(13, page_shift)?;
    kern.set_arg_val(14, inv_sqrt_d)?;

    ctx.enqueue_1d_fast(&kern, num_q_heads * 128, 128)?;
    let mut out = vec![0.0f32; num_q_heads * head_dim];
    ctx.read_buffer(&d_out, &mut out)?;
    Ok(out)
}

/// Exact FP32 ground-truth Multi-Head / Grouped-Query Attention (`Q`: `[num_q_heads, head_dim]`,
/// `K`, `V`: `[num_kv_heads, seq_len, head_dim]`, `out`: `[num_q_heads, head_dim]`).
pub fn cpu_attention_fp32_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    num_q_heads: usize,
    num_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
) -> Vec<f32> {
    assert_eq!(q.len(), num_q_heads * head_dim);
    assert_eq!(k.len(), num_kv_heads * seq_len * head_dim);
    assert_eq!(v.len(), num_kv_heads * seq_len * head_dim);
    assert!(num_kv_heads > 0 && num_q_heads % num_kv_heads == 0);

    let gqa_ratio = num_q_heads / num_kv_heads;
    let inv_sqrt_d = 1.0f64 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f32; num_q_heads * head_dim];
    let mut scores = vec![0.0f64; seq_len];

    for q_h in 0..num_q_heads {
        let kv_h = q_h / gqa_ratio;
        let q_slice = &q[q_h * head_dim..(q_h + 1) * head_dim];
        let kv_base = kv_h * seq_len * head_dim;

        let mut max_s = f64::NEG_INFINITY;
        for t in 0..seq_len {
            let k_slice = &k[kv_base + t * head_dim..kv_base + (t + 1) * head_dim];
            let mut dot = 0.0f64;
            for d in 0..head_dim {
                dot += (q_slice[d] as f64) * (k_slice[d] as f64);
            }
            let s = dot * inv_sqrt_d;
            scores[t] = s;
            if s > max_s {
                max_s = s;
            }
        }

        let mut sum_exp = 0.0f64;
        for s in &mut scores {
            let p = (*s - max_s).exp();
            *s = p;
            sum_exp += p;
        }
        let inv_sum = 1.0 / sum_exp;

        let mut acc = vec![0.0f64; head_dim];
        for t in 0..seq_len {
            let prob = scores[t] * inv_sum;
            let v_slice = &v[kv_base + t * head_dim..kv_base + (t + 1) * head_dim];
            for d in 0..head_dim {
                acc[d] += prob * (v_slice[d] as f64);
            }
        }

        for d in 0..head_dim {
            out[q_h * head_dim + d] = acc[d] as f32;
        }
    }
    out
}

/// Scalar fallback for CPU Fused Compressed-KV Multi-Head Attention.
#[allow(clippy::too_many_arguments)]
pub fn cpu_attention_kv_int4_scalar(
    q: &[f32],
    k_q4: &Group32Int4Tensor,
    v_q4: &Group32Int4Tensor,
    pages_per_head: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let gqa_ratio = num_q_heads / num_kv_heads;
    let groups_per_tok = head_dim / GROUP_SIZE;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0f32; seq_len];
    let mut q_gsum = vec![0.0f32; groups_per_tok];

    for q_h in 0..num_q_heads {
        let kv_h = q_h / gqa_ratio;
        let q_slice = &q[q_h * head_dim..(q_h + 1) * head_dim];
        for cg in 0..groups_per_tok {
            let mut gs = 0.0f32;
            for j in 0..GROUP_SIZE {
                gs += q_slice[cg * GROUP_SIZE + j];
            }
            q_gsum[cg] = gs;
        }

        let mut max_s = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let super_idx = kv_h * pages_per_head + (t >> KV_PAGE_SHIFT);
            let g_tok = (kv_h * seq_len + t) * groups_per_tok;
            let mut dot = 0.0f32;

            for cg in 0..groups_per_tok {
                let g = g_tok + cg;
                let (g_scale, g_min) = k_q4.decode_group_params(g, super_idx);
                let mut sum_qk = 0.0f32;
                let qp = &q_slice[cg * GROUP_SIZE..(cg + 1) * GROUP_SIZE];
                for w_idx in 0..U32_PER_GROUP {
                    let word = k_q4.packed_q4[g * U32_PER_GROUP + w_idx];
                    for lane in 0..8 {
                        let nib = ((word >> (lane * 4)) & 0xF) as f32;
                        sum_qk = nib.mul_add(qp[w_idx * 8 + lane], sum_qk);
                    }
                }
                dot = g_scale.mul_add(sum_qk, g_min.mul_add(q_gsum[cg], dot));
            }
            let s = dot * inv_sqrt_d;
            scores[t] = s;
            if s > max_s {
                max_s = s;
            }
        }

        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            let p = (*s - max_s).exp();
            *s = p;
            sum_exp += p;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

        let out_h = &mut out[q_h * head_dim..(q_h + 1) * head_dim];
        out_h.fill(0.0);

        for t in 0..seq_len {
            let prob = scores[t] * inv_sum;
            let super_idx = kv_h * pages_per_head + (t >> KV_PAGE_SHIFT);
            let g_tok = (kv_h * seq_len + t) * groups_per_tok;

            for cg in 0..groups_per_tok {
                let g = g_tok + cg;
                let (v_scale, v_min) = v_q4.decode_group_params(g, super_idx);
                let out_grp = &mut out_h[cg * GROUP_SIZE..(cg + 1) * GROUP_SIZE];
                for w_idx in 0..U32_PER_GROUP {
                    let word = v_q4.packed_q4[g * U32_PER_GROUP + w_idx];
                    for lane in 0..8 {
                        let nib = ((word >> (lane * 4)) & 0xF) as f32;
                        let v_val = nib.mul_add(v_scale, v_min);
                        out_grp[w_idx * 8 + lane] = prob.mul_add(v_val, out_grp[w_idx * 8 + lane]);
                    }
                }
            }
        }
    }
}

/// Zero-heap-allocation GQA-Grouped Online-Softmax AVX2+FMA3 kernel for up to `4` query heads
/// `[q_h_start .. q_h_start + g_cnt]` sharing a single KV head `kv_h`!
/// Unpacks `K_q4[kv_h, t]` and `V_q4[kv_h, t]` **ONCE in YMM registers** across all `g_cnt` heads
/// and evaluates softmax via `< 1 ULP` vectorized `fast_exp256_ps` over 64-token stack tiles!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn cpu_attention_gqa_group_online_avx2(
    q: &[f32],
    k_q4: &Group32Int4Tensor,
    v_q4: &Group32Int4Tensor,
    pages_per_head: usize,
    kv_h: usize,
    q_h_start: usize,
    g_cnt: usize,
    seq_len: usize,
    head_dim: usize,
    out_group: &mut [f32],
) {
    use core::arch::x86_64::*;

    const TILE_T: usize = 64;
    let groups_per_tok = head_dim / GROUP_SIZE;
    let d8_cnt = head_dim / 8;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

    let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let mask_0f = _mm256_set1_epi32(0x0F);

    let mut q_gsum = [[0.0f32; 8]; 4];
    for g in 0..g_cnt {
        let q_ptr = unsafe { q.as_ptr().add((q_h_start + g) * head_dim) };
        for cg in 0..groups_per_tok {
            let qp = unsafe { q_ptr.add(cg * 32) };
            let s256 = _mm256_add_ps(
                _mm256_add_ps(unsafe { _mm256_loadu_ps(qp) }, unsafe {
                    _mm256_loadu_ps(qp.add(8))
                }),
                _mm256_add_ps(unsafe { _mm256_loadu_ps(qp.add(16)) }, unsafe {
                    _mm256_loadu_ps(qp.add(24))
                }),
            );
            q_gsum[g][cg] = unsafe { hsum256_ps(s256) };
        }
    }

    let mut m_prev = [f32::NEG_INFINITY; 4];
    let mut l_prev = [0.0f32; 4];
    let mut o_acc = [[_mm256_setzero_ps(); 32]; 4]; // Stack-only: up to head_dim = 256 (32 x 8)!
    let mut scores_tile = [[0.0f32; TILE_T]; 4];

    let k_q4_ptr = k_q4.packed_q4.as_ptr();
    let k_meta_ptr = k_q4.packed_meta.as_ptr();
    let k_sp_ptr = k_q4.super_params.as_ptr();
    let v_q4_ptr = v_q4.packed_q4.as_ptr();
    let v_meta_ptr = v_q4.packed_meta.as_ptr();
    let v_sp_ptr = v_q4.super_params.as_ptr();

    let mut t_base = 0usize;
    while t_base < seq_len {
        let tile_len = (seq_len - t_base).min(TILE_T);
        let mut m_tile = [f32::NEG_INFINITY; 4];

        // Pass 1 over 64-token L1 tile: unpack K_q4 ONCE for all `g_cnt` GQA query heads!
        for i in 0..tile_len {
            let t = t_base + i;
            let super_idx = kv_h * pages_per_head + (t >> KV_PAGE_SHIFT);
            let s_min = unsafe { *k_sp_ptr.add(super_idx * 2) };
            let step = unsafe { *k_sp_ptr.add(super_idx * 2 + 1) };
            let scale_step = step * (1.0 / 15.0);
            let g_tok = (kv_h * seq_len + t) * groups_per_tok;

            let mut dot_v = [_mm256_setzero_ps(); 4];
            let mut m_dot = [0.0f32; 4];

            for cg in 0..groups_per_tok {
                let g_idx = g_tok + cg;
                let pair = unsafe { *k_meta_ptr.add(g_idx >> 1) };
                let pm = if (g_idx & 1) == 0 {
                    pair & 0xFFFF
                } else {
                    pair >> 16
                };
                let g_scale_v = _mm256_set1_ps(((pm & 0xFF) as f32) * scale_step);
                let g_min = ((pm >> 8) as f32).mul_add(step, s_min);

                let kw = unsafe { k_q4_ptr.add(g_idx * 4) };
                let n0 = _mm256_cvtepi32_ps(_mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *kw } as i32), shifts),
                    mask_0f,
                ));
                let n1 = _mm256_cvtepi32_ps(_mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *kw.add(1) } as i32), shifts),
                    mask_0f,
                ));
                let n2 = _mm256_cvtepi32_ps(_mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *kw.add(2) } as i32), shifts),
                    mask_0f,
                ));
                let n3 = _mm256_cvtepi32_ps(_mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *kw.add(3) } as i32), shifts),
                    mask_0f,
                ));

                for g in 0..g_cnt {
                    let qp = unsafe { q.as_ptr().add((q_h_start + g) * head_dim + cg * 32) };
                    let p01 = _mm256_fmadd_ps(
                        n1,
                        unsafe { _mm256_loadu_ps(qp.add(8)) },
                        _mm256_mul_ps(n0, unsafe { _mm256_loadu_ps(qp) }),
                    );
                    let p23 = _mm256_fmadd_ps(
                        n3,
                        unsafe { _mm256_loadu_ps(qp.add(24)) },
                        _mm256_mul_ps(n2, unsafe { _mm256_loadu_ps(qp.add(16)) }),
                    );
                    dot_v[g] = _mm256_fmadd_ps(g_scale_v, _mm256_add_ps(p01, p23), dot_v[g]);
                    m_dot[g] = g_min.mul_add(q_gsum[g][cg], m_dot[g]);
                }
            }

            for g in 0..g_cnt {
                let s = (unsafe { hsum256_ps(dot_v[g]) } + m_dot[g]) * inv_sqrt_d;
                scores_tile[g][i] = s;
                if s > m_tile[g] {
                    m_tile[g] = s;
                }
            }
        }

        // Vectorized `< 1 ULP` SIMD `fast_exp256_ps` online-softmax rescaling
        for g in 0..g_cnt {
            let m_new = m_prev[g].max(m_tile[g]);
            let alpha = if l_prev[g] == 0.0 {
                0.0
            } else {
                (m_prev[g] - m_new).exp()
            };
            if alpha != 1.0 {
                let alpha_v = _mm256_set1_ps(alpha);
                for d8 in 0..d8_cnt {
                    o_acc[g][d8] = _mm256_mul_ps(o_acc[g][d8], alpha_v);
                }
            }

            let m_new_v = _mm256_set1_ps(m_new);
            let mut l_sum_v = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= tile_len {
                let sv = unsafe { _mm256_loadu_ps(scores_tile[g].as_ptr().add(i)) };
                let pv = unsafe { crate::cpu_kernels::fast_exp256_ps(_mm256_sub_ps(sv, m_new_v)) };
                unsafe { _mm256_storeu_ps(scores_tile[g].as_mut_ptr().add(i), pv) };
                l_sum_v = _mm256_add_ps(l_sum_v, pv);
                i += 8;
            }
            let mut l_tile = unsafe { hsum256_ps(l_sum_v) };
            while i < tile_len {
                let p = (scores_tile[g][i] - m_new).exp();
                scores_tile[g][i] = p;
                l_tile += p;
                i += 1;
            }

            m_prev[g] = m_new;
            l_prev[g] = l_prev[g].mul_add(alpha, l_tile);
        }

        // Pass 2 over 64-token L1 tile: unpack V_q4 ONCE for all `g_cnt` GQA query heads!
        for i in 0..tile_len {
            let t = t_base + i;
            let super_idx = kv_h * pages_per_head + (t >> KV_PAGE_SHIFT);
            let s_min = unsafe { *v_sp_ptr.add(super_idx * 2) };
            let step = unsafe { *v_sp_ptr.add(super_idx * 2 + 1) };
            let scale_step = step * (1.0 / 15.0);
            let g_tok = (kv_h * seq_len + t) * groups_per_tok;

            let prob_v = [
                _mm256_set1_ps(scores_tile[0][i]),
                _mm256_set1_ps(scores_tile[1][i]),
                _mm256_set1_ps(scores_tile[2][i]),
                _mm256_set1_ps(scores_tile[3][i]),
            ];

            for cg in 0..groups_per_tok {
                let g_idx = g_tok + cg;
                let pair = unsafe { *v_meta_ptr.add(g_idx >> 1) };
                let pm = if (g_idx & 1) == 0 {
                    pair & 0xFFFF
                } else {
                    pair >> 16
                };
                let v_scale = _mm256_set1_ps(((pm & 0xFF) as f32) * scale_step);
                let v_min = _mm256_set1_ps(((pm >> 8) as f32).mul_add(step, s_min));

                let vw = unsafe { v_q4_ptr.add(g_idx * 4) };
                let d0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *vw } as i32), shifts),
                        mask_0f,
                    )),
                    v_scale,
                    v_min,
                );
                let d1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *vw.add(1) } as i32), shifts),
                        mask_0f,
                    )),
                    v_scale,
                    v_min,
                );
                let d2 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *vw.add(2) } as i32), shifts),
                        mask_0f,
                    )),
                    v_scale,
                    v_min,
                );
                let d3 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *vw.add(3) } as i32), shifts),
                        mask_0f,
                    )),
                    v_scale,
                    v_min,
                );

                let base8 = cg * 4;
                for g in 0..g_cnt {
                    o_acc[g][base8] = _mm256_fmadd_ps(prob_v[g], d0, o_acc[g][base8]);
                    o_acc[g][base8 + 1] = _mm256_fmadd_ps(prob_v[g], d1, o_acc[g][base8 + 1]);
                    o_acc[g][base8 + 2] = _mm256_fmadd_ps(prob_v[g], d2, o_acc[g][base8 + 2]);
                    o_acc[g][base8 + 3] = _mm256_fmadd_ps(prob_v[g], d3, o_acc[g][base8 + 3]);
                }
            }
        }

        t_base += tile_len;
    }

    for g in 0..g_cnt {
        let inv_l = if l_prev[g] > 0.0 {
            1.0 / l_prev[g]
        } else {
            0.0
        };
        let inv_l_v = _mm256_set1_ps(inv_l);
        let dst = unsafe { out_group.as_mut_ptr().add(g * head_dim) };
        for d8 in 0..d8_cnt {
            unsafe { _mm256_storeu_ps(dst.add(d8 * 8), _mm256_mul_ps(o_acc[g][d8], inv_l_v)) };
        }
    }
}

/// CPU AVX2 + FMA3 Fused Compressed-KV Multi-Head / GQA Attention.
///
/// v5 Upgrade: Multithreaded across [`GemvPool`] (`< 80 ns` lock-free Spin-Park) with GQA
/// query-group co-tiling (`2x–4x` fewer KV unpacks & DRAM reads), single-pass zero-allocation
/// online softmax, and `< 1 ULP` vectorized `fast_exp256_ps`!
#[allow(clippy::too_many_arguments)]
pub fn cpu_attention_kv_int4_avx2(
    q: &[f32],
    k_q4: &Group32Int4Tensor,
    v_q4: &Group32Int4Tensor,
    pages_per_head: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    assert_eq!(q.len(), num_q_heads * head_dim);
    assert_eq!(out.len(), num_q_heads * head_dim);
    assert_eq!(k_q4.num_elements, num_kv_heads * seq_len * head_dim);
    assert_eq!(v_q4.num_elements, num_kv_heads * seq_len * head_dim);
    assert!(head_dim >= GROUP_SIZE && head_dim % GROUP_SIZE == 0 && head_dim <= 256);
    assert!(num_kv_heads > 0 && num_q_heads % num_kv_heads == 0);
    if seq_len == 0 {
        out.fill(0.0);
        return;
    }
    let req_groups = (num_kv_heads * seq_len * head_dim) / GROUP_SIZE;
    let req_pages = seq_len.div_ceil(KV_PAGE_TOKENS);
    assert!(pages_per_head >= req_pages);
    assert!(
        k_q4.packed_q4.len() >= req_groups * U32_PER_GROUP
            && v_q4.packed_q4.len() >= req_groups * U32_PER_GROUP
    );
    assert!(
        k_q4.packed_meta.len() >= req_groups.div_ceil(2)
            && v_q4.packed_meta.len() >= req_groups.div_ceil(2)
    );
    assert!(
        k_q4.super_params.len() >= num_kv_heads * pages_per_head * 2
            && v_q4.super_params.len() >= num_kv_heads * pages_per_head * 2
    );

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let pool = GemvPool::global();
            let gqa_ratio = num_q_heads / num_kv_heads;
            let n_threads = pool.num_threads();

            // Choose GQA co-tile size `g_tile in 1..=4` so we expose enough parallel tasks to fill
            // all CPU cores while still maximizing KV register sharing!
            let g_tile = if num_kv_heads >= n_threads {
                gqa_ratio.min(4)
            } else {
                (num_q_heads / n_threads).clamp(1, 4).min(gqa_ratio)
            };
            let subs_per_kv = gqa_ratio.div_ceil(g_tile);
            let total_tasks = num_kv_heads * subs_per_kv;

            let workers = if num_kv_heads * seq_len * head_dim >= 32_768 && total_tasks > 1 {
                n_threads.min(total_tasks)
            } else {
                1
            };
            let tasks_per = total_tasks.div_ceil(workers);
            let active = total_tasks.div_ceil(tasks_per).max(1);
            let out_addr = out.as_mut_ptr() as usize;

            pool.execute_parallel(active, |tid, _| {
                let task_start = tid * tasks_per;
                let task_end = (task_start + tasks_per).min(total_tasks);
                for task in task_start..task_end {
                    let kv_h = task / subs_per_kv;
                    let sub = task - kv_h * subs_per_kv;
                    let q_h_start = kv_h * gqa_ratio + sub * g_tile;
                    let g_cnt = ((kv_h + 1) * gqa_ratio - q_h_start).min(g_tile);
                    let out_sl = unsafe {
                        core::slice::from_raw_parts_mut(
                            (out_addr as *mut f32).add(q_h_start * head_dim),
                            g_cnt * head_dim,
                        )
                    };
                    unsafe {
                        cpu_attention_gqa_group_online_avx2(
                            q,
                            k_q4,
                            v_q4,
                            pages_per_head,
                            kv_h,
                            q_h_start,
                            g_cnt,
                            seq_len,
                            head_dim,
                            out_sl,
                        );
                    }
                }
            });
            return;
        }
    }
    cpu_attention_kv_int4_scalar(
        q,
        k_q4,
        v_q4,
        pages_per_head,
        num_q_heads,
        num_kv_heads,
        seq_len,
        head_dim,
        out,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn cpu_attention_causal_single_gqa_group_avx2(
    q_row: &[f32],
    k_q4: &[u32],
    k_meta: &[u32],
    k_super: &[f32],
    v_q4: &[u32],
    v_meta: &[u32],
    v_super: &[f32],
    seq_len: usize,
    kv_cap: usize,
    kv_h: usize,
    q_h_start: usize,
    g_cnt: usize,
    head_dim: usize,
    out_group: &mut [f32],
) {
    use core::arch::x86_64::*;

    const TILE_T: usize = 64;
    let groups_per_tok = head_dim / GROUP_SIZE;
    let d8_cnt = head_dim / 8;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let kv_head_base = kv_h * kv_cap;

    let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let mask_0f = _mm256_set1_epi32(0x0F);

    let mut q_gsum = [[0.0f32; 8]; 4];
    for g in 0..g_cnt {
        let q_ptr = unsafe { q_row.as_ptr().add((q_h_start + g) * head_dim) };
        for cg in 0..groups_per_tok {
            let qp = unsafe { q_ptr.add(cg * 32) };
            let s256 = _mm256_add_ps(
                _mm256_add_ps(unsafe { _mm256_loadu_ps(qp) }, unsafe {
                    _mm256_loadu_ps(qp.add(8))
                }),
                _mm256_add_ps(unsafe { _mm256_loadu_ps(qp.add(16)) }, unsafe {
                    _mm256_loadu_ps(qp.add(24))
                }),
            );
            q_gsum[g][cg] = unsafe { hsum256_ps(s256) };
        }
    }

    let mut m_prev = [f32::NEG_INFINITY; 4];
    let mut l_prev = [0.0f32; 4];
    let mut o_acc = [[_mm256_setzero_ps(); 32]; 4];
    let mut scores_tile = [[0.0f32; TILE_T]; 4];

    let k_q4_ptr = k_q4.as_ptr();
    let k_meta_ptr = k_meta.as_ptr();
    let k_sp_ptr = k_super.as_ptr();
    let v_q4_ptr = v_q4.as_ptr();
    let v_meta_ptr = v_meta.as_ptr();
    let v_sp_ptr = v_super.as_ptr();

    let mut t_base = 0usize;
    while t_base < seq_len {
        let tile_len = (seq_len - t_base).min(TILE_T);
        let mut m_tile = [f32::NEG_INFINITY; 4];

        for i in 0..tile_len {
            let tok_slot = kv_head_base + t_base + i;
            let s_min = unsafe { *k_sp_ptr.add(tok_slot * 2) };
            let step = unsafe { *k_sp_ptr.add(tok_slot * 2 + 1) };
            let scale_step = step * (1.0 / 15.0);
            let g_tok = tok_slot * groups_per_tok;

            let mut dot_v = [_mm256_setzero_ps(); 4];
            let mut m_dot = [0.0f32; 4];

            for cg in 0..groups_per_tok {
                let g_idx = g_tok + cg;
                let pair = unsafe { *k_meta_ptr.add(g_idx >> 1) };
                let pm = if (g_idx & 1) == 0 {
                    pair & 0xFFFF
                } else {
                    pair >> 16
                };
                let g_scale_v = _mm256_set1_ps(((pm & 0xFF) as f32) * scale_step);
                let g_min = ((pm >> 8) as f32).mul_add(step, s_min);

                let kw = unsafe { k_q4_ptr.add(g_idx * 4) };
                let n0 = _mm256_cvtepi32_ps(_mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *kw } as i32), shifts),
                    mask_0f,
                ));
                let n1 = _mm256_cvtepi32_ps(_mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *kw.add(1) } as i32), shifts),
                    mask_0f,
                ));
                let n2 = _mm256_cvtepi32_ps(_mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *kw.add(2) } as i32), shifts),
                    mask_0f,
                ));
                let n3 = _mm256_cvtepi32_ps(_mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *kw.add(3) } as i32), shifts),
                    mask_0f,
                ));

                for g in 0..g_cnt {
                    let qp = unsafe { q_row.as_ptr().add((q_h_start + g) * head_dim + cg * 32) };
                    let p01 = _mm256_fmadd_ps(
                        n1,
                        unsafe { _mm256_loadu_ps(qp.add(8)) },
                        _mm256_mul_ps(n0, unsafe { _mm256_loadu_ps(qp) }),
                    );
                    let p23 = _mm256_fmadd_ps(
                        n3,
                        unsafe { _mm256_loadu_ps(qp.add(24)) },
                        _mm256_mul_ps(n2, unsafe { _mm256_loadu_ps(qp.add(16)) }),
                    );
                    dot_v[g] = _mm256_fmadd_ps(g_scale_v, _mm256_add_ps(p01, p23), dot_v[g]);
                    m_dot[g] = g_min.mul_add(q_gsum[g][cg], m_dot[g]);
                }
            }

            for g in 0..g_cnt {
                let s = (unsafe { hsum256_ps(dot_v[g]) } + m_dot[g]) * inv_sqrt_d;
                scores_tile[g][i] = s;
                if s > m_tile[g] {
                    m_tile[g] = s;
                }
            }
        }

        for g in 0..g_cnt {
            let m_new = m_prev[g].max(m_tile[g]);
            let alpha = if l_prev[g] == 0.0 {
                0.0
            } else {
                (m_prev[g] - m_new).exp()
            };
            if alpha != 1.0 {
                let av = _mm256_set1_ps(alpha);
                for d8 in 0..d8_cnt {
                    o_acc[g][d8] = _mm256_mul_ps(o_acc[g][d8], av);
                }
            }
            let m_new_v = _mm256_set1_ps(m_new);
            let mut l_sum_v = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= tile_len {
                let sv = unsafe { _mm256_loadu_ps(scores_tile[g].as_ptr().add(i)) };
                let pv = unsafe { crate::cpu_kernels::fast_exp256_ps(_mm256_sub_ps(sv, m_new_v)) };
                unsafe { _mm256_storeu_ps(scores_tile[g].as_mut_ptr().add(i), pv) };
                l_sum_v = _mm256_add_ps(l_sum_v, pv);
                i += 8;
            }
            let mut l_tile = unsafe { hsum256_ps(l_sum_v) };
            while i < tile_len {
                let p = (scores_tile[g][i] - m_new).exp();
                scores_tile[g][i] = p;
                l_tile += p;
                i += 1;
            }
            m_prev[g] = m_new;
            l_prev[g] = l_prev[g].mul_add(alpha, l_tile);
        }

        for i in 0..tile_len {
            let tok_slot = kv_head_base + t_base + i;
            let s_min = unsafe { *v_sp_ptr.add(tok_slot * 2) };
            let step = unsafe { *v_sp_ptr.add(tok_slot * 2 + 1) };
            let scale_step = step * (1.0 / 15.0);
            let g_tok = tok_slot * groups_per_tok;

            let prob_v = [
                _mm256_set1_ps(scores_tile[0][i]),
                _mm256_set1_ps(scores_tile[1][i]),
                _mm256_set1_ps(scores_tile[2][i]),
                _mm256_set1_ps(scores_tile[3][i]),
            ];

            for cg in 0..groups_per_tok {
                let g_idx = g_tok + cg;
                let pair = unsafe { *v_meta_ptr.add(g_idx >> 1) };
                let pm = if (g_idx & 1) == 0 {
                    pair & 0xFFFF
                } else {
                    pair >> 16
                };
                let v_scale = _mm256_set1_ps(((pm & 0xFF) as f32) * scale_step);
                let v_min = _mm256_set1_ps(((pm >> 8) as f32).mul_add(step, s_min));

                let vw = unsafe { v_q4_ptr.add(g_idx * 4) };
                let d0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *vw } as i32), shifts),
                        mask_0f,
                    )),
                    v_scale,
                    v_min,
                );
                let d1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *vw.add(1) } as i32), shifts),
                        mask_0f,
                    )),
                    v_scale,
                    v_min,
                );
                let d2 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *vw.add(2) } as i32), shifts),
                        mask_0f,
                    )),
                    v_scale,
                    v_min,
                );
                let d3 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(unsafe { *vw.add(3) } as i32), shifts),
                        mask_0f,
                    )),
                    v_scale,
                    v_min,
                );

                let base8 = cg * 4;
                for g in 0..g_cnt {
                    o_acc[g][base8] = _mm256_fmadd_ps(prob_v[g], d0, o_acc[g][base8]);
                    o_acc[g][base8 + 1] = _mm256_fmadd_ps(prob_v[g], d1, o_acc[g][base8 + 1]);
                    o_acc[g][base8 + 2] = _mm256_fmadd_ps(prob_v[g], d2, o_acc[g][base8 + 2]);
                    o_acc[g][base8 + 3] = _mm256_fmadd_ps(prob_v[g], d3, o_acc[g][base8 + 3]);
                }
            }
        }

        t_base += tile_len;
    }

    for g in 0..g_cnt {
        let inv_l = if l_prev[g] > 0.0 {
            1.0 / l_prev[g]
        } else {
            0.0
        };
        let inv_l_v = _mm256_set1_ps(inv_l);
        let dst = unsafe { out_group.as_mut_ptr().add(g * head_dim) };
        for d8 in 0..d8_cnt {
            unsafe { _mm256_storeu_ps(dst.add(d8 * 8), _mm256_mul_ps(o_acc[g][d8], inv_l_v)) };
        }
    }
}

/// Batched Causal Multi-Query Append-Only INT4 KV-Cache Attention (`0` past-token re-quantization,
/// `0` heap allocations, multithreaded across [`GemvPool`] with GQA co-tiling and SIMD `fast_exp256_ps`!).
#[allow(clippy::too_many_arguments)]
pub fn cpu_attention_kv_int4_causal_batch_avx2(
    q_batch: &[f32],
    k_q4: &[u32],
    k_meta: &[u32],
    k_super: &[f32],
    v_q4: &[u32],
    v_meta: &[u32],
    v_super: &[f32],
    base_pos: usize,
    b_len: usize,
    kv_cap: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    out_batch: &mut [f32],
) {
    let q_dim = num_q_heads * head_dim;
    assert_eq!(q_batch.len(), b_len * q_dim);
    assert_eq!(out_batch.len(), b_len * q_dim);
    assert!(base_pos + b_len <= kv_cap);
    assert!(head_dim >= GROUP_SIZE && head_dim % GROUP_SIZE == 0 && head_dim <= 256);
    assert!(num_kv_heads > 0 && num_q_heads % num_kv_heads == 0);
    if b_len == 0 {
        return;
    }
    let max_seq = base_pos + b_len;
    let req_tok_slots = (num_kv_heads - 1) * kv_cap + max_seq;
    let req_groups = req_tok_slots * (head_dim / GROUP_SIZE);
    assert!(
        k_q4.len() >= req_groups * U32_PER_GROUP && v_q4.len() >= req_groups * U32_PER_GROUP,
        "cpu_attention_kv_int4_causal_batch_avx2: k_q4/v_q4 slice too short for kv_cap={kv_cap}"
    );
    assert!(
        k_meta.len() >= req_groups.div_ceil(2) && v_meta.len() >= req_groups.div_ceil(2),
        "cpu_attention_kv_int4_causal_batch_avx2: k_meta/v_meta slice too short"
    );
    assert!(
        k_super.len() >= req_tok_slots * 2 && v_super.len() >= req_tok_slots * 2,
        "cpu_attention_kv_int4_causal_batch_avx2: k_super/v_super slice too short"
    );

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let pool = GemvPool::global();
            let gqa_ratio = num_q_heads / num_kv_heads;
            let n_threads = pool.num_threads();

            let g_tile = if b_len * num_kv_heads >= n_threads {
                gqa_ratio.min(4)
            } else {
                ((b_len * num_q_heads) / n_threads)
                    .clamp(1, 4)
                    .min(gqa_ratio)
            };
            let subs_per_kv = gqa_ratio.div_ceil(g_tile);
            let tasks_per_tok = num_kv_heads * subs_per_kv;
            let total_tasks = b_len * tasks_per_tok;

            let max_seq = base_pos + b_len;
            let workers = if b_len * num_kv_heads * max_seq * head_dim >= 32_768 && total_tasks > 1
            {
                n_threads.min(total_tasks)
            } else {
                1
            };
            let chunk = total_tasks.div_ceil(workers);
            let active = total_tasks.div_ceil(chunk).max(1);
            let out_addr = out_batch.as_mut_ptr() as usize;

            pool.execute_parallel(active, |tid, _| {
                let t0 = tid * chunk;
                let t1 = (t0 + chunk).min(total_tasks);
                for task in t0..t1 {
                    let bi = task / tasks_per_tok;
                    let rem = task - bi * tasks_per_tok;
                    let kv_h = rem / subs_per_kv;
                    let sub = rem - kv_h * subs_per_kv;
                    let q_h_start = kv_h * gqa_ratio + sub * g_tile;
                    let g_cnt = ((kv_h + 1) * gqa_ratio - q_h_start).min(g_tile);
                    let seq_len = base_pos + bi + 1;

                    let q_row = &q_batch[bi * q_dim..(bi + 1) * q_dim];
                    let out_sl = unsafe {
                        core::slice::from_raw_parts_mut(
                            (out_addr as *mut f32).add(bi * q_dim + q_h_start * head_dim),
                            g_cnt * head_dim,
                        )
                    };
                    unsafe {
                        cpu_attention_causal_single_gqa_group_avx2(
                            q_row,
                            k_q4,
                            k_meta,
                            k_super,
                            v_q4,
                            v_meta,
                            v_super,
                            seq_len,
                            kv_cap,
                            kv_h,
                            q_h_start,
                            g_cnt,
                            head_dim,
                            out_sl,
                        );
                    }
                }
            });
            return;
        }
    }

    // Scalar fallback
    let gqa_ratio = num_q_heads / num_kv_heads;
    let groups_per_tok = head_dim / GROUP_SIZE;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0f32; base_pos + b_len];
    for bi in 0..b_len {
        let seq_len = base_pos + bi + 1;
        for q_h in 0..num_q_heads {
            let kv_h = q_h / gqa_ratio;
            let q_h_slice =
                &q_batch[bi * q_dim + q_h * head_dim..bi * q_dim + (q_h + 1) * head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let tok_slot = kv_h * kv_cap + t;
                let s_min = k_super[tok_slot * 2];
                let step = k_super[tok_slot * 2 + 1];
                let g_tok = tok_slot * groups_per_tok;
                let mut dot = 0.0f32;
                for cg in 0..groups_per_tok {
                    let g = g_tok + cg;
                    let pair = k_meta[g >> 1];
                    let pm = if (g & 1) == 0 {
                        pair & 0xFFFF
                    } else {
                        pair >> 16
                    };
                    let g_scale = ((pm & 0xFF) as f32) * (step * (1.0 / 15.0));
                    let g_min = ((pm >> 8) as f32).mul_add(step, s_min);
                    for w_idx in 0..U32_PER_GROUP {
                        let word = k_q4[g * U32_PER_GROUP + w_idx];
                        for lane in 0..8 {
                            let nib = ((word >> (lane * 4)) & 0xF) as f32;
                            let kval = nib.mul_add(g_scale, g_min);
                            dot = kval.mul_add(q_h_slice[cg * 32 + w_idx * 8 + lane], dot);
                        }
                    }
                }
                let s = dot * inv_sqrt_d;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for t in 0..seq_len {
                let p = (scores[t] - max_s).exp();
                scores[t] = p;
                sum_exp += p;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let out_h =
                &mut out_batch[bi * q_dim + q_h * head_dim..bi * q_dim + (q_h + 1) * head_dim];
            out_h.fill(0.0);
            for t in 0..seq_len {
                let prob = scores[t] * inv_sum;
                let tok_slot = kv_h * kv_cap + t;
                let s_min = v_super[tok_slot * 2];
                let step = v_super[tok_slot * 2 + 1];
                let g_tok = tok_slot * groups_per_tok;
                for cg in 0..groups_per_tok {
                    let g = g_tok + cg;
                    let pair = v_meta[g >> 1];
                    let pm = if (g & 1) == 0 {
                        pair & 0xFFFF
                    } else {
                        pair >> 16
                    };
                    let v_scale = ((pm & 0xFF) as f32) * (step * (1.0 / 15.0));
                    let v_min = ((pm >> 8) as f32).mul_add(step, s_min);
                    for w_idx in 0..U32_PER_GROUP {
                        let word = v_q4[g * U32_PER_GROUP + w_idx];
                        for lane in 0..8 {
                            let nib = ((word >> (lane * 4)) & 0xF) as f32;
                            let vval = nib.mul_add(v_scale, v_min);
                            let dst = &mut out_h[cg * 32 + w_idx * 8 + lane];
                            *dst = prob.mul_add(vval, *dst);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// v5 `FWHT + 2-bit KIVI + 1-bit Unbiased QJL` (`14x+` Context) Attention
// ============================================================================

/// Multithreaded CPU Flash-Decoding over [`FwhtKiviQjlKvCache`] (`14x+` KV compression):
/// 1. Rotates each query head $Q_{q\_h} \mapsto \tilde{Q} = \frac{1}{\sqrt{d}} H D_1 Q$ (`O(d log d)`).
/// 2. Precomputes the `QJL` projected query $S \tilde{Q} = \sqrt{d} (\frac{1}{\sqrt{d}} H D_2 \tilde{Q})_{0..m}$
///    once per head (`0` projection overhead per token!).
/// 3. Evaluates `2-bit` KIVI inner product + unbiased `1-bit` QJL residual estimator
///    $\frac{\sqrt{\pi / 2}}{m} \|r_t\|_2 \sum_{j=0}^{m-1} \text{sign}_t(j) \cdot (S \tilde{Q})_j$
///    with single-pass online softmax, accumulating rotated `2-bit` $\tilde{V}$ and applying
///    inverse `FWHT` **once** at the end!
pub fn cpu_attention_kv_fwht_kivi_qjl(
    q: &[f32],
    kv: &FwhtKiviQjlKvCache,
    num_q_heads: usize,
    out: &mut [f32],
) {
    let hd = kv.head_dim;
    let seq_len = kv.seq_len;
    let num_kv_heads = kv.num_kv_heads;
    assert_eq!(q.len(), num_q_heads * hd);
    assert_eq!(out.len(), num_q_heads * hd);
    assert!(hd >= 32 && hd.is_power_of_two() && hd <= 256);
    assert!(num_kv_heads > 0 && num_q_heads % num_kv_heads == 0);
    if seq_len == 0 {
        out.fill(0.0);
        return;
    }

    let gqa_ratio = num_q_heads / num_kv_heads;
    let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
    let m_qjl = kv.sketch_bits_per_tok;
    // Unbiased QJL scaling constant: sqrt(pi / 2) / m_qjl, with `sqrt(d)` folded into `q_proj`!
    let qjl_factor = (core::f32::consts::FRAC_PI_2.sqrt() * (hd as f32).sqrt()) / (m_qjl as f32);

    let pool = GemvPool::global();
    let workers = if num_q_heads * seq_len >= 1024 {
        pool.num_threads().min(num_q_heads).max(1)
    } else {
        1
    };
    let heads_per = num_q_heads.div_ceil(workers);
    let active = num_q_heads.div_ceil(heads_per).max(1);
    let out_addr = out.as_mut_ptr() as usize;

    pool.execute_parallel(active, |tid, _| {
        let h0 = tid * heads_per;
        let h1 = (h0 + heads_per).min(num_q_heads);
        let mut q_rot = [0.0f32; 256];
        let mut q_proj = [0.0f32; 256];
        let mut o_rot = [0.0f32; 256];

        for q_h in h0..h1 {
            let kv_h = q_h / gqa_ratio;
            let q_sl = &q[q_h * hd..(q_h + 1) * hd];
            fwht_rademacher_forward(q_sl, &kv.sign_rot1, &mut q_rot[..hd]);

            for d in 0..hd {
                let sign = if ((kv.sign_qjl2[d >> 6] >> (d & 63)) & 1) != 0 {
                    -1.0f32
                } else {
                    1.0f32
                };
                q_proj[d] = q_rot[d] * sign;
            }
            fwht_inplace(&mut q_proj[..hd]);

            // Precompute query sum per 128-elem (or head_dim) KIVI group
            let mut q_rot_sum = 0.0f32;
            for d in 0..hd {
                q_rot_sum += q_rot[d];
            }

            let mut m_prev = f32::NEG_INFINITY;
            let mut l_prev = 0.0f32;
            o_rot[..hd].fill(0.0);

            for p in 0..kv.pages_per_head {
                let t_start = p * kv.page_tokens;
                let t_end = (t_start + kv.page_tokens).min(seq_len);
                let sp_idx = kv_h * kv.pages_per_head + p;

                let ks_min = kv.k_super_params[sp_idx * 2];
                let ks_step = kv.k_super_params[sp_idx * 2 + 1];
                let ks_s3 = ks_step * (1.0 / 3.0);
                let rnorm_step = kv.k_qjl_page_step[sp_idx];

                let vs_min = kv.v_super_params[sp_idx * 2];
                let vs_step = kv.v_super_params[sp_idx * 2 + 1];
                let vs_s3 = vs_step * (1.0 / 3.0);

                for t in t_start..t_end {
                    let tok_idx = kv_h * seq_len + t;
                    let elem_base = tok_idx * hd;

                    // 1. 2-bit KIVI inner product
                    let mut dot_k2 = 0.0f32;
                    let mut d = 0usize;
                    while d < hd {
                        let e_idx = elem_base + d;
                        let g = e_idx / kv.kivi_group_elems;
                        let pair = kv.k_packed_meta[g >> 1];
                        let pm = if (g & 1) == 0 {
                            pair & 0xFFFF
                        } else {
                            pair >> 16
                        };
                        let gs = ((pm & 0xFF) as f32) * ks_s3;
                        let gm = ((pm >> 8) as f32).mul_add(ks_step, ks_min);

                        let span = (kv.kivi_group_elems - (e_idx % kv.kivi_group_elems)).min(hd - d);
                        let mut q_sub_sum = 0.0f32;
                        let mut q2_dot = 0.0f32;
                        if span == hd {
                            q_sub_sum = q_rot_sum;
                            for w16 in 0..(hd / 16) {
                                let word = kv.k_packed_q2[(elem_base >> 4) + w16];
                                let qb = w16 * 16;
                                for lane in 0..16 {
                                    let crumb = ((word >> (lane * 2)) & 0x3) as f32;
                                    q2_dot = crumb.mul_add(q_rot[qb + lane], q2_dot);
                                }
                            }
                        } else {
                            for off in 0..span {
                                let idx = e_idx + off;
                                let crumb =
                                    ((kv.k_packed_q2[idx >> 4] >> ((idx & 15) * 2)) & 0x3) as f32;
                                let qv = q_rot[d + off];
                                q_sub_sum += qv;
                                q2_dot = crumb.mul_add(qv, q2_dot);
                            }
                        }
                        dot_k2 = gs.mul_add(q2_dot, gm.mul_add(q_sub_sum, dot_k2));
                        d += span;
                    }

                    // 2. Unbiased 1-bit QJL residual correction
                    let rnorm = (kv.k_qjl_rnorm_u8[tok_idx] as f32) * rnorm_step;
                    let mut qjl_corr = 0.0f32;
                    if rnorm > 0.0 {
                        let bit_base = tok_idx * m_qjl;
                        let mut sign_dot = 0.0f32;
                        for j in 0..m_qjl {
                            let b_idx = bit_base + j;
                            let is_neg = ((kv.k_qjl_bits[b_idx >> 5] >> (b_idx & 31)) & 1) != 0;
                            if is_neg {
                                sign_dot -= q_proj[j];
                            } else {
                                sign_dot += q_proj[j];
                            }
                        }
                        qjl_corr = rnorm * qjl_factor * sign_dot;
                    }

                    let score = (dot_k2 + qjl_corr) * inv_sqrt_d;
                    let m_new = m_prev.max(score);
                    let alpha = if l_prev == 0.0 {
                        0.0
                    } else {
                        (m_prev - m_new).exp()
                    };
                    let p_w = (score - m_new).exp();
                    l_prev = l_prev.mul_add(alpha, p_w);
                    m_prev = m_new;

                    if alpha != 1.0 {
                        for od in &mut o_rot[..hd] {
                            *od *= alpha;
                        }
                    }

                    // 3. Accumulate rotated 2-bit V
                    let mut vd = 0usize;
                    while vd < hd {
                        let e_idx = elem_base + vd;
                        let g = e_idx / kv.kivi_group_elems;
                        let pair = kv.v_packed_meta[g >> 1];
                        let pm = if (g & 1) == 0 {
                            pair & 0xFFFF
                        } else {
                            pair >> 16
                        };
                        let vs = ((pm & 0xFF) as f32) * vs_s3;
                        let vm = ((pm >> 8) as f32).mul_add(vs_step, vs_min);
                        let span =
                            (kv.kivi_group_elems - (e_idx % kv.kivi_group_elems)).min(hd - vd);
                        for off in 0..span {
                            let idx = e_idx + off;
                            let crumb =
                                ((kv.v_packed_q2[idx >> 4] >> ((idx & 15) * 2)) & 0x3) as f32;
                            o_rot[vd + off] = p_w.mul_add(crumb.mul_add(vs, vm), o_rot[vd + off]);
                        }
                        vd += span;
                    }
                }
            }

            let inv_l = if l_prev > 0.0 { 1.0 / l_prev } else { 0.0 };
            for od in &mut o_rot[..hd] {
                *od *= inv_l;
            }
            // Single inverse FWHT at head completion (`O(d log d)` total instead of `O(T d log d)`!)
            fwht_rademacher_inverse(&mut o_rot[..hd], &kv.sign_rot1);

            let dst = unsafe {
                core::slice::from_raw_parts_mut((out_addr as *mut f32).add(q_h * hd), hd)
            };
            dst.copy_from_slice(&o_rot[..hd]);
        }
    });
}

// ============================================================================
// v5 `Quest` Per-Page Bounding-Box (`k_min / k_max`) Sub-Linear Pruned Attention
// ============================================================================

/// Executes GQA-Co-Tiled Sub-Linear `Quest` Page-Pruned INT4 KV-Cache Attention on CPU
/// (parallelized across [`GemvPool`], using hardware `F16C` + AVX2 bounding-box scoring).
///
/// Returns `(evaluated_pages, total_pages)` across all KV heads so callers can inspect the exact
/// sub-linear pruning ratio (e.g. `4 / 64` pages = `16x` KV memory skip!).
#[allow(clippy::too_many_arguments)]
pub fn cpu_attention_kv_int4_quest_pruned(
    q: &[f32],
    k_q4: &Group32Int4Tensor,
    v_q4: &Group32Int4Tensor,
    kv_super_pages_per_head: usize,
    quest_index: &QuestPageBoundsIndex,
    page_budget: usize,
    sink_pages: usize,
    recent_pages: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
    out: &mut [f32],
) -> (usize, usize) {
    assert_eq!(q.len(), num_q_heads * head_dim);
    assert_eq!(out.len(), num_q_heads * head_dim);
    assert_eq!(quest_index.num_kv_heads, num_kv_heads);
    assert_eq!(quest_index.seq_len, seq_len);
    assert_eq!(quest_index.head_dim, head_dim);
    assert!(head_dim >= GROUP_SIZE && head_dim % GROUP_SIZE == 0 && head_dim <= 256);
    assert!(num_kv_heads > 0 && num_q_heads % num_kv_heads == 0);

    let gqa_ratio = num_q_heads / num_kv_heads;
    let gpt = head_dim / GROUP_SIZE;
    let kv_super_page_tokens = (k_q4.groups_per_super / gpt).max(1);
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let kept_per_head = page_budget.min(quest_index.pages_per_head);

    let pool = GemvPool::global();
    let workers = pool.num_threads().min(num_kv_heads).max(1);
    let kv_per = num_kv_heads.div_ceil(workers);
    let active = num_kv_heads.div_ceil(kv_per).max(1);
    let out_addr = out.as_mut_ptr() as usize;

    pool.execute_parallel(active, |tid, _| {
        let kh0 = tid * kv_per;
        let kh1 = (kh0 + kv_per).min(num_kv_heads);
        let mut selected = Vec::with_capacity(kept_per_head);

        for kv_h in kh0..kh1 {
            let q_group = &q[(kv_h * gqa_ratio) * head_dim..((kv_h + 1) * gqa_ratio) * head_dim];
            quest_index.select_pages_for_gqa_group(
                q_group,
                gqa_ratio,
                kv_h,
                page_budget,
                sink_pages,
                recent_pages,
                &mut selected,
            );

            for g in 0..gqa_ratio {
                let q_h = kv_h * gqa_ratio + g;
                let q_sl = &q[q_h * head_dim..(q_h + 1) * head_dim];
                let mut q_gsum = [0.0f32; 8];
                for cg in 0..gpt {
                    let mut s = 0.0f32;
                    for j in 0..GROUP_SIZE {
                        s += q_sl[cg * GROUP_SIZE + j];
                    }
                    q_gsum[cg] = s;
                }

                let mut m_prev = f32::NEG_INFINITY;
                let mut l_prev = 0.0f32;
                let mut o_acc = [0.0f32; 256];

                for &qp_idx in &selected {
                    let t_start = qp_idx * quest_index.page_tokens;
                    let t_end = (t_start + quest_index.page_tokens).min(seq_len);
                    for t in t_start..t_end {
                        let super_idx = kv_h * kv_super_pages_per_head + (t / kv_super_page_tokens);
                        let g_tok = (kv_h * seq_len + t) * gpt;
                        let mut dot = 0.0f32;
                        for cg in 0..gpt {
                            let g_idx = g_tok + cg;
                            let (gs, gm) = k_q4.decode_group_params(g_idx, super_idx);
                            let mut sqk = 0.0f32;
                            for w_idx in 0..U32_PER_GROUP {
                                let word = k_q4.packed_q4[g_idx * U32_PER_GROUP + w_idx];
                                for lane in 0..8 {
                                    let nib = ((word >> (lane * 4)) & 0xF) as f32;
                                    sqk = nib.mul_add(q_sl[cg * 32 + w_idx * 8 + lane], sqk);
                                }
                            }
                            dot = gs.mul_add(sqk, gm.mul_add(q_gsum[cg], dot));
                        }
                        let s = dot * inv_sqrt_d;
                        let m_new = m_prev.max(s);
                        let alpha = if l_prev == 0.0 {
                            0.0
                        } else {
                            (m_prev - m_new).exp()
                        };
                        let pw = (s - m_new).exp();
                        l_prev = l_prev.mul_add(alpha, pw);
                        m_prev = m_new;
                        if alpha != 1.0 {
                            for od in &mut o_acc[..head_dim] {
                                *od *= alpha;
                            }
                        }

                        for cg in 0..gpt {
                            let g_idx = g_tok + cg;
                            let (vs, vm) = v_q4.decode_group_params(g_idx, super_idx);
                            for w_idx in 0..U32_PER_GROUP {
                                let word = v_q4.packed_q4[g_idx * U32_PER_GROUP + w_idx];
                                for lane in 0..8 {
                                    let nib = ((word >> (lane * 4)) & 0xF) as f32;
                                    let vv = nib.mul_add(vs, vm);
                                    let d = cg * 32 + w_idx * 8 + lane;
                                    o_acc[d] = pw.mul_add(vv, o_acc[d]);
                                }
                            }
                        }
                    }
                }

                let inv_l = if l_prev > 0.0 { 1.0 / l_prev } else { 0.0 };
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        (out_addr as *mut f32).add(q_h * head_dim),
                        head_dim,
                    )
                };
                for d in 0..head_dim {
                    dst[d] = o_acc[d] * inv_l;
                }
            }
        }
    });

    (
        kept_per_head * num_kv_heads,
        quest_index.pages_per_head * num_kv_heads,
    )
}

/// Context-window capacity projections for `AMD Radeon (TM) 520` `2.0 GiB` VRAM (or target budget).
#[derive(Clone, Debug)]
pub struct KvContextCapacity {
    pub vram_budget_bytes: u64,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub num_layers_llm: usize,
    pub fp32_bytes_per_elem: f64,
    pub int4_bytes_per_elem: f64,
    pub compression_ratio: f64,
    pub max_context_single_layer_fp32: u64,
    pub max_context_single_layer_int4: u64,
    pub max_context_llm_layers_fp32: u64,
    pub max_context_llm_layers_int4: u64,
}

impl KvContextCapacity {
    pub fn compute(
        vram_budget_bytes: u64,
        num_kv_heads: usize,
        head_dim: usize,
        num_layers_llm: usize,
        int4_bytes_per_elem: f64,
    ) -> Self {
        let elems_per_tok_layer = (2 * num_kv_heads * head_dim) as f64;
        let fp32_bpt_1l = elems_per_tok_layer * 4.0;
        let int4_bpt_1l = elems_per_tok_layer * int4_bytes_per_elem;
        let layers = num_layers_llm.max(1) as f64;

        Self {
            vram_budget_bytes,
            num_kv_heads,
            head_dim,
            num_layers_llm,
            fp32_bytes_per_elem: 4.0,
            int4_bytes_per_elem,
            compression_ratio: 4.0 / int4_bytes_per_elem,
            max_context_single_layer_fp32: (vram_budget_bytes as f64 / fp32_bpt_1l) as u64,
            max_context_single_layer_int4: (vram_budget_bytes as f64 / int4_bpt_1l) as u64,
            max_context_llm_layers_fp32: (vram_budget_bytes as f64 / (fp32_bpt_1l * layers)) as u64,
            max_context_llm_layers_int4: (vram_budget_bytes as f64 / (int4_bpt_1l * layers)) as u64,
        }
    }
}

/// Measured telemetry for a single KV-Cache Multi-Head Attention execution mode.
#[derive(Clone, Debug)]
pub struct KvAttentionModeMetrics {
    pub mode_name: String,
    pub device_name: String,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub seq_len: usize,
    pub head_dim: usize,
    /// Exact GPU hardware kernel duration (`ms`) via `clGetEventProfilingInfo` (or CPU wall `ms`).
    pub kernel_ms: f64,
    /// End-to-end dispatch + wait + output readback duration (`ms`).
    pub end_to_end_ms: f64,
    /// Resident KV-cache VRAM bytes (`0` on CPU).
    pub kv_vram_bytes: usize,
    /// Physical VRAM bytes read/written during attention decoding.
    pub physical_traffic_bytes: usize,
    /// Physical VRAM bandwidth (`GB/s`).
    pub physical_bw_gbps: f64,
    /// Effective Logical FP32-Equivalent VRAM Bandwidth (`GB/s` = logical FP32 `K+V+Q+Out` bytes / `kernel_s`).
    pub effective_logical_fp32_bw_gbps: f64,
    /// Output Cosine Similarity against exact FP32 Attention (`> 0.998`).
    pub cosine_sim_vs_fp32: f64,
    /// Max absolute output error vs exact FP32 Attention.
    pub max_abs_err_vs_fp32: f32,
}

/// Per-GPU KV-Cache Flash-Decoding benchmark comparison (`FP32 KV` vs `HyperVRAM INT4 KV`).
#[derive(Clone, Debug)]
pub struct GpuKvAttentionReport {
    pub gpu: GpuInfo,
    pub gpu_fp32_kv: KvAttentionModeMetrics,
    pub gpu_hypervram_int4_kv: KvAttentionModeMetrics,
}

/// Full Dual-GPU + CPU AVX2 Compressed KV-Cache Attention Suite Report.
#[derive(Clone, Debug)]
pub struct KvAttentionSuiteReport {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub seq_len: usize,
    pub head_dim: usize,
    pub iterations: usize,
    pub kv_fp32_bytes: usize,
    pub kv_int4_bytes: usize,
    pub kv_bytes_per_elem: f64,
    pub kv_compression_ratio: f64,
    pub radeon_520_2gib_capacity: KvContextCapacity,
    pub cpu_avx2_int4_kv: KvAttentionModeMetrics,
    pub gpu_reports: Vec<GpuKvAttentionReport>,
}

fn bw_gbps(bytes: usize, ms: f64) -> f64 {
    if ms <= 0.0 {
        0.0
    } else {
        (bytes as f64) / (ms * 1.0e-3) / 1.0e9
    }
}

/// Runs both `GPU FP32 KV` and `HyperVRAM v5 2D (kv_group, split_k) GQA Co-Tiled INT4 KV`
/// Flash-Decoding kernels on `gpu`, scoping buffers so FP32 and INT4 KV caches are never
/// simultaneously resident in VRAM.
#[allow(clippy::too_many_arguments)]
pub fn run_gpu_kv_attention_comparison(
    gpu: &GpuInfo,
    q: &[f32],
    k_fp32: &[f32],
    v_fp32: &[f32],
    k_q4: &Group32Int4Tensor,
    v_q4: &Group32Int4Tensor,
    pages_per_head: usize,
    out_ref: &[f32],
    num_q_heads: usize,
    num_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
    iterations: usize,
) -> Result<GpuKvAttentionReport, String> {
    assert!(head_dim >= GROUP_SIZE && head_dim % GROUP_SIZE == 0 && head_dim <= 256);
    assert!(num_kv_heads > 0 && num_q_heads % num_kv_heads == 0);
    let iters = iterations.max(1);

    let ctx = GpuContext::new(gpu)?;
    let prog = ctx.build_program(KV_ATTENTION_OPENCL_SOURCE, "-cl-mad-enable")?;
    let k_kern_fp32 = prog.create_kernel("flash_decode_kv_fp32_kernel")?;

    let d_q = ctx.upload_slice(CL_MEM_READ_ONLY, q)?;
    let d_out = ctx.alloc_buffer::<f32>(CL_MEM_WRITE_ONLY, num_q_heads * head_dim)?;
    let mut out_host = vec![0.0f32; num_q_heads * head_dim];

    let gqa_ratio = (num_q_heads / num_kv_heads) as u32;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let local_128 = 128usize;
    let global_wg = num_q_heads * local_128;

    let logical_fp32_bytes =
        (2 * num_kv_heads * seq_len * head_dim + 2 * num_q_heads * head_dim) * 4;

    // 1. Baseline GPU FP32 KV Attention (scoped so d_k_fp32 & d_v_fp32 drop right after!)
    let gpu_fp32_kv = {
        let d_k_fp32 = ctx.upload_slice(CL_MEM_READ_ONLY, k_fp32)?;
        let d_v_fp32 = ctx.upload_slice(CL_MEM_READ_ONLY, v_fp32)?;
        let kv_vram = d_k_fp32.byte_len() + d_v_fp32.byte_len();

        k_kern_fp32.set_arg_buffer(0, &d_q)?;
        k_kern_fp32.set_arg_buffer(1, &d_k_fp32)?;
        k_kern_fp32.set_arg_buffer(2, &d_v_fp32)?;
        k_kern_fp32.set_arg_buffer(3, &d_out)?;
        k_kern_fp32.set_arg_val(4, seq_len as u32)?;
        k_kern_fp32.set_arg_val(5, head_dim as u32)?;
        k_kern_fp32.set_arg_val(6, gqa_ratio)?;
        k_kern_fp32.set_arg_val(7, inv_sqrt_d)?;

        let ev_w = ctx.enqueue_1d(&k_kern_fp32, global_wg, local_128)?;
        ev_w.wait()?;

        let mut total_hw_ns = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            let ev = ctx.enqueue_1d(&k_kern_fp32, global_wg, local_128)?;
            total_hw_ns += ev.hardware_elapsed_ns()?;
        }
        ctx.read_buffer(&d_out, &mut out_host)?;
        let e2e_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let kernel_ms = (total_hw_ns as f64) * 1.0e-6 / (iters as f64);

        KvAttentionModeMetrics {
            mode_name: "GPU FP32 KV Flash-Decoding".to_string(),
            device_name: gpu.device_name.clone(),
            num_q_heads,
            num_kv_heads,
            seq_len,
            head_dim,
            kernel_ms,
            end_to_end_ms: e2e_ms,
            kv_vram_bytes: kv_vram,
            physical_traffic_bytes: logical_fp32_bytes,
            physical_bw_gbps: bw_gbps(logical_fp32_bytes, kernel_ms),
            effective_logical_fp32_bw_gbps: bw_gbps(logical_fp32_bytes, kernel_ms),
            cosine_sim_vs_fp32: cosine_similarity(&out_host, out_ref),
            max_abs_err_vs_fp32: max_abs_error(&out_host, out_ref),
        }
    };

    // 2. HyperVRAM v5 2D (kv_group, split_k) GQA Co-Tiled Compressed-KV (INT4) Flash-Decoding
    let gpu_hypervram_int4_kv = {
        let d_kq4 = ctx.upload_slice(CL_MEM_READ_ONLY, &k_q4.packed_q4)?;
        let d_kmeta = ctx.upload_slice(CL_MEM_READ_ONLY, &k_q4.packed_meta)?;
        let d_ksuper = ctx.upload_slice(CL_MEM_READ_ONLY, &k_q4.super_params)?;

        let d_vq4 = ctx.upload_slice(CL_MEM_READ_ONLY, &v_q4.packed_q4)?;
        let d_vmeta = ctx.upload_slice(CL_MEM_READ_ONLY, &v_q4.packed_meta)?;
        let d_vsuper = ctx.upload_slice(CL_MEM_READ_ONLY, &v_q4.super_params)?;

        let (_, _, _, split_k, _) =
            choose_gpu_kv_splitk_plan(&ctx.info, num_q_heads, num_kv_heads, seq_len);
        let exec = GqaSplitKvGpuExecutor::new(&ctx, &prog, num_q_heads, head_dim, split_k)?;

        let kv_vram = d_kq4.byte_len()
            + d_kmeta.byte_len()
            + d_ksuper.byte_len()
            + d_vq4.byte_len()
            + d_vmeta.byte_len()
            + d_vsuper.byte_len();
        let phys_traffic = k_q4.total_bytes() + v_q4.total_bytes() + (2 * num_q_heads * head_dim * 4);

        let _ = exec.run_profiled(
            &ctx,
            &d_q,
            &d_kq4,
            &d_kmeta,
            &d_ksuper,
            &d_vq4,
            &d_vmeta,
            &d_vsuper,
            &d_out,
            num_q_heads,
            num_kv_heads,
            seq_len,
            head_dim,
            pages_per_head,
        )?;

        let mut total_hw_ns = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            total_hw_ns += exec.run_profiled(
                &ctx,
                &d_q,
                &d_kq4,
                &d_kmeta,
                &d_ksuper,
                &d_vq4,
                &d_vmeta,
                &d_vsuper,
                &d_out,
                num_q_heads,
                num_kv_heads,
                seq_len,
                head_dim,
                pages_per_head,
            )?;
        }
        ctx.read_buffer(&d_out, &mut out_host)?;
        let e2e_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let kernel_ms = (total_hw_ns as f64) * 1.0e-6 / (iters as f64);

        KvAttentionModeMetrics {
            mode_name: "HyperVRAM Fused INT4 KV Flash-Decoding".to_string(),
            device_name: gpu.device_name.clone(),
            num_q_heads,
            num_kv_heads,
            seq_len,
            head_dim,
            kernel_ms,
            end_to_end_ms: e2e_ms,
            kv_vram_bytes: kv_vram,
            physical_traffic_bytes: phys_traffic,
            physical_bw_gbps: bw_gbps(phys_traffic, kernel_ms),
            effective_logical_fp32_bw_gbps: bw_gbps(logical_fp32_bytes, kernel_ms),
            cosine_sim_vs_fp32: cosine_similarity(&out_host, out_ref),
            max_abs_err_vs_fp32: max_abs_error(&out_host, out_ref),
        }
    };

    Ok(GpuKvAttentionReport {
        gpu: gpu.clone(),
        gpu_fp32_kv,
        gpu_hypervram_int4_kv,
    })
}

/// Executes the full Compressed KV-Cache Multi-Head Flash-Decoding Attention suite across all
/// live OpenCL GPUs and CPU AVX2, keeping peak host RAM strictly compact.
pub fn run_kv_attention_suite(
    gpus: &[GpuInfo],
    num_q_heads: usize,
    num_kv_heads: usize,
    seq_len: usize,
    head_dim: usize,
    iterations: usize,
) -> Result<KvAttentionSuiteReport, String> {
    assert!(head_dim >= GROUP_SIZE && head_dim % GROUP_SIZE == 0 && head_dim <= 256);
    assert!(num_kv_heads > 0 && num_q_heads % num_kv_heads == 0 && seq_len > 0);
    let iters = iterations.max(1);

    let q = generate_llm_tensor(num_q_heads * head_dim, 0xB22D_F662_2026_0011, 0.70);
    let k_fp32 = generate_llm_tensor(num_kv_heads * seq_len * head_dim, 0xB22D_F662_2026_0022, 0.65);
    let v_fp32 = generate_llm_tensor(num_kv_heads * seq_len * head_dim, 0xB22D_F662_2026_0033, 0.55);

    let out_ref = cpu_attention_fp32_reference(
        &q,
        &k_fp32,
        &v_fp32,
        num_q_heads,
        num_kv_heads,
        seq_len,
        head_dim,
    );

    let (k_q4, pages_per_head) = Group32Int4Tensor::quantize_kv_heads(
        &k_fp32,
        num_kv_heads,
        seq_len,
        head_dim,
        KV_PAGE_TOKENS,
    );
    let (v_q4, v_pages) = Group32Int4Tensor::quantize_kv_heads(
        &v_fp32,
        num_kv_heads,
        seq_len,
        head_dim,
        KV_PAGE_TOKENS,
    );
    assert_eq!(pages_per_head, v_pages);

    let mut out_cpu = vec![0.0f32; num_q_heads * head_dim];
    cpu_attention_kv_int4_avx2(
        &q,
        &k_q4,
        &v_q4,
        pages_per_head,
        num_q_heads,
        num_kv_heads,
        seq_len,
        head_dim,
        &mut out_cpu,
    );
    let t_cpu = Instant::now();
    for _ in 0..iters {
        cpu_attention_kv_int4_avx2(
            &q,
            &k_q4,
            &v_q4,
            pages_per_head,
            num_q_heads,
            num_kv_heads,
            seq_len,
            head_dim,
            &mut out_cpu,
        );
    }
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

    let logical_fp32_bytes =
        (2 * num_kv_heads * seq_len * head_dim + 2 * num_q_heads * head_dim) * 4;
    let kv_int4_bytes = k_q4.total_bytes() + v_q4.total_bytes();
    let kv_fp32_bytes = k_q4.fp32_bytes() + v_q4.fp32_bytes();
    let phys_traffic = kv_int4_bytes + 2 * num_q_heads * head_dim * 4;

    let cpu_avx2_int4_kv = KvAttentionModeMetrics {
        mode_name: "CPU AVX2 Compressed-KV Attention".to_string(),
        device_name: "CPU AVX2+FMA3".to_string(),
        num_q_heads,
        num_kv_heads,
        seq_len,
        head_dim,
        kernel_ms: cpu_ms,
        end_to_end_ms: cpu_ms,
        kv_vram_bytes: 0,
        physical_traffic_bytes: phys_traffic,
        physical_bw_gbps: bw_gbps(phys_traffic, cpu_ms),
        effective_logical_fp32_bw_gbps: bw_gbps(logical_fp32_bytes, cpu_ms),
        cosine_sim_vs_fp32: cosine_similarity(&out_cpu, &out_ref),
        max_abs_err_vs_fp32: max_abs_error(&out_cpu, &out_ref),
    };

    let mut gpu_reports = Vec::with_capacity(gpus.len());
    for gpu in gpus {
        let rep = run_gpu_kv_attention_comparison(
            gpu,
            &q,
            &k_fp32,
            &v_fp32,
            &k_q4,
            &v_q4,
            pages_per_head,
            &out_ref,
            num_q_heads,
            num_kv_heads,
            seq_len,
            head_dim,
            iters,
        )?;
        gpu_reports.push(rep);
    }

    let radeon_vram_bytes = gpus
        .iter()
        .find(|g| g.is_discrete || g.device_name.to_ascii_lowercase().contains("radeon"))
        .map(|g| g.global_mem_bytes)
        .unwrap_or(2 * 1024 * 1024 * 1024);

    let kv_bytes_per_elem =
        (kv_int4_bytes as f64) / ((k_q4.num_elements + v_q4.num_elements) as f64);
    let radeon_520_2gib_capacity = KvContextCapacity::compute(
        radeon_vram_bytes,
        num_kv_heads,
        head_dim,
        32,
        kv_bytes_per_elem,
    );

    Ok(KvAttentionSuiteReport {
        num_q_heads,
        num_kv_heads,
        seq_len,
        head_dim,
        iterations: iters,
        kv_fp32_bytes,
        kv_int4_bytes,
        kv_bytes_per_elem,
        kv_compression_ratio: (kv_fp32_bytes as f64) / (kv_int4_bytes as f64),
        radeon_520_2gib_capacity,
        cpu_avx2_int4_kv,
        gpu_reports,
    })
}
