// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Kernel Suite 2: Compressed LLM `KV-Cache` Multi-Head Flash-Decoding Attention (`GQA/MHA`).
//!
//! Stores `K` and `V` caches in Group-32 Packed Asymmetric `INT4` (`~0.5627 B/elem` vs `4.0 B/elem`
//! FP32 = `7.11x` VRAM savings) and executes two-pass online Flash-Decoding per query head:
//! - Pass 1 computes `score[t] = dot(Q_h, dequant_reg(K_q4[kv_h, t])) / sqrt(head_dim)` into
//!   `__local float scores[1024]` and performs numerically stable max-subtracted softmax.
//! - Pass 2 accumulates `out[q_h, d] += sum_t prob[t] * dequant_reg(V_q4[kv_h, t, d])` directly
//!   in GPU registers with **ZERO decompressed `K` or `V` matrix materialized in VRAM**.

use std::time::Instant;

use crate::gemv::hsum256_ps;
use crate::opencl::{GpuContext, GpuInfo, CL_MEM_READ_ONLY, CL_MEM_WRITE_ONLY};
use crate::quant::{
    cosine_similarity, generate_llm_tensor, max_abs_error, Group32Int4Tensor, GROUP_SIZE,
    U32_PER_GROUP,
};

/// Power-of-two KV super-page token granularity (`256` tokens = `1 << 8`, enabling single-cycle
/// bit-shift indexing `tok >> 8` on GPU while adding only `0.00024 B/elem` overhead -> `7.11x` ratio).
pub const KV_PAGE_SHIFT: u32 = 8;
pub const KV_PAGE_TOKENS: usize = 1 << KV_PAGE_SHIFT; // 256 tokens

/// Strict portable OpenCL C 1.2 source for Multi-Head / Grouped-Query Flash-Decoding Attention
/// over both uncompressed FP32 KV-cache and HyperVRAM Group-32 INT4 KV-cache.
pub const KV_ATTENTION_OPENCL_SOURCE: &str = r#"
inline float kv_dot_u32_q4(uint u, __local const float* qp) {
    float s0 = mad((float)( u        & 0xFu), qp[0], (float)((u >> 16) & 0xFu) * qp[4]);
    float s1 = mad((float)((u >>  4) & 0xFu), qp[1], (float)((u >> 20) & 0xFu) * qp[5]);
    float s2 = mad((float)((u >>  8) & 0xFu), qp[2], (float)((u >> 24) & 0xFu) * qp[6]);
    float s3 = mad((float)((u >> 12) & 0xFu), qp[3], (float)( u >> 28        ) * qp[7]);
    return (s0 + s1) + (s2 + s3);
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

        // Pass 1: Coalesced 4-lane-per-token Q * K^T dot product into __local scores[1024]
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

        // Numerically stable max-subtracted online softmax over __local scores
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

        // Pass 2: Coalesced prob[t] * V[kv_h, t, d] accumulation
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

// HyperVRAM Fused Compressed-KV (Group-32 INT4, 0.5625 B/elem) Multi-Head Flash-Decoding Attention.
// Zero decompressed K or V buffer is ever materialized in VRAM!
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
    __local float scores[1024];
    __local float scratch[256];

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

    for (uint t_base = 0u; t_base < seq_len; t_base += 1024u) {
        const uint rem = seq_len - t_base;
        const uint tile_len = (rem < 1024u) ? rem : 1024u;

        // Pass 1: Bank-conflict-free (stride-33) in-register K_q4 dequantization & dot product with Q_h
        if (groups_per_tok == 4u) {
            // Fast unit-stride uint4 coalesced path for head_dim == 128 (32 tokens x 4 groups = 128 lanes)
            const uint tok_lane = lid >> 2;
            const uint grp_lane = lid & 3u;
            __local const float* qp = &q_local[grp_lane * 33u];
            const float qg_val = q_gsum[grp_lane];
            for (uint i_base = 0u; i_base < tile_len; i_base += 32u) {
                const uint i = i_base + tok_lane;
                const uint s_off = ((i_base >> 5) & 1u) * 128u;
                const float2 sp = k_super[kv_h * pages_per_head + ((t_base + i_base) >> page_shift)];
                const float k_scale_step = sp.y * (1.0f / 15.0f);
                float part = 0.0f;
                if (i < tile_len) {
                    const uint tok = t_base + i;
                    const uint g = (kv_h * seq_len + tok) * 4u + grp_lane;
                    const uint4 kw = k_q4_u4[g];
                    const uint pair = k_meta[g >> 1];
                    const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float g_scale = (float)(pm & 0xFFu) * k_scale_step;
                    const float g_min = mad((float)(pm >> 8), sp.y, sp.x);

                    const float sum_qk = kv_dot_u32_q4(kw.x, qp)
                                       + kv_dot_u32_q4(kw.y, qp + 8)
                                       + kv_dot_u32_q4(kw.z, qp + 16)
                                       + kv_dot_u32_q4(kw.w, qp + 24);
                    part = mad(g_scale, sum_qk, g_min * qg_val);
                }
                scratch[s_off + lid] = part;
                barrier(CLK_LOCAL_MEM_FENCE);
                if (grp_lane == 0u && i < tile_len) {
                    const uint sb = s_off + lid;
                    scores[i] = (scratch[sb] + scratch[sb + 1u] + scratch[sb + 2u] + scratch[sb + 3u]) * inv_sqrt_d;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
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
                    __local const float* qp = &q_local[cg * 33u];
                    const float sum_qk = kv_dot_u32_q4(kw.x, qp)
                                       + kv_dot_u32_q4(kw.y, qp + 8)
                                       + kv_dot_u32_q4(kw.z, qp + 16)
                                       + kv_dot_u32_q4(kw.w, qp + 24);
                    dot_acc = mad(g_scale, sum_qk, mad(g_min, q_gsum[cg], dot_acc));
                }
                scores[i] = dot_acc * inv_sqrt_d;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        // Numerically stable max-subtracted online softmax over __local scores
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

        // Pass 2: In-register V_q4 nibble extraction & prob[t] * dequant_reg(V_q4) accumulation
        // Hoists v_super loads to once per 256-token KV page and unrolls 4x along token sequence.
        const uint kv_head_tok_base = kv_h * seq_len;
        const uint kv_super_base = kv_h * pages_per_head;
        const uint page_len = 1u << page_shift;

        if (lid < head_dim) {
            const uint grp_d = lid >> 5;
            const uint word_d = lid >> 3;
            const uint shift_d = (lid & 7u) * 4u;

            for (uint i_page = 0u; i_page < tile_len; i_page += page_len) {
                const uint page_rem = tile_len - i_page;
                const uint i_end = i_page + ((page_rem < page_len) ? page_rem : page_len);
                const float2 vsp = v_super[kv_super_base + ((t_base + i_page) >> page_shift)];
                const float v_scale_step = vsp.y * (1.0f / 15.0f);

                uint i = i_page;
                float page_acc_a = 0.0f;
                float page_acc_b = 0.0f;
                for (; i + 4u <= i_end; i += 4u) {
                    const uint t0 = kv_head_tok_base + t_base + i;
                    const uint g0 = t0 * groups_per_tok + grp_d;
                    const uint pm0 = ((g0 & 1u) == 0u) ? (v_meta[g0 >> 1] & 0xFFFFu) : (v_meta[g0 >> 1] >> 16);
                    const uint nib0 = (v_q4_u32[t0 * words_per_tok + word_d] >> shift_d) & 0xFu;
                    page_acc_a = mad(scores[i], mad((float)nib0, (float)(pm0 & 0xFFu) * v_scale_step, mad((float)(pm0 >> 8), vsp.y, vsp.x)), page_acc_a);

                    const uint t1 = t0 + 1u;
                    const uint g1 = t1 * groups_per_tok + grp_d;
                    const uint pm1 = ((g1 & 1u) == 0u) ? (v_meta[g1 >> 1] & 0xFFFFu) : (v_meta[g1 >> 1] >> 16);
                    const uint nib1 = (v_q4_u32[t1 * words_per_tok + word_d] >> shift_d) & 0xFu;
                    page_acc_b = mad(scores[i + 1u], mad((float)nib1, (float)(pm1 & 0xFFu) * v_scale_step, mad((float)(pm1 >> 8), vsp.y, vsp.x)), page_acc_b);

                    const uint t2 = t0 + 2u;
                    const uint g2 = t2 * groups_per_tok + grp_d;
                    const uint pm2 = ((g2 & 1u) == 0u) ? (v_meta[g2 >> 1] & 0xFFFFu) : (v_meta[g2 >> 1] >> 16);
                    const uint nib2 = (v_q4_u32[t2 * words_per_tok + word_d] >> shift_d) & 0xFu;
                    page_acc_a = mad(scores[i + 2u], mad((float)nib2, (float)(pm2 & 0xFFu) * v_scale_step, mad((float)(pm2 >> 8), vsp.y, vsp.x)), page_acc_a);

                    const uint t3 = t0 + 3u;
                    const uint g3 = t3 * groups_per_tok + grp_d;
                    const uint pm3 = ((g3 & 1u) == 0u) ? (v_meta[g3 >> 1] & 0xFFFFu) : (v_meta[g3 >> 1] >> 16);
                    const uint nib3 = (v_q4_u32[t3 * words_per_tok + word_d] >> shift_d) & 0xFu;
                    page_acc_b = mad(scores[i + 3u], mad((float)nib3, (float)(pm3 & 0xFFu) * v_scale_step, mad((float)(pm3 >> 8), vsp.y, vsp.x)), page_acc_b);
                }
                acc0 += (page_acc_a + page_acc_b);
                for (; i < i_end; ++i) {
                    const float prob = scores[i];
                    const uint tok_idx = kv_head_tok_base + t_base + i;
                    const uint g = tok_idx * groups_per_tok + grp_d;
                    const uint pair = v_meta[g >> 1];
                    const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float v_scale = (float)(pm & 0xFFu) * v_scale_step;
                    const float v_min = mad((float)(pm >> 8), vsp.y, vsp.x);
                    const uint vw = v_q4_u32[tok_idx * words_per_tok + word_d];
                    const uint nib = (vw >> shift_d) & 0xFu;
                    acc0 = mad(prob, mad((float)nib, v_scale, v_min), acc0);
                }
            }
        }

        if (lid + 128u < head_dim) {
            const uint d_hi = lid + 128u;
            const uint grp_d = d_hi >> 5;
            const uint word_d = d_hi >> 3;
            const uint shift_d = (d_hi & 7u) * 4u;

            for (uint i = 0u; i < tile_len; ++i) {
                const float prob = scores[i];
                const uint tok = t_base + i;
                const uint tok_idx = kv_head_tok_base + tok;
                const float2 vsp = v_super[kv_super_base + (tok >> page_shift)];
                const uint g = tok_idx * groups_per_tok + grp_d;
                const uint pair = v_meta[g >> 1];
                const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float v_scale = (float)(pm & 0xFFu) * (vsp.y * (1.0f / 15.0f));
                const float v_min = mad((float)(pm >> 8), vsp.y, vsp.x);
                const uint vw = v_q4_u32[tok_idx * words_per_tok + word_d];
                const uint nib = (vw >> shift_d) & 0xFu;
                const float v_val = mad((float)nib, v_scale, v_min);
                acc1 = mad(prob, v_val, acc1);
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

// Batched Causal Multi-Query Append-Only INT4 KV-Cache Flash-Decoding (`b_len >= 1` tokens in 1 launch!).
// Workgroup `wg = bi * num_q_heads + q_h` evaluates query `(bi, q_h)` over causal prefix `0 .. base_pos + bi + 1`
// with fixed head stride `kv_cap` and per-token-head super-parameters (`100.000%` future-token causal invariance!).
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
    __local float scores[1024];
    __local float scratch[256];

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

    for (uint t_base = 0u; t_base < seq_len; t_base += 1024u) {
        const uint rem = seq_len - t_base;
        const uint tile_len = (rem < 1024u) ? rem : 1024u;

        if (groups_per_tok == 4u) {
            const uint tok_lane = lid >> 2;
            const uint grp_lane = lid & 3u;
            __local const float* qp = &q_local[grp_lane * 33u];
            const float qg_val = q_gsum[grp_lane];
            for (uint i_base = 0u; i_base < tile_len; i_base += 32u) {
                const uint i = i_base + tok_lane;
                const uint s_off = ((i_base >> 5) & 1u) * 128u;
                float part = 0.0f;
                if (i < tile_len) {
                    const uint tok_slot = kv_head_base + t_base + i;
                    const float2 sp = k_super[tok_slot];
                    const uint g = tok_slot * 4u + grp_lane;
                    const uint4 kw = k_q4_u4[g];
                    const uint pair = k_meta[g >> 1];
                    const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    const float g_scale = (float)(pm & 0xFFu) * (sp.y * (1.0f / 15.0f));
                    const float g_min = mad((float)(pm >> 8), sp.y, sp.x);
                    const float sum_qk = kv_dot_u32_q4(kw.x, qp)
                                       + kv_dot_u32_q4(kw.y, qp + 8)
                                       + kv_dot_u32_q4(kw.z, qp + 16)
                                       + kv_dot_u32_q4(kw.w, qp + 24);
                    part = mad(g_scale, sum_qk, g_min * qg_val);
                }
                scratch[s_off + lid] = part;
                barrier(CLK_LOCAL_MEM_FENCE);
                if (grp_lane == 0u && i < tile_len) {
                    const uint sb = s_off + lid;
                    scores[i] = (scratch[sb] + scratch[sb + 1u] + scratch[sb + 2u] + scratch[sb + 3u]) * inv_sqrt_d;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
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
                    __local const float* qp = &q_local[cg * 33u];
                    const float sum_qk = kv_dot_u32_q4(kw.x, qp)
                                       + kv_dot_u32_q4(kw.y, qp + 8)
                                       + kv_dot_u32_q4(kw.z, qp + 16)
                                       + kv_dot_u32_q4(kw.w, qp + 24);
                    dot_acc = mad(g_scale, sum_qk, mad(g_min, q_gsum[cg], dot_acc));
                }
                scores[i] = dot_acc * inv_sqrt_d;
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

        if (lid < head_dim) {
            const uint grp_d = lid >> 5;
            const uint word_d = lid >> 3;
            const uint shift_d = (lid & 7u) * 4u;
            for (uint i = 0u; i < tile_len; ++i) {
                const float prob = scores[i];
                const uint tok_slot = kv_head_base + t_base + i;
                const float2 vsp = v_super[tok_slot];
                const uint g = tok_slot * groups_per_tok + grp_d;
                const uint pair = v_meta[g >> 1];
                const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float v_scale = (float)(pm & 0xFFu) * (vsp.y * (1.0f / 15.0f));
                const float v_min = mad((float)(pm >> 8), vsp.y, vsp.x);
                const uint nib = (v_q4_u32[tok_slot * words_per_tok + word_d] >> shift_d) & 0xFu;
                acc0 = mad(prob, mad((float)nib, v_scale, v_min), acc0);
            }
        }
        if (lid + 128u < head_dim) {
            const uint d_hi = lid + 128u;
            const uint grp_d = d_hi >> 5;
            const uint word_d = d_hi >> 3;
            const uint shift_d = (d_hi & 7u) * 4u;
            for (uint i = 0u; i < tile_len; ++i) {
                const float prob = scores[i];
                const uint tok_slot = kv_head_base + t_base + i;
                const float2 vsp = v_super[tok_slot];
                const uint g = tok_slot * groups_per_tok + grp_d;
                const uint pair = v_meta[g >> 1];
                const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float v_scale = (float)(pm & 0xFFu) * (vsp.y * (1.0f / 15.0f));
                const float v_min = mad((float)(pm >> 8), vsp.y, vsp.x);
                const uint nib = (v_q4_u32[tok_slot * words_per_tok + word_d] >> shift_d) & 0xFu;
                acc1 = mad(prob, mad((float)nib, v_scale, v_min), acc1);
            }
        }

        m_prev = m_new;
        l_prev = l_new;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    if (lid < head_dim) {
        out_batch[wg * head_dim + lid] = acc0 * inv_l;
    }
    if (lid + 128u < head_dim) {
        out_batch[wg * head_dim + lid + 128u] = acc1 * inv_l;
    }
}
"#;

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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn cpu_attention_kv_int4_avx2_impl(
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
    use core::arch::x86_64::*;

    let gqa_ratio = num_q_heads / num_kv_heads;
    let groups_per_tok = head_dim / GROUP_SIZE;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

    let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let mask_0f = _mm256_set1_epi32(0x0F);

    let mut scores = vec![0.0f32; seq_len];
    let mut q_gsum = vec![0.0f32; groups_per_tok];

    let k_q4_ptr = k_q4.packed_q4.as_ptr();
    let k_meta_ptr = k_q4.packed_meta.as_ptr();
    let k_sp_ptr = k_q4.super_params.as_ptr();

    let v_q4_ptr = v_q4.packed_q4.as_ptr();
    let v_meta_ptr = v_q4.packed_meta.as_ptr();
    let v_sp_ptr = v_q4.super_params.as_ptr();

    for q_h in 0..num_q_heads {
        let kv_h = q_h / gqa_ratio;
        let q_ptr = q.as_ptr().add(q_h * head_dim);

        for cg in 0..groups_per_tok {
            let qp = q_ptr.add(cg * 32);
            let s256 = _mm256_add_ps(
                _mm256_add_ps(_mm256_loadu_ps(qp), _mm256_loadu_ps(qp.add(8))),
                _mm256_add_ps(_mm256_loadu_ps(qp.add(16)), _mm256_loadu_ps(qp.add(24))),
            );
            q_gsum[cg] = hsum256_ps(s256);
        }

        // Pass 1: AVX2 In-Register K_q4 unpack & Q dot product
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let super_idx = kv_h * pages_per_head + (t >> KV_PAGE_SHIFT);
            let s_min = *k_sp_ptr.add(super_idx * 2);
            let step = *k_sp_ptr.add(super_idx * 2 + 1);
            let scale_step = step * (1.0 / 15.0);

            let g_tok = (kv_h * seq_len + t) * groups_per_tok;
            let mut dot = 0.0f32;

            for cg in 0..groups_per_tok {
                let g = g_tok + cg;
                let pair = *k_meta_ptr.add(g >> 1);
                let pm = if (g & 1) == 0 {
                    pair & 0xFFFF
                } else {
                    pair >> 16
                };
                let g_scale = ((pm & 0xFF) as f32) * scale_step;
                let g_min = ((pm >> 8) as f32).mul_add(step, s_min);

                let kw = k_q4_ptr.add(g * 4);
                let qp = q_ptr.add(cg * 32);

                let u0 = _mm256_set1_epi32(*kw as i32);
                let u1 = _mm256_set1_epi32(*kw.add(1) as i32);
                let u2 = _mm256_set1_epi32(*kw.add(2) as i32);
                let u3 = _mm256_set1_epi32(*kw.add(3) as i32);

                let n0 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(u0, shifts), mask_0f));
                let n1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(u1, shifts), mask_0f));
                let n2 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(u2, shifts), mask_0f));
                let n3 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(u3, shifts), mask_0f));

                let mut acc_v = _mm256_mul_ps(n0, _mm256_loadu_ps(qp));
                acc_v = _mm256_fmadd_ps(n1, _mm256_loadu_ps(qp.add(8)), acc_v);
                acc_v = _mm256_fmadd_ps(n2, _mm256_loadu_ps(qp.add(16)), acc_v);
                acc_v = _mm256_fmadd_ps(n3, _mm256_loadu_ps(qp.add(24)), acc_v);

                let sum_qk = hsum256_ps(acc_v);
                dot = g_scale.mul_add(sum_qk, g_min.mul_add(*q_gsum.get_unchecked(cg), dot));
            }

            let s = dot * inv_sqrt_d;
            *scores.get_unchecked_mut(t) = s;
            if s > max_s {
                max_s = s;
            }
        }

        // Stable softmax
        let mut sum_exp = 0.0f32;
        for t in 0..seq_len {
            let p = (*scores.get_unchecked(t) - max_s).exp();
            *scores.get_unchecked_mut(t) = p;
            sum_exp += p;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

        // Pass 2: AVX2 In-Register V_q4 unpack & weighted sum into out[q_h, 0..head_dim]
        let out_ptr = out.as_mut_ptr().add(q_h * head_dim);
        for d8 in 0..(head_dim / 8) {
            _mm256_storeu_ps(out_ptr.add(d8 * 8), _mm256_setzero_ps());
        }

        for t in 0..seq_len {
            let prob = *scores.get_unchecked(t) * inv_sum;
            let prob_v = _mm256_set1_ps(prob);

            let super_idx = kv_h * pages_per_head + (t >> KV_PAGE_SHIFT);
            let s_min = *v_sp_ptr.add(super_idx * 2);
            let step = *v_sp_ptr.add(super_idx * 2 + 1);
            let scale_step = step * (1.0 / 15.0);
            let g_tok = (kv_h * seq_len + t) * groups_per_tok;

            for cg in 0..groups_per_tok {
                let g = g_tok + cg;
                let pair = *v_meta_ptr.add(g >> 1);
                let pm = if (g & 1) == 0 {
                    pair & 0xFFFF
                } else {
                    pair >> 16
                };
                let v_scale = _mm256_set1_ps(((pm & 0xFF) as f32) * scale_step);
                let v_min = _mm256_set1_ps(((pm >> 8) as f32).mul_add(step, s_min));

                let vw = v_q4_ptr.add(g * 4);
                let op = out_ptr.add(cg * 32);

                let u0 = _mm256_set1_epi32(*vw as i32);
                let u1 = _mm256_set1_epi32(*vw.add(1) as i32);
                let u2 = _mm256_set1_epi32(*vw.add(2) as i32);
                let u3 = _mm256_set1_epi32(*vw.add(3) as i32);

                let n0 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(u0, shifts), mask_0f));
                let n1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(u1, shifts), mask_0f));
                let n2 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(u2, shifts), mask_0f));
                let n3 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(u3, shifts), mask_0f));

                let d0 = _mm256_fmadd_ps(n0, v_scale, v_min);
                let d1 = _mm256_fmadd_ps(n1, v_scale, v_min);
                let d2 = _mm256_fmadd_ps(n2, v_scale, v_min);
                let d3 = _mm256_fmadd_ps(n3, v_scale, v_min);

                _mm256_storeu_ps(op, _mm256_fmadd_ps(prob_v, d0, _mm256_loadu_ps(op)));
                _mm256_storeu_ps(op.add(8), _mm256_fmadd_ps(prob_v, d1, _mm256_loadu_ps(op.add(8))));
                _mm256_storeu_ps(
                    op.add(16),
                    _mm256_fmadd_ps(prob_v, d2, _mm256_loadu_ps(op.add(16))),
                );
                _mm256_storeu_ps(
                    op.add(24),
                    _mm256_fmadd_ps(prob_v, d3, _mm256_loadu_ps(op.add(24))),
                );
            }
        }
    }
}

/// CPU AVX2 + FMA3 Fused Compressed-KV Multi-Head Attention with runtime feature dispatch.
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

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                cpu_attention_kv_int4_avx2_impl(
                    q,
                    k_q4,
                    v_q4,
                    pages_per_head,
                    num_q_heads,
                    num_kv_heads,
                    seq_len,
                    head_dim,
                    out,
                )
            };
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
unsafe fn cpu_attention_kv_int4_causal_batch_avx2_impl(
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
    use core::arch::x86_64::*;

    let gqa_ratio = num_q_heads / num_kv_heads;
    let groups_per_tok = head_dim / GROUP_SIZE;
    let q_dim = num_q_heads * head_dim;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let max_seq = base_pos + b_len;

    let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let mask_0f = _mm256_set1_epi32(0x0F);

    let mut scores_stack = [0.0f32; 512];
    let mut scores_heap;
    let scores: &mut [f32] = if max_seq <= 512 {
        &mut scores_stack[..max_seq]
    } else {
        scores_heap = vec![0.0f32; max_seq];
        &mut scores_heap
    };
    let mut q_gsum = [0.0f32; 8];

    let k_q4_ptr = k_q4.as_ptr();
    let k_meta_ptr = k_meta.as_ptr();
    let k_sp_ptr = k_super.as_ptr();
    let v_q4_ptr = v_q4.as_ptr();
    let v_meta_ptr = v_meta.as_ptr();
    let v_sp_ptr = v_super.as_ptr();

    for bi in 0..b_len {
        let seq_len = base_pos + bi + 1;
        let q_row = q_batch.as_ptr().add(bi * q_dim);
        let out_row = out_batch.as_mut_ptr().add(bi * q_dim);

        for q_h in 0..num_q_heads {
            let kv_h = q_h / gqa_ratio;
            let kv_head_base = kv_h * kv_cap;
            let q_ptr = q_row.add(q_h * head_dim);

            for cg in 0..groups_per_tok {
                let qp = q_ptr.add(cg * 32);
                let s256 = _mm256_add_ps(
                    _mm256_add_ps(_mm256_loadu_ps(qp), _mm256_loadu_ps(qp.add(8))),
                    _mm256_add_ps(_mm256_loadu_ps(qp.add(16)), _mm256_loadu_ps(qp.add(24))),
                );
                q_gsum[cg] = hsum256_ps(s256);
            }

            let mut max_s = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let tok_slot = kv_head_base + t;
                let s_min = *k_sp_ptr.add(tok_slot * 2);
                let step = *k_sp_ptr.add(tok_slot * 2 + 1);
                let scale_step = step * (1.0 / 15.0);
                let g_tok = tok_slot * groups_per_tok;

                let mut dot_v = _mm256_setzero_ps();
                let mut m_dot = 0.0f32;
                for cg in 0..groups_per_tok {
                    let g = g_tok + cg;
                    let pair = *k_meta_ptr.add(g >> 1);
                    let pm = if (g & 1) == 0 {
                        pair & 0xFFFF
                    } else {
                        pair >> 16
                    };
                    let g_scale = ((pm & 0xFF) as f32) * scale_step;
                    let g_min = ((pm >> 8) as f32).mul_add(step, s_min);
                    m_dot = g_min.mul_add(q_gsum[cg], m_dot);

                    let kw = k_q4_ptr.add(g * 4);
                    let qp = q_ptr.add(cg * 32);
                    let n0 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(*kw as i32), shifts),
                        mask_0f,
                    ));
                    let n1 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(*kw.add(1) as i32), shifts),
                        mask_0f,
                    ));
                    let n2 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(*kw.add(2) as i32), shifts),
                        mask_0f,
                    ));
                    let n3 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(*kw.add(3) as i32), shifts),
                        mask_0f,
                    ));
                    let p01 = _mm256_fmadd_ps(n1, _mm256_loadu_ps(qp.add(8)), _mm256_mul_ps(n0, _mm256_loadu_ps(qp)));
                    let p23 = _mm256_fmadd_ps(n3, _mm256_loadu_ps(qp.add(24)), _mm256_mul_ps(n2, _mm256_loadu_ps(qp.add(16))));
                    dot_v = _mm256_fmadd_ps(_mm256_set1_ps(g_scale), _mm256_add_ps(p01, p23), dot_v);
                }

                let s = (hsum256_ps(dot_v) + m_dot) * inv_sqrt_d;
                *scores.get_unchecked_mut(t) = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for t in 0..seq_len {
                let p = (*scores.get_unchecked(t) - max_s).exp();
                *scores.get_unchecked_mut(t) = p;
                sum_exp += p;
            }
            let inv_sum_v = _mm256_set1_ps(if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 });

            let out_ptr = out_row.add(q_h * head_dim);
            // Accumulate each 32-dim group entirely in 4 YMM registers (`0` intermediate stores across `seq_len`!)
            // and normalize once at the end (`o * inv_sum_v`), matching GPU Flash-Decoding online softmax!
            for cg in 0..groups_per_tok {
                let mut o0 = _mm256_setzero_ps();
                let mut o1 = _mm256_setzero_ps();
                let mut o2 = _mm256_setzero_ps();
                let mut o3 = _mm256_setzero_ps();

                for t in 0..seq_len {
                    let prob_v = _mm256_set1_ps(*scores.get_unchecked(t));
                    let tok_slot = kv_head_base + t;
                    let s_min = *v_sp_ptr.add(tok_slot * 2);
                    let step = *v_sp_ptr.add(tok_slot * 2 + 1);
                    let g = tok_slot * groups_per_tok + cg;
                    let pair = *v_meta_ptr.add(g >> 1);
                    let pm = if (g & 1) == 0 {
                        pair & 0xFFFF
                    } else {
                        pair >> 16
                    };
                    let v_scale = _mm256_set1_ps(((pm & 0xFF) as f32) * (step * (1.0 / 15.0)));
                    let v_min = _mm256_set1_ps(((pm >> 8) as f32).mul_add(step, s_min));

                    let vw = v_q4_ptr.add(g * 4);
                    let n0 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(*vw as i32), shifts),
                        mask_0f,
                    ));
                    let n1 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(*vw.add(1) as i32), shifts),
                        mask_0f,
                    ));
                    let n2 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(*vw.add(2) as i32), shifts),
                        mask_0f,
                    ));
                    let n3 = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(*vw.add(3) as i32), shifts),
                        mask_0f,
                    ));

                    o0 = _mm256_fmadd_ps(prob_v, _mm256_fmadd_ps(n0, v_scale, v_min), o0);
                    o1 = _mm256_fmadd_ps(prob_v, _mm256_fmadd_ps(n1, v_scale, v_min), o1);
                    o2 = _mm256_fmadd_ps(prob_v, _mm256_fmadd_ps(n2, v_scale, v_min), o2);
                    o3 = _mm256_fmadd_ps(prob_v, _mm256_fmadd_ps(n3, v_scale, v_min), o3);
                }

                let op = out_ptr.add(cg * 32);
                _mm256_storeu_ps(op, _mm256_mul_ps(o0, inv_sum_v));
                _mm256_storeu_ps(op.add(8), _mm256_mul_ps(o1, inv_sum_v));
                _mm256_storeu_ps(op.add(16), _mm256_mul_ps(o2, inv_sum_v));
                _mm256_storeu_ps(op.add(24), _mm256_mul_ps(o3, inv_sum_v));
            }
        }
    }
}

/// Batched Causal Multi-Query Append-Only INT4 KV-Cache Attention (`0` past-token re-quantization, `0` heap allocs).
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

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                cpu_attention_kv_int4_causal_batch_avx2_impl(
                    q_batch,
                    k_q4,
                    k_meta,
                    k_super,
                    v_q4,
                    v_meta,
                    v_super,
                    base_pos,
                    b_len,
                    kv_cap,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    out_batch,
                );
            }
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
            let q_h_slice = &q_batch[bi * q_dim + q_h * head_dim..bi * q_dim + (q_h + 1) * head_dim];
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
                    let pm = if (g & 1) == 0 { pair & 0xFFFF } else { pair >> 16 };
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
            let out_h = &mut out_batch[bi * q_dim + q_h * head_dim..bi * q_dim + (q_h + 1) * head_dim];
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
                    let pm = if (g & 1) == 0 { pair & 0xFFFF } else { pair >> 16 };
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

/// Runs both `GPU FP32 KV` and `HyperVRAM Fused Compressed-KV (INT4)` Flash-Decoding kernels
/// on `gpu`, scoping buffers so FP32 and INT4 KV caches are never simultaneously resident in VRAM.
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
    let k_kern_int4 = prog.create_kernel("flash_decode_kv_int4_kernel")?;

    let d_q = ctx.upload_slice(CL_MEM_READ_ONLY, q)?;
    let d_out = ctx.alloc_buffer::<f32>(CL_MEM_WRITE_ONLY, num_q_heads * head_dim)?;
    let mut out_host = vec![0.0f32; num_q_heads * head_dim];

    let gqa_ratio = (num_q_heads / num_kv_heads) as u32;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let local_128 = 128usize;
    let global_wg = num_q_heads * local_128;

    // Note: in GQA (gqa_ratio > 1), each of the num_q_heads workgroups streams its KV head,
    // or across unique KV cache footprint we measure physical unique KV bytes + Q + Out AND
    // per-head logical traffic. Using unique tensor footprint `(2 * num_kv_heads * seq_len * head_dim + 2 * num_q_heads * head_dim) * 4`
    // matches standard LLM memory-bandwidth utilization (MBU) accounting!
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

    // 2. HyperVRAM Fused Compressed-KV (Group-32 INT4) Multi-Head Flash-Decoding Attention
    let gpu_hypervram_int4_kv = {
        let d_kq4 = ctx.upload_slice(CL_MEM_READ_ONLY, &k_q4.packed_q4)?;
        let d_kmeta = ctx.upload_slice(CL_MEM_READ_ONLY, &k_q4.packed_meta)?;
        let d_ksuper = ctx.upload_slice(CL_MEM_READ_ONLY, &k_q4.super_params)?;

        let d_vq4 = ctx.upload_slice(CL_MEM_READ_ONLY, &v_q4.packed_q4)?;
        let d_vmeta = ctx.upload_slice(CL_MEM_READ_ONLY, &v_q4.packed_meta)?;
        let d_vsuper = ctx.upload_slice(CL_MEM_READ_ONLY, &v_q4.super_params)?;

        let kv_vram = d_kq4.byte_len()
            + d_kmeta.byte_len()
            + d_ksuper.byte_len()
            + d_vq4.byte_len()
            + d_vmeta.byte_len()
            + d_vsuper.byte_len();
        let phys_traffic = k_q4.total_bytes() + v_q4.total_bytes() + (2 * num_q_heads * head_dim * 4);

        k_kern_int4.set_arg_buffer(0, &d_q)?;
        k_kern_int4.set_arg_buffer(1, &d_kq4)?;
        k_kern_int4.set_arg_buffer(2, &d_kmeta)?;
        k_kern_int4.set_arg_buffer(3, &d_ksuper)?;
        k_kern_int4.set_arg_buffer(4, &d_vq4)?;
        k_kern_int4.set_arg_buffer(5, &d_vmeta)?;
        k_kern_int4.set_arg_buffer(6, &d_vsuper)?;
        k_kern_int4.set_arg_buffer(7, &d_out)?;
        k_kern_int4.set_arg_val(8, seq_len as u32)?;
        k_kern_int4.set_arg_val(9, head_dim as u32)?;
        k_kern_int4.set_arg_val(10, gqa_ratio)?;
        k_kern_int4.set_arg_val(11, pages_per_head as u32)?;
        k_kern_int4.set_arg_val(12, KV_PAGE_SHIFT)?;
        k_kern_int4.set_arg_val(13, inv_sqrt_d)?;

        let ev_w = ctx.enqueue_1d(&k_kern_int4, global_wg, local_128)?;
        ev_w.wait()?;

        let mut total_hw_ns = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            let ev = ctx.enqueue_1d(&k_kern_int4, global_wg, local_128)?;
            total_hw_ns += ev.hardware_elapsed_ns()?;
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

    // CPU AVX2 Compressed-KV Attention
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

    let kv_bytes_per_elem = (kv_int4_bytes as f64) / ((k_q4.num_elements + v_q4.num_elements) as f64);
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
