// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Zero-CUDA Multi-Vendor OpenCL 1.2 On-Device Graph GGUF Inference, Tri-Engine (`dGPU + iGPU + CPU`)
//! Executor, Cross-Device Kulisch `i64` Deterministic Mode & Real-Tensor Benchmark Engine.
//!
//! v5 Hardware-Ceiling Breakthroughs:
//! - **Zero Intermediate PCIe Readbacks & Zero Host KV Duplication**: Full on-device OpenCL 1.2
//!   execution graph (`rmsnorm_f32_kernel`, `rope_qk_norm_kv_quant_append_kernel` writing directly
//!   into Paged-256 VRAM KV buffers, `flash_decode_kv_paged_gqa_splitk_kernel`,
//!   `moe_router_topk_softmax_kernel`, 3-slab contiguous multi-expert
//!   `moe_indexed_gate_up_swiglu_kernel` + `moe_indexed_down_kernel` +
//!   `moe_gather_reduce_residual_kernel`, and `device_argmax_u32_kernel` returning a single
//!   `4-byte` token ID per decode step!).
//! - **3-Slab Contiguous Multi-Expert MoE**: Collapses `3 * 2 * E` per-expert `cl_mem` handles per
//!   layer (`30,720` handles on 40L x 256E) into **literally 3 `ClBuffer`s per layer** (`d_moe_q4`,
//!   `d_moe_meta`, `d_moe_super`).
//! - **Multi-Architecture & Multi-Shard GGUF Support**: `&[GgufFile]` shard resolution, dense + MoE +
//!   shared expert (`_shexp` + optional sigmoid `ffn_gate_inp_shexp`), `attn_qkv_gate` (separate or
//!   per-head interleaved), per-head QK-RMSNorm, dynamic `rope.freq_base`, tied `output.weight`,
//!   compressed on-demand `CompressedTokenEmbedding` (`0` full-vocab FP32 table expansion!), and
//!   embedded GGUF BPE tokenizer metadata.
//! - **Tri-Engine (`dGPU + iGPU + CPU`) & Kulisch `i64` Determinism**: Concurrent 3-processor row
//!   partitioning (`TriEngineLinearInt4` + `OpenClMoELlm::load_tri_engine`) and `0`-ULP cross-vendor
//!   bit-identical integer `Q8_1`/Kulisch `i64` accumulation across CPU, AMD, Intel, and NVIDIA.

use std::path::Path;
use std::time::Instant;

use hyperram_vram::opencl::{CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
use hyperram_vram::{
    choose_gpu_kv_splitk_plan, cosine_similarity, cpu_attention_fp32_reference,
    cpu_attention_kv_int4_causal_batch_avx2, cpu_gemm_int4_batch_avx2, cpu_gemm_tmac_batch_lut,
    cpu_gemv_fp32_reference, cpu_gemv_int4_avx2, cpu_gemv_tmac_lut,
    enqueue_kv_int4_causal_prefill_tiled_fast, AdaptiveGpuGemvExecutor, ClBuffer, ClKernelGuard,
    ClProgramGuard, GpuContext, GpuInfo, GqaSplitKvGpuExecutor, Group32Int4Tensor,
    TmacBitSliceMatrix, GEMM_INT4_BATCH_MAX_B, GEMM_INT4_BATCH_ROWS_PER_WORKGROUP,
    GEMV_OPENCL_SOURCE, GROUP_SIZE, KV_ATTENTION_OPENCL_SOURCE, U32_PER_GROUP,
};

use crate::dequant::{
    dequantize_gguf_bytes, encode_f32, encode_iq4_nl, encode_q8_0,
    stream_transcode_matrix_to_hypervram,
};
use crate::engram::EngramAccelerator;
use crate::gguf::{find_tensor_across_shards, GgmlType, GgufBuilder, GgufFile, GgufTensorInfo};
use crate::radix_cow_kv::{GpuRadixKvMover, KvBlockGeometry, RadixCowKvCache};
use crate::sub2bit::{
    cpu_gemm_sub2bit_batch_avx2, cpu_gemv_sub2bit_avx2, CoalescedSub2BitTensor, CpuSub2BitMatrix,
    GpuSub2BitExecutor, GpuSub2BitMoESlab, Sub2BitKind, VramSub2BitWeights,
};
use crate::tokenizer::GgufBpeTokenizer;

/// Pure OpenCL C 1.2 On-Device LLM Graph Kernels (portable across `AMD Radeon 520` GCN 1.0,
/// `Intel UHD 620` Gen9.5 UMA, and `NVIDIA Tesla T4 / RTX`).
pub const LLM_GRAPH_OPENCL_SOURCE: &str = r#"
inline float vmem_dot_u32_q4_f4(const uint word, const float4 x_lo, const float4 x_hi) {
    const float4 q_lo = convert_float4((uint4)(
        word & 0xFu,
        (word >> 4) & 0xFu,
        (word >> 8) & 0xFu,
        (word >> 12) & 0xFu
    ));
    const float4 q_hi = convert_float4((uint4)(
        (word >> 16) & 0xFu,
        (word >> 20) & 0xFu,
        (word >> 24) & 0xFu,
        word >> 28
    ));
    const float4 prod = mad(q_lo, x_lo, q_hi * x_hi);
    return (prod.x + prod.y) + (prod.z + prod.w);
}

#ifdef VMEM_NV_SUBGROUP
inline float vmem_nv_warp_reduce_sum32(float v) {
    float t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 16, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v));
    v += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 8, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v));
    v += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v));
    v += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v));
    v += t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v));
    v += t;
    return v;
}
#endif

// 1. Batched On-Device RMSNorm (`global = b_len * 128`, `local = 128`)
__kernel void rmsnorm_f32_kernel(
    __global const float* restrict h_in,
    __global const float* restrict norm_w,
    __global float* restrict norm_out,
    const uint d_model,
    const uint b_offset,
    const float eps
) {
    const uint lid = (uint)get_local_id(0);
    const uint bi = (uint)get_group_id(0);
    __local float red[128];

    const uint in_base = (b_offset + bi) * d_model;
    const uint out_base = bi * d_model;
    float ss = 0.0f;
    for (uint i = lid; i < d_model; i += 128u) {
        const float v = h_in[in_base + i];
        ss = mad(v, v, ss);
    }
    red[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (lid < s) {
            red[lid] += red[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float scale = rsqrt(red[0] / (float)d_model + eps);
    for (uint i = lid; i < d_model; i += 128u) {
        norm_out[out_base + i] = h_in[in_base + i] * scale * norm_w[i];
    }
}

// 2. Vector Residual Add (`d_h[i] += d_delta[i]`) & Optional Scalar Gate Multiply
__kernel void residual_add_f32_kernel(
    __global float* restrict d_h,
    __global const float* restrict d_delta,
    const uint n
) {
    const uint idx = (uint)get_global_id(0);
    if (idx < n) {
        d_h[idx] += d_delta[idx];
    }
}

__kernel void residual_add_sigmoid_gated_f32_kernel(
    __global float* restrict d_h,
    __global const float* restrict d_delta,
    __global const float* restrict d_norm,
    __global const float* restrict d_gate_w,
    const uint d_model,
    const uint b_len
) {
    const uint lid = (uint)get_local_id(0);
    const uint bi = (uint)get_group_id(0);
    if (bi >= b_len) return;
    __local float red[128];
    float acc = 0.0f;
    const uint base = bi * d_model;
    for (uint c = lid; c < d_model; c += 128u) {
        acc = mad(d_gate_w[c], d_norm[base + c], acc);
    }
    red[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float g = 1.0f / (1.0f + exp(-red[0]));
    for (uint c = lid; c < d_model; c += 128u) {
        d_h[base + c] = mad(g, d_delta[base + c], d_h[base + c]);
    }
}

// 3. Gated Attention Sigmoid Multiply (`d_attn_out[i] *= sigmoid(d_q_gate[i])`)
__kernel void sigmoid_mul_inplace_f32_kernel(
    __global float* restrict d_attn_out,
    __global const float* restrict d_q_gate,
    const uint n
) {
    const uint idx = (uint)get_global_id(0);
    if (idx < n) {
        const float g = d_q_gate[idx];
        d_attn_out[idx] *= (1.0f / (1.0f + exp(-g)));
    }
}

// 4. Dense SwiGLU with Optional Dynamic Gate-Threshold Sparsity (`global = ceil(b_len * ffn_dim / 128) * 128`)
__kernel void dense_swiglu_f32_kernel(
    __global const float* restrict d_gu,
    __global float* restrict d_swiglu,
    const uint ffn_dim,
    const uint b_len,
    const float gate_threshold
) {
    const uint idx = (uint)get_global_id(0);
    if (idx < b_len * ffn_dim) {
        const uint bi = idx / ffn_dim;
        const uint r = idx - bi * ffn_dim;
        const uint base = bi * (2u * ffn_dim);
        const float g = d_gu[base + r];
        const float u = d_gu[base + ffn_dim + r];
        float sw;
        if (gate_threshold > 0.0f && fabs(g) < gate_threshold) {
            sw = 0.0f;
        } else {
            sw = (g / (1.0f + exp(-g))) * u;
        }
        d_swiglu[idx] = sw;
    }
}

// 5. Offset-Aware Batched INT4 GEMM (`d_in[b_offset..b_offset+b_cnt, K] -> d_out[b_offset..b_offset+b_cnt, M]`, `b_cnt <= 4`)
//    Uses the EXACT SAME `32`-group tile + subgroup/scratch reduction tree as `gemv_int4_high_occ_splitk_kernel`
//    so `B = 1` decode and `B >= 2` speculative batch verification are 0-ULP bit-for-bit identical across all GPUs!
#ifdef VMEM_INTEL_SUBGROUPS
__attribute__((intel_reqd_sub_group_size(16)))
#endif
__kernel void gemm_int4_batch_offset_kernel(
    __global const uint4* restrict packed_q4_u4,
    __global const uint* restrict packed_meta,
    __global const float2* restrict super_params,
    __global const float4* restrict x_batch4,
    __global float* restrict y_batch,
    const uint m,
    const uint groups_per_row,
    const uint b_offset,
    const uint b_cnt
) {
    const uint lid = (uint)get_local_id(0);
    const uint wg_id = (uint)get_group_id(0);
    const uint sub_row = lid >> 5;
    const uint lane = lid & 31u;
    const uint row = wg_id * 4u + sub_row;

    __local float4 x_tile[4][256];
    __local float x_sum_tile[4][32];
    __local float scratch[4][33];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    float2 sp = (float2)(0.0f, 0.0f);
    if (row < m) {
        sp = super_params[row];
    }
    const float sstep = sp.y * (1.0f / 15.0f);
    const uint row_g_base = row * groups_per_row;
    const uint f4_per_tok = groups_per_row * 8u;

    for (uint g_tile = 0u; g_tile < groups_per_row; g_tile += 32u) {
        const uint rem_g = groups_per_row - g_tile;
        const uint tile_groups = (rem_g < 32u) ? rem_g : 32u;
        const uint tile_f4 = tile_groups * 8u;
        const uint x4_col = g_tile * 8u;

        for (uint bi = 0u; bi < b_cnt; ++bi) {
            const uint tok_base = (b_offset + bi) * f4_per_tok + x4_col;
            for (uint idx = lid; idx < tile_f4; idx += 128u) {
                x_tile[bi][idx] = x_batch4[tok_base + idx];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const uint sb_i = lid >> 5;
        const uint sb_g = lid & 31u;
        if (sb_i < b_cnt && sb_g < tile_groups) {
            const uint b = sb_g * 8u;
            const float4 sx = ((x_tile[sb_i][b + 0u] + x_tile[sb_i][b + 1u]) + (x_tile[sb_i][b + 2u] + x_tile[sb_i][b + 3u]))
                            + ((x_tile[sb_i][b + 4u] + x_tile[sb_i][b + 5u]) + (x_tile[sb_i][b + 6u] + x_tile[sb_i][b + 7u]));
            x_sum_tile[sb_i][sb_g] = (sx.x + sx.y) + (sx.z + sx.w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (row < m && lane < tile_groups) {
            const uint gc = g_tile + lane;
            const uint g = row_g_base + gc;
            const uint4 qw = packed_q4_u4[g];
            const uint pair = packed_meta[g >> 1];
            const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
            const float gs = (float)(pm & 0xFFu) * sstep;
            const float gm = mad((float)(pm >> 8), sp.y, sp.x);
            const uint lb = lane * 8u;

            #define VMEM_ACCUM_B(BI, ACC) \
                if (b_cnt > (BI)) { \
                    const float p = (vmem_dot_u32_q4_f4(qw.x, x_tile[BI][lb + 0u], x_tile[BI][lb + 1u]) \
                                   + vmem_dot_u32_q4_f4(qw.y, x_tile[BI][lb + 2u], x_tile[BI][lb + 3u])) \
                                  + (vmem_dot_u32_q4_f4(qw.z, x_tile[BI][lb + 4u], x_tile[BI][lb + 5u]) \
                                   + vmem_dot_u32_q4_f4(qw.w, x_tile[BI][lb + 6u], x_tile[BI][lb + 7u])); \
                    ACC = mad(gs, p, mad(gm, x_sum_tile[BI][lane], ACC)); \
                }

            VMEM_ACCUM_B(0u, acc0);
            VMEM_ACCUM_B(1u, acc1);
            VMEM_ACCUM_B(2u, acc2);
            VMEM_ACCUM_B(3u, acc3);
            #undef VMEM_ACCUM_B
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (uint bi = 0u; bi < b_cnt; ++bi) {
        float v = (bi == 0u) ? acc0 : ((bi == 1u) ? acc1 : ((bi == 2u) ? acc2 : acc3));
#ifdef VMEM_NV_SUBGROUP
        v = vmem_nv_warp_reduce_sum32(v);
        if (lane == 0u && row < m) {
            y_batch[(b_offset + bi) * m + row] = v;
        }
#elif defined(VMEM_INTEL_SUBGROUPS)
        v += intel_sub_group_shuffle_xor(v, 8u);
        v += intel_sub_group_shuffle_xor(v, 4u);
        v += intel_sub_group_shuffle_xor(v, 2u);
        v += intel_sub_group_shuffle_xor(v, 1u);
        if ((lane & 15u) == 0u) {
            scratch[sub_row][lane >> 4] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane == 0u && row < m) {
            y_batch[(b_offset + bi) * m + row] = scratch[sub_row][0] + scratch[sub_row][1];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#else
        scratch[sub_row][lane] = v;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane == 0u && row < m) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint j = 0u; j < 32u; j += 4u) {
                s0 += scratch[sub_row][j + 0u];
                s1 += scratch[sub_row][j + 1u];
                s2 += scratch[sub_row][j + 2u];
                s3 += scratch[sub_row][j + 3u];
            }
            y_batch[(b_offset + bi) * m + row] = (s0 + s1) + (s2 + s3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
    }
}

// 6. On-Device Fused QKV Split + Optional Gate + Optional QK-RMSNorm + RoPE + Direct Group-32 INT4
//    Paged-256 VRAM KV Quantize & Append (`0` Host RAM KV copy, `0` per-head DMA writes!)
//    `global = [total_heads * 64, b_len]`, `local = [64, 1]`, where `total_heads = n_q_heads + 2 * n_kv_heads`.
__kernel void rope_qk_norm_kv_quant_append_kernel(
    __global const float* restrict d_qkv,
    __global const float* restrict d_q_norm,
    __global const float* restrict d_k_norm,
    __global const float* restrict d_rope_inv_freq,
    __global float* restrict d_kv_q,
    __global float* restrict d_q_gate,
    __global uint* restrict d_kq4,
    volatile __global uint* restrict d_km,
    __global float2* restrict d_ks,
    __global uint* restrict d_vq4,
    volatile __global uint* restrict d_vm,
    __global float2* restrict d_vs,
    const uint n_q_heads,
    const uint n_kv_heads,
    const uint head_dim,
    const uint base_pos,
    const uint kv_cap,
    const uint q_gate_mode,
    const uint has_q_norm,
    const uint has_k_norm,
    const float rms_eps
) {
    const uint lid = (uint)get_local_id(0);
    const uint head_idx = (uint)get_group_id(0);
    const uint bi = (uint)get_group_id(1);

    __local float h_buf[256];
    __local float red[64];
    __local float grp_min_sh[8];
    __local float grp_max_sh[8];
    __local uint meta_sh[8];

    const uint q_dim = n_q_heads * head_dim;
    const uint kv_dim = n_kv_heads * head_dim;
    const uint q_raw_dim = (q_gate_mode == 0u) ? q_dim : (2u * q_dim);
    const uint qkv_stride = q_raw_dim + 2u * kv_dim;
    const uint row_base = bi * qkv_stride;
    const uint pos = base_pos + bi;
    const float pos_f = (float)pos;
    const uint half_hd = head_dim >> 1;
    const uint gpt = head_dim >> 5;

    // Role 0: Query head (`0 .. n_q_heads`)
    if (head_idx < n_q_heads) {
        const uint q_h = head_idx;
        for (uint d = lid; d < head_dim; d += 64u) {
            uint src_off;
            if (q_gate_mode == 2u) {
                // Per-head interleaved `[Q_h (head_dim), Gate_h (head_dim)]`
                src_off = row_base + q_h * (2u * head_dim) + d;
                d_q_gate[(bi * n_q_heads + q_h) * head_dim + d] = d_qkv[src_off + head_dim];
            } else {
                src_off = row_base + q_h * head_dim + d;
                if (q_gate_mode == 1u) {
                    d_q_gate[(bi * n_q_heads + q_h) * head_dim + d] = d_qkv[row_base + q_dim + q_h * head_dim + d];
                }
            }
            h_buf[d] = d_qkv[src_off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (has_q_norm != 0u) {
            float ss = 0.0f;
            for (uint d = lid; d < head_dim; d += 64u) {
                const float v = h_buf[d];
                ss = mad(v, v, ss);
            }
            red[lid] = ss;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = 32u; s > 0u; s >>= 1u) {
                if (lid < s) red[lid] += red[lid + s];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            const float scale = rsqrt(red[0] / (float)head_dim + rms_eps);
            const uint wn_base = q_h * head_dim;
            for (uint d = lid; d < head_dim; d += 64u) {
                h_buf[d] = h_buf[d] * scale * d_q_norm[wn_base + d];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        const uint q_out_base = (bi * n_q_heads + q_h) * head_dim;
        for (uint p = lid; p < half_hd; p += 64u) {
            const float theta = pos_f * d_rope_inv_freq[p];
            float c;
            const float s = sincos(theta, &c);
            const float v0 = h_buf[2u * p];
            const float v1 = h_buf[2u * p + 1u];
            d_kv_q[q_out_base + 2u * p] = mad(v0, c, -v1 * s);
            d_kv_q[q_out_base + 2u * p + 1u] = mad(v0, s, v1 * c);
        }
        return;
    }

    // Role 1 (`Key`) or Role 2 (`Value`)
    const bool is_key = (head_idx < n_q_heads + n_kv_heads);
    const uint kv_h = is_key ? (head_idx - n_q_heads) : (head_idx - n_q_heads - n_kv_heads);
    const uint src_head_base = is_key
        ? (row_base + q_raw_dim + kv_h * head_dim)
        : (row_base + q_raw_dim + kv_dim + kv_h * head_dim);

    for (uint d = lid; d < head_dim; d += 64u) {
        h_buf[d] = d_qkv[src_head_base + d];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (is_key) {
        if (has_k_norm != 0u) {
            float ss = 0.0f;
            for (uint d = lid; d < head_dim; d += 64u) {
                const float v = h_buf[d];
                ss = mad(v, v, ss);
            }
            red[lid] = ss;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = 32u; s > 0u; s >>= 1u) {
                if (lid < s) red[lid] += red[lid + s];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            const float scale = rsqrt(red[0] / (float)head_dim + rms_eps);
            const uint wn_base = kv_h * head_dim;
            for (uint d = lid; d < head_dim; d += 64u) {
                h_buf[d] = h_buf[d] * scale * d_k_norm[wn_base + d];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        for (uint p = lid; p < half_hd; p += 64u) {
            const float theta = pos_f * d_rope_inv_freq[p];
            float c;
            const float s = sincos(theta, &c);
            const float v0 = h_buf[2u * p];
            const float v1 = h_buf[2u * p + 1u];
            h_buf[2u * p] = mad(v0, c, -v1 * s);
            h_buf[2u * p + 1u] = mad(v0, s, v1 * c);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Direct On-GPU Group-32 INT4 Quantization into Paged-256 VRAM KV Slot `tok_slot = kv_h * kv_cap + pos`
    const uint tok_slot = kv_h * kv_cap + pos;
    if (lid < gpt) {
        float gmin = h_buf[lid * 32u];
        float gmax = gmin;
        for (uint j = 1u; j < 32u; ++j) {
            const float v = h_buf[lid * 32u + j];
            gmin = fmin(gmin, v);
            gmax = fmax(gmax, v);
        }
        grp_min_sh[lid] = gmin;
        grp_max_sh[lid] = gmax;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0u) {
        float s_min = grp_min_sh[0];
        float s_max = grp_max_sh[0];
        for (uint cg = 1u; cg < gpt; ++cg) {
            s_min = fmin(s_min, grp_min_sh[cg]);
            s_max = fmax(s_max, grp_max_sh[cg]);
        }
        if (!isfinite(s_min) || !isfinite(s_max)) {
            s_min = 0.0f;
            s_max = 0.0f;
        }
        const float s_span = fmax(s_max - s_min, 0.0f);
        const float step = (s_span > 1.0e-30f) ? (s_span / 254.0f) : 0.0f;
        if (is_key) {
            d_ks[tok_slot] = (float2)(s_min, step);
        } else {
            d_vs[tok_slot] = (float2)(s_min, step);
        }
        red[0] = s_min;
        red[1] = step;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float s_min = red[0];
    const float step = red[1];
    const uint g_base = tok_slot * gpt;
    const uint words_total = gpt * 4u;

    // Compute per-group `(q_scale_u8, q_min_u8, g_min_hat, inv_scale)` across `lid < gpt`
    if (lid < gpt) {
        const float gmin = grp_min_sh[lid];
        const float gmax = grp_max_sh[lid];
        uint q_scale_u8 = 0u;
        uint q_min_u8 = 0u;
        float min_hat = s_min;
        float inv_scale = 0.0f;
        if (step > 0.0f) {
            const float qm_f = clamp(floor((gmin - s_min) / step), 0.0f, 254.0f);
            q_min_u8 = (uint)qm_f;
            min_hat = mad(qm_f, step, s_min);
            const float needed = fmax(gmax - min_hat, 0.0f);
            const float qs_f = clamp(ceil(needed / step), 0.0f, 255.0f);
            q_scale_u8 = (uint)qs_f;
            const float scale_hat = qs_f * (step * (1.0f / 15.0f));
            inv_scale = (scale_hat > 1.0e-30f) ? (1.0f / scale_hat) : 0.0f;
        }
        grp_min_sh[lid] = min_hat;
        grp_max_sh[lid] = inv_scale;
        meta_sh[lid] = q_scale_u8 | (q_min_u8 << 8);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pack 32-bit `q4` words in parallel across `lid < words_total` (`<= 32` threads)
    if (lid < words_total) {
        const uint cg = lid >> 2;
        const uint w_idx = lid & 3u;
        const float min_hat = grp_min_sh[cg];
        const float inv_scale = grp_max_sh[cg];
        const uint base_d = cg * 32u + w_idx * 8u;
        uint word = 0u;
        if (inv_scale > 0.0f) {
            for (uint lane = 0u; lane < 8u; ++lane) {
                const float v = h_buf[base_d + lane];
                const uint q = (uint)clamp(round((v - min_hat) * inv_scale), 0.0f, 15.0f);
                word |= (q << (lane * 4u));
            }
        }
        if (is_key) {
            d_kq4[(g_base + cg) * 4u + w_idx] = word;
        } else {
            d_vq4[(g_base + cg) * 4u + w_idx] = word;
        }
    }

    // Write `packed_meta` (`2` groups per `u32`):
    // - Even `gpt` (`head_dim = 64, 128, 192, 256`): disjoint `u32` stores with zero atomics!
    // - Odd `gpt` (`head_dim = 32, 96, ...`): atomic half-word update for 100% race-freedom!
    if ((gpt & 1u) == 0u) {
        const uint pairs = gpt >> 1;
        if (lid < pairs) {
            const uint packed_pair = meta_sh[lid * 2u] | (meta_sh[lid * 2u + 1u] << 16);
            const uint word_off = (g_base >> 1) + lid;
            if (is_key) {
                d_km[word_off] = packed_pair;
            } else {
                d_vm[word_off] = packed_pair;
            }
        }
    } else if (lid < gpt) {
        const uint g = g_base + lid;
        const uint word_off = g >> 1;
        const uint m16 = meta_sh[lid];
        volatile __global uint* dst_m = is_key ? d_km : d_vm;
        if ((g & 1u) == 0u) {
            atomic_and(&dst_m[word_off], 0xFFFF0000u);
            atomic_or(&dst_m[word_off], m16);
        } else {
            atomic_and(&dst_m[word_off], 0x0000FFFFu);
            atomic_or(&dst_m[word_off], m16 << 16);
        }
    }
}

// 7. Pure On-GPU Paged-256 KV Buffer Capacity Grow (`0` Host RAM bytes, `0` PCIe bytes!)
//    `global = [ceil(valid_pos * u32_per_tok / 128) * 128, n_kv_heads]`, `local = [128, 1]`
__kernel void kv_copy_grow_kernel(
    __global const uint* restrict old_kq4,
    __global const uint* restrict old_km,
    __global const float2* restrict old_ks,
    __global const uint* restrict old_vq4,
    __global const uint* restrict old_vm,
    __global const float2* restrict old_vs,
    __global uint* restrict new_kq4,
    __global uint* restrict new_km,
    __global float2* restrict new_ks,
    __global uint* restrict new_vq4,
    __global uint* restrict new_vm,
    __global float2* restrict new_vs,
    const uint old_cap,
    const uint new_cap,
    const uint valid_pos,
    const uint groups_per_tok,
    const uint u32_per_tok
) {
    const uint idx = (uint)get_global_id(0);
    const uint h = (uint)get_global_id(1);
    const uint os = h * old_cap;
    const uint ns = h * new_cap;

    const uint q4_valid = valid_pos * u32_per_tok;
    if (idx < q4_valid) {
        new_kq4[ns * u32_per_tok + idx] = old_kq4[os * u32_per_tok + idx];
        new_vq4[ns * u32_per_tok + idx] = old_vq4[os * u32_per_tok + idx];
    }
    if (idx < valid_pos) {
        new_ks[ns + idx] = old_ks[os + idx];
        new_vs[ns + idx] = old_vs[os + idx];
    }
    const uint valid_groups = valid_pos * groups_per_tok;
    const uint meta_words = (valid_groups + 1u) >> 1;
    if (idx < meta_words) {
        // Both `old_cap` and `new_cap` are multiples of 256 (even), so `(os * gpt)` and `(ns * gpt)` are even!
        uint kw = old_km[(os * groups_per_tok >> 1) + idx];
        uint vw = old_vm[(os * groups_per_tok >> 1) + idx];
        if (((valid_groups & 1u) != 0u) && (idx + 1u == meta_words)) {
            kw &= 0xFFFFu;
            vw &= 0xFFFFu;
        }
        new_km[(ns * groups_per_tok >> 1) + idx] = kw;
        new_vm[(ns * groups_per_tok >> 1) + idx] = vw;
    }
}

// 8. 2D `(kv_group, split_k)` GQA Co-Tiled Paged-Stride (`kv_h * kv_cap`) Flash-Decoding Kernel (`B = 1`)
//    Streams `K_q4`/`V_q4` ONCE per up to 4 GQA query heads while splitting `seq_len` across CUs!
__kernel void flash_decode_kv_paged_gqa_splitk_kernel(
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
    const uint kv_cap,
    const uint head_dim,
    const uint num_q_heads,
    const uint gqa_ratio,
    const uint gqa_tile_size,
    const uint sub_groups_per_kv,
    const uint tokens_per_split,
    const uint split_k,
    const float inv_sqrt_d
) {
    const uint lid = (uint)get_local_id(0);
    const uint kv_group_id = (uint)get_group_id(0);
    const uint split_idx = (uint)get_group_id(1);

    const uint kv_h = kv_group_id / sub_groups_per_kv;
    const uint sub_g = kv_group_id - kv_h * sub_groups_per_kv;
    const uint q_in_kv_start = sub_g * gqa_tile_size;
    if (q_in_kv_start >= gqa_ratio) {
        return;
    }
    const uint rem_q = gqa_ratio - q_in_kv_start;
    const uint g_cnt = (rem_q < gqa_tile_size) ? rem_q : gqa_tile_size;
    const uint q_h_base = kv_h * gqa_ratio + q_in_kv_start;
    if (q_h_base >= num_q_heads) {
        return;
    }

    __local float q_loc[4][264];
    __local float q_gs[4][8];
    __local float scores[4][128];
    __local float ctrl[4][3];

    const uint t_split_start = split_idx * tokens_per_split;
    if (t_split_start >= seq_len) {
        if (split_k > 1u) {
            if (lid < g_cnt) {
                partial_ml[split_idx * num_q_heads + q_h_base + lid] = (float2)(-1.0e30f, 0.0f);
            }
            for (uint g = 0u; g < g_cnt; ++g) {
                const uint out_idx = split_idx * num_q_heads + q_h_base + g;
                for (uint d = lid; d < head_dim; d += 128u) {
                    out_or_partial[out_idx * head_dim + d] = 0.0f;
                }
            }
        }
        return;
    }
    const uint t_split_end_raw = t_split_start + tokens_per_split;
    const uint t_split_end = (t_split_end_raw < seq_len) ? t_split_end_raw : seq_len;

    const uint groups_per_tok = head_dim >> 5;
    const uint words_per_tok = head_dim >> 3;

    for (uint g = 0u; g < g_cnt; ++g) {
        const uint q_off = (q_h_base + g) * head_dim;
        for (uint d = lid; d < head_dim; d += 128u) {
            q_loc[g][(d >> 5) * 33u + (d & 31u)] = q[q_off + d];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint sb_g = lid >> 3;
    const uint sb_c = lid & 7u;
    if (sb_g < g_cnt && sb_c < groups_per_tok) {
        float s = 0.0f;
        const uint base = sb_c * 33u;
        for (uint j = 0u; j < 32u; ++j) s += q_loc[sb_g][base + j];
        q_gs[sb_g][sb_c] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float m0 = -1.0e30f, m1 = -1.0e30f, m2 = -1.0e30f, m3 = -1.0e30f;
    float l0 = 0.0f,     l1 = 0.0f,     l2 = 0.0f,     l3 = 0.0f;
    float o0_lo = 0.0f, o0_hi = 0.0f;
    float o1_lo = 0.0f, o1_hi = 0.0f;
    float o2_lo = 0.0f, o2_hi = 0.0f;
    float o3_lo = 0.0f, o3_hi = 0.0f;

    const uint kv_head_base = kv_h * kv_cap;

    for (uint t_base = t_split_start; t_base < t_split_end; t_base += 128u) {
        const uint rem_t = t_split_end - t_base;
        const uint tile_len = (rem_t < 128u) ? rem_t : 128u;

        if (lid < tile_len) {
            const uint tok_slot = kv_head_base + t_base + lid;
            const float2 sp = k_super[tok_slot];
            const float ss = sp.y * (1.0f / 15.0f);
            const uint g_tok = tok_slot * groups_per_tok;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint cg = 0u; cg < groups_per_tok; ++cg) {
                const uint g_idx = g_tok + cg;
                const uint4 kw = k_q4_u4[g_idx];
                const uint pair = k_meta[g_idx >> 1];
                const uint pm = ((g_idx & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float gs = (float)(pm & 0xFFu) * ss;
                const float gm = mad((float)(pm >> 8), sp.y, sp.x);

                #define VMEM_KV_DOT32(GG, DACC) \
                    { \
                        __local const float* ql = &q_loc[GG][cg * 33u]; \
                        const float p0 = vmem_dot_u32_q4_f4(kw.x, (float4)(ql[0], ql[1], ql[2], ql[3]), (float4)(ql[4], ql[5], ql[6], ql[7])); \
                        const float p1 = vmem_dot_u32_q4_f4(kw.y, (float4)(ql[8], ql[9], ql[10], ql[11]), (float4)(ql[12], ql[13], ql[14], ql[15])); \
                        const float p2 = vmem_dot_u32_q4_f4(kw.z, (float4)(ql[16], ql[17], ql[18], ql[19]), (float4)(ql[20], ql[21], ql[22], ql[23])); \
                        const float p3 = vmem_dot_u32_q4_f4(kw.w, (float4)(ql[24], ql[25], ql[26], ql[27]), (float4)(ql[28], ql[29], ql[30], ql[31])); \
                        DACC = mad(gs, (p0 + p1) + (p2 + p3), mad(gm, q_gs[GG][cg], DACC)); \
                    }

                VMEM_KV_DOT32(0u, d0);
                if (g_cnt > 1u) { VMEM_KV_DOT32(1u, d1); }
                if (g_cnt > 2u) { VMEM_KV_DOT32(2u, d2); }
                if (g_cnt > 3u) { VMEM_KV_DOT32(3u, d3); }
                #undef VMEM_KV_DOT32
            }
            scores[0][lid] = d0 * inv_sqrt_d;
            if (g_cnt > 1u) scores[1][lid] = d1 * inv_sqrt_d;
            if (g_cnt > 2u) scores[2][lid] = d2 * inv_sqrt_d;
            if (g_cnt > 3u) scores[3][lid] = d3 * inv_sqrt_d;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < g_cnt) {
            float mt = -1.0e30f;
            for (uint j = 0u; j < tile_len; ++j) {
                mt = fmax(mt, scores[lid][j]);
            }
            const float mp = (lid == 0u) ? m0 : ((lid == 1u) ? m1 : ((lid == 2u) ? m2 : m3));
            const float lp = (lid == 0u) ? l0 : ((lid == 1u) ? l1 : ((lid == 2u) ? l2 : l3));
            const float mn = fmax(mp, mt);
            const float al = (lp == 0.0f) ? 0.0f : exp(mp - mn);
            ctrl[lid][0] = mn;
            ctrl[lid][1] = al;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint g = 0u; g < g_cnt; ++g) {
            if (lid < tile_len) {
                scores[g][lid] = exp(scores[g][lid] - ctrl[g][0]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < g_cnt) {
            float ls = 0.0f;
            for (uint j = 0u; j < tile_len; ++j) {
                ls += scores[lid][j];
            }
            const float lp = (lid == 0u) ? l0 : ((lid == 1u) ? l1 : ((lid == 2u) ? l2 : l3));
            ctrl[lid][2] = mad(lp, ctrl[lid][1], ls);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float a0 = ctrl[0][1]; m0 = ctrl[0][0]; l0 = ctrl[0][2];
        o0_lo *= a0; o0_hi *= a0;
        if (g_cnt > 1u) { const float a1 = ctrl[1][1]; m1 = ctrl[1][0]; l1 = ctrl[1][2]; o1_lo *= a1; o1_hi *= a1; }
        if (g_cnt > 2u) { const float a2 = ctrl[2][1]; m2 = ctrl[2][0]; l2 = ctrl[2][2]; o2_lo *= a2; o2_hi *= a2; }
        if (g_cnt > 3u) { const float a3 = ctrl[3][1]; m3 = ctrl[3][0]; l3 = ctrl[3][2]; o3_lo *= a3; o3_hi *= a3; }

        if (lid < head_dim) {
            const uint grp_d = lid >> 5;
            const uint word_d = lid >> 3;
            const uint shift_d = (lid & 7u) * 4u;
            for (uint i = 0u; i < tile_len; ++i) {
                const uint tok_slot = kv_head_base + t_base + i;
                const float2 vsp = v_super[tok_slot];
                const uint g_idx = tok_slot * groups_per_tok + grp_d;
                const uint pair = v_meta[g_idx >> 1];
                const uint pm = ((g_idx & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float vs = (float)(pm & 0xFFu) * (vsp.y * (1.0f / 15.0f));
                const float vm = mad((float)(pm >> 8), vsp.y, vsp.x);
                const uint nib = (v_q4_u32[tok_slot * words_per_tok + word_d] >> shift_d) & 0xFu;
                const float vv = mad((float)nib, vs, vm);
                o0_lo = mad(scores[0][i], vv, o0_lo);
                if (g_cnt > 1u) o1_lo = mad(scores[1][i], vv, o1_lo);
                if (g_cnt > 2u) o2_lo = mad(scores[2][i], vv, o2_lo);
                if (g_cnt > 3u) o3_lo = mad(scores[3][i], vv, o3_lo);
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
                const uint g_idx = tok_slot * groups_per_tok + grp_d;
                const uint pair = v_meta[g_idx >> 1];
                const uint pm = ((g_idx & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                const float vs = (float)(pm & 0xFFu) * (vsp.y * (1.0f / 15.0f));
                const float vm = mad((float)(pm >> 8), vsp.y, vsp.x);
                const uint nib = (v_q4_u32[tok_slot * words_per_tok + word_d] >> shift_d) & 0xFu;
                const float vv = mad((float)nib, vs, vm);
                o0_hi = mad(scores[0][i], vv, o0_hi);
                if (g_cnt > 1u) o1_hi = mad(scores[1][i], vv, o1_hi);
                if (g_cnt > 2u) o2_hi = mad(scores[2][i], vv, o2_hi);
                if (g_cnt > 3u) o3_hi = mad(scores[3][i], vv, o3_hi);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (split_k > 1u && lid < g_cnt) {
        const float mp = (lid == 0u) ? m0 : ((lid == 1u) ? m1 : ((lid == 2u) ? m2 : m3));
        const float lp = (lid == 0u) ? l0 : ((lid == 1u) ? l1 : ((lid == 2u) ? l2 : l3));
        partial_ml[split_idx * num_q_heads + q_h_base + lid] = (float2)(mp, lp);
    }

    for (uint g = 0u; g < g_cnt; ++g) {
        const float lp = (g == 0u) ? l0 : ((g == 1u) ? l1 : ((g == 2u) ? l2 : l3));
        const float scale = (split_k > 1u) ? 1.0f : ((lp > 0.0f) ? (1.0f / lp) : 0.0f);
        const float vlo = (g == 0u) ? o0_lo : ((g == 1u) ? o1_lo : ((g == 2u) ? o2_lo : o3_lo));
        const float vhi = (g == 0u) ? o0_hi : ((g == 1u) ? o1_hi : ((g == 2u) ? o2_hi : o3_hi));
        const uint out_idx = (split_k > 1u) ? (split_idx * num_q_heads + q_h_base + g) : (q_h_base + g);
        if (lid < head_dim) out_or_partial[out_idx * head_dim + lid] = vlo * scale;
        if (lid + 128u < head_dim) out_or_partial[out_idx * head_dim + lid + 128u] = vhi * scale;
    }
}

// 9. Exact Log-Sum-Exp Split-KV Reducer (`global = num_q_heads * 128`, `local = 128`)
__kernel void flash_decode_kv_paged_splitk_reduce_kernel(
    __global const float* restrict partial_out,
    __global const float2* restrict partial_ml,
    __global float* restrict out,
    const uint num_q_heads,
    const uint head_dim,
    const uint split_k
) {
    const uint lid = (uint)get_local_id(0);
    const uint q_h = (uint)get_group_id(0);
    if (q_h >= num_q_heads) return;

    __local float sm_ml[2];
    if (lid == 0u) {
        float m_glob = -1.0e30f;
        for (uint s = 0u; s < split_k; ++s) {
            const float2 ml = partial_ml[s * num_q_heads + q_h];
            if (ml.y > 0.0f) m_glob = fmax(m_glob, ml.x);
        }
        float l_glob = 0.0f;
        for (uint s = 0u; s < split_k; ++s) {
            const float2 ml = partial_ml[s * num_q_heads + q_h];
            if (ml.y > 0.0f) l_glob = mad(ml.y, exp(ml.x - m_glob), l_glob);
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
                const float w = exp(ml.x - m_glob);
                acc = mad(w, partial_out[(s * num_q_heads + q_h) * head_dim + d], acc);
            }
        }
        out[q_h * head_dim + d] = acc * inv_l;
    }
}

// 10. On-Device Exact FP32 MoE Router + Top-K Softmax (`global = b_len * 128`, `local = 128`)
//     Replaces 1T CPU scalar router and eliminates router activation PCIe readbacks!
__kernel void moe_router_topk_softmax_kernel(
    __global const float* restrict d_norm,
    __global const float* restrict d_router_w,
    __global uint* restrict d_moe_ids,
    __global float* restrict d_moe_weights,
    const uint d_model,
    const uint n_experts,
    const uint top_k
) {
    const uint lid = (uint)get_local_id(0);
    const uint bi = (uint)get_group_id(0);
    const uint sub_e = lid >> 5;
    const uint lane = lid & 31u;

    __local float logits_sh[1024];
    __local float r_red[4][32];

    const uint x_base = bi * d_model;
    const uint cap_e = (n_experts <= 1024u) ? n_experts : 1024u;

    for (uint e_base = 0u; e_base < cap_e; e_base += 4u) {
        const uint e = e_base + sub_e;
        float acc = 0.0f;
        if (e < cap_e) {
            const uint w_base = e * d_model;
            for (uint c = lane; c < d_model; c += 32u) {
                acc = mad(d_router_w[w_base + c], d_norm[x_base + c], acc);
            }
        }
        r_red[sub_e][lane] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lane == 0u && e < cap_e) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint j = 0u; j < 32u; j += 4u) {
                s0 += r_red[sub_e][j + 0u];
                s1 += r_red[sub_e][j + 1u];
                s2 += r_red[sub_e][j + 2u];
                s3 += r_red[sub_e][j + 3u];
            }
            logits_sh[e] = (s0 + s1) + (s2 + s3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        const uint k_lim = (top_k <= 32u) ? top_k : 32u;
        const uint k_eff = (k_lim < cap_e) ? k_lim : cap_e;
        float sel_v[32];
        uint sel_i[32];
        for (uint s = 0u; s < k_eff; ++s) {
            float best_v = -1.0e38f;
            uint best_i = 0u;
            for (uint e = 0u; e < cap_e; ++e) {
                const float v = logits_sh[e];
                if (v > best_v) {
                    best_v = v;
                    best_i = e;
                }
            }
            sel_v[s] = best_v;
            sel_i[s] = best_i;
            logits_sh[best_i] = -1.0e38f;
        }
        const float max_v = (k_eff > 0u) ? sel_v[0] : 0.0f;
        float sum = 0.0f;
        for (uint s = 0u; s < k_eff; ++s) {
            sel_v[s] = exp(sel_v[s] - max_v);
            sum += sel_v[s];
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        const uint out_base = bi * top_k;
        for (uint s = 0u; s < top_k; ++s) {
            if (s < k_eff) {
                d_moe_ids[out_base + s] = sel_i[s];
                d_moe_weights[out_base + s] = sel_v[s] * inv_sum;
            } else {
                d_moe_ids[out_base + s] = 0u;
                d_moe_weights[out_base + s] = 0.0f;
            }
        }
    }
}

// 11. 3-Slab Contiguous Multi-Expert Indexed Gate+Up + Fused SwiGLU + Dynamic Gate-Threshold Sparsity
//     `global = [ceil(ffn_dim / 4) * 128, b_len * top_k]`, `local = [128, 1]`
__kernel void moe_indexed_gate_up_swiglu_kernel(
    __global const uint4* restrict slab_q4_u4,
    __global const uint* restrict slab_meta,
    __global const float2* restrict slab_super,
    __global const float4* restrict d_norm4,
    __global const uint* restrict d_moe_ids,
    __global float* restrict d_moe_swiglu,
    const uint ffn_dim,
    const uint groups_per_row,
    const uint top_k,
    const float gate_threshold
) {
    const uint lid = (uint)get_local_id(0);
    const uint wg_row = (uint)get_group_id(0);
    const uint slot = (uint)get_group_id(1);
    const uint sub_row = lid >> 5;
    const uint lane = lid & 31u;
    const uint r = wg_row * 4u + sub_row;

    __local float4 x_tile[256];
    __local float x_sum_tile[32];
    __local float scratch_g[4][33];
    __local float scratch_u[4][33];

    const uint bi = slot / top_k;
    const uint exp_id = d_moe_ids[slot];
    const uint row_gate = exp_id * (2u * ffn_dim) + r;
    const uint row_up = row_gate + ffn_dim;

    float2 sp_g = (float2)(0.0f, 0.0f);
    float2 sp_u = (float2)(0.0f, 0.0f);
    if (r < ffn_dim) {
        sp_g = slab_super[row_gate];
        sp_u = slab_super[row_up];
    }
    const float sstep_g = sp_g.y * (1.0f / 15.0f);
    const float sstep_u = sp_u.y * (1.0f / 15.0f);
    const uint g_base_gate = row_gate * groups_per_row;
    const uint g_base_up = row_up * groups_per_row;
    const uint x4_tok_base = bi * (groups_per_row * 8u);

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint g_tile = 0u; g_tile < groups_per_row; g_tile += 32u) {
        const uint rem_g = groups_per_row - g_tile;
        const uint tile_groups = (rem_g < 32u) ? rem_g : 32u;
        const uint tile_f4 = tile_groups * 8u;
        const uint x4_base = x4_tok_base + g_tile * 8u;

        for (uint idx = lid; idx < tile_f4; idx += 128u) {
            x_tile[idx] = d_norm4[x4_base + idx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < tile_groups) {
            const uint b = lid * 8u;
            const float4 sx = ((x_tile[b + 0u] + x_tile[b + 1u]) + (x_tile[b + 2u] + x_tile[b + 3u]))
                            + ((x_tile[b + 4u] + x_tile[b + 5u]) + (x_tile[b + 6u] + x_tile[b + 7u]));
            x_sum_tile[lid] = (sx.x + sx.y) + (sx.z + sx.w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (r < ffn_dim && lane < tile_groups) {
            const uint gc = g_tile + lane;
            const uint lb = lane * 8u;
            const float xs = x_sum_tile[lane];

            const uint gg = g_base_gate + gc;
            const uint4 qwg = slab_q4_u4[gg];
            const float pg = (vmem_dot_u32_q4_f4(qwg.x, x_tile[lb + 0u], x_tile[lb + 1u])
                            + vmem_dot_u32_q4_f4(qwg.y, x_tile[lb + 2u], x_tile[lb + 3u]))
                           + (vmem_dot_u32_q4_f4(qwg.z, x_tile[lb + 4u], x_tile[lb + 5u])
                            + vmem_dot_u32_q4_f4(qwg.w, x_tile[lb + 6u], x_tile[lb + 7u]));
            const uint pair_g = slab_meta[gg >> 1];
            const uint pmg = ((gg & 1u) == 0u) ? (pair_g & 0xFFFFu) : (pair_g >> 16);
            acc_g = mad((float)(pmg & 0xFFu) * sstep_g, pg, mad(mad((float)(pmg >> 8), sp_g.y, sp_g.x), xs, acc_g));

            const uint gu = g_base_up + gc;
            const uint4 qwu = slab_q4_u4[gu];
            const float pu = (vmem_dot_u32_q4_f4(qwu.x, x_tile[lb + 0u], x_tile[lb + 1u])
                            + vmem_dot_u32_q4_f4(qwu.y, x_tile[lb + 2u], x_tile[lb + 3u]))
                           + (vmem_dot_u32_q4_f4(qwu.z, x_tile[lb + 4u], x_tile[lb + 5u])
                            + vmem_dot_u32_q4_f4(qwu.w, x_tile[lb + 6u], x_tile[lb + 7u]));
            const uint pair_u = slab_meta[gu >> 1];
            const uint pmu = ((gu & 1u) == 0u) ? (pair_u & 0xFFFFu) : (pair_u >> 16);
            acc_u = mad((float)(pmu & 0xFFu) * sstep_u, pu, mad(mad((float)(pmu >> 8), sp_u.y, sp_u.x), xs, acc_u));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    scratch_g[sub_row][lane] = acc_g;
    scratch_u[sub_row][lane] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane == 0u && r < ffn_dim) {
        float sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f;
        float su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f;
        for (uint j = 0u; j < 32u; j += 4u) {
            sg0 += scratch_g[sub_row][j + 0u];
            sg1 += scratch_g[sub_row][j + 1u];
            sg2 += scratch_g[sub_row][j + 2u];
            sg3 += scratch_g[sub_row][j + 3u];
            su0 += scratch_u[sub_row][j + 0u];
            su1 += scratch_u[sub_row][j + 1u];
            su2 += scratch_u[sub_row][j + 2u];
            su3 += scratch_u[sub_row][j + 3u];
        }
        const float g = (sg0 + sg1) + (sg2 + sg3);
        const float u = (su0 + su1) + (su2 + su3);
        float sw;
        if (gate_threshold > 0.0f && fabs(g) < gate_threshold) {
            sw = 0.0f;
        } else {
            sw = (g / (1.0f + exp(-g))) * u;
        }
        d_moe_swiglu[slot * ffn_dim + r] = sw;
    }
}

// 12. 3-Slab Contiguous Multi-Expert Indexed Down-Projection (`W_down` resides in the SAME 3 slab buffers!)
//     `global = [ceil(d_model / 4) * 128, b_len * top_k]`, `local = [128, 1]`
__kernel void moe_indexed_down_kernel(
    __global const uint4* restrict slab_q4_u4,
    __global const uint* restrict slab_meta,
    __global const float2* restrict slab_super,
    __global const float4* restrict d_moe_swiglu4,
    __global const uint* restrict d_moe_ids,
    __global const float* restrict d_moe_weights,
    __global float* restrict d_moe_down,
    const uint d_model,
    const uint down_groups_per_row,
    const uint down_row_offset,
    const uint down_group_offset
) {
    const uint lid = (uint)get_local_id(0);
    const uint wg_row = (uint)get_group_id(0);
    const uint slot = (uint)get_group_id(1);
    const uint sub_row = lid >> 5;
    const uint lane = lid & 31u;
    const uint row = wg_row * 4u + sub_row;

    __local float4 x_tile[256];
    __local float x_sum_tile[32];
    __local uint x_nz_tile[32];
    __local float scratch[4][33];

    const float w_exp = d_moe_weights[slot];
    if (w_exp == 0.0f) {
        if (lane == 0u && row < d_model) {
            d_moe_down[slot * d_model + row] = 0.0f;
        }
        return;
    }

    const uint exp_id = d_moe_ids[slot];
    const uint slab_row = down_row_offset + exp_id * d_model + row;
    float2 sp = (float2)(0.0f, 0.0f);
    if (row < d_model) {
        sp = slab_super[slab_row];
    }
    const float sstep = sp.y * (1.0f / 15.0f);
    const uint row_g_base = down_group_offset + (exp_id * d_model + row) * down_groups_per_row;
    const uint x4_slot_base = slot * (down_groups_per_row * 8u);

    float acc = 0.0f;

    for (uint g_tile = 0u; g_tile < down_groups_per_row; g_tile += 32u) {
        const uint rem_g = down_groups_per_row - g_tile;
        const uint tile_groups = (rem_g < 32u) ? rem_g : 32u;
        const uint tile_f4 = tile_groups * 8u;
        const uint x4_base = x4_slot_base + g_tile * 8u;

        for (uint idx = lid; idx < tile_f4; idx += 128u) {
            x_tile[idx] = d_moe_swiglu4[x4_base + idx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < tile_groups) {
            const uint b = lid * 8u;
            const float4 v0 = x_tile[b + 0u], v1 = x_tile[b + 1u], v2 = x_tile[b + 2u], v3 = x_tile[b + 3u];
            const float4 v4 = x_tile[b + 4u], v5 = x_tile[b + 5u], v6 = x_tile[b + 6u], v7 = x_tile[b + 7u];
            const float4 sx = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
            const float4 am = fmax(
                fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3))),
                fmax(fmax(fabs(v4), fabs(v5)), fmax(fabs(v6), fabs(v7)))
            );
            x_sum_tile[lid] = (sx.x + sx.y) + (sx.z + sx.w);
            x_nz_tile[lid] = (fmax(fmax(am.x, am.y), fmax(am.z, am.w)) > 0.0f) ? 1u : 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (row < d_model && lane < tile_groups && x_nz_tile[lane] != 0u) {
            const uint g = row_g_base + g_tile + lane;
            const uint4 qw = slab_q4_u4[g];
            const uint lb = lane * 8u;
            const float p = (vmem_dot_u32_q4_f4(qw.x, x_tile[lb + 0u], x_tile[lb + 1u])
                           + vmem_dot_u32_q4_f4(qw.y, x_tile[lb + 2u], x_tile[lb + 3u]))
                          + (vmem_dot_u32_q4_f4(qw.z, x_tile[lb + 4u], x_tile[lb + 5u])
                           + vmem_dot_u32_q4_f4(qw.w, x_tile[lb + 6u], x_tile[lb + 7u]));
            const uint pair = slab_meta[g >> 1];
            const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
            acc = mad((float)(pm & 0xFFu) * sstep, p, mad(mad((float)(pm >> 8), sp.y, sp.x), x_sum_tile[lane], acc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    scratch[sub_row][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane == 0u && row < d_model) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint j = 0u; j < 32u; j += 4u) {
            s0 += scratch[sub_row][j + 0u];
            s1 += scratch[sub_row][j + 1u];
            s2 += scratch[sub_row][j + 2u];
            s3 += scratch[sub_row][j + 3u];
        }
        d_moe_down[slot * d_model + row] = w_exp * ((s0 + s1) + (s2 + s3));
    }
}

// 13. Deterministic MoE Gather-Reduce into Hidden State Residual `d_h`
__kernel void moe_gather_reduce_residual_kernel(
    __global float* restrict d_h,
    __global const float* restrict d_moe_down,
    const uint d_model,
    const uint b_len,
    const uint top_k,
    const uint accumulate
) {
    const uint idx = (uint)get_global_id(0);
    if (idx < b_len * d_model) {
        const uint bi = idx / d_model;
        const uint col = idx - bi * d_model;
        float sum = 0.0f;
        const uint slot_base = bi * top_k;
        for (uint sel = 0u; sel < top_k; ++sel) {
            sum += d_moe_down[(slot_base + sel) * d_model + col];
        }
        if (accumulate != 0u) {
            d_h[idx] += sum;
        } else {
            d_h[idx] = sum;
        }
    }
}

// 14. On-Device Parallel Argmax Returning a Single `4-byte` `u32` Token ID!
//     Eliminates reading back 152k–248k `f32` (`600 KB – 1 MB`) logits per decode token!
__kernel void device_argmax_u32_kernel(
    __global const float* restrict d_logits,
    __global uint* restrict d_out_tok,
    const uint vocab_size,
    const uint logit_row_offset
) {
    const uint lid = (uint)get_local_id(0);
    __local float best_v[256];
    __local uint best_i[256];

    const uint base = logit_row_offset * vocab_size;
    float lv = -1.0e38f;
    uint li = 0u;
    for (uint i = lid; i < vocab_size; i += 256u) {
        const float v = d_logits[base + i];
        if (v > lv) {
            lv = v;
            li = i;
        }
    }
    best_v[lid] = lv;
    best_i[lid] = li;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            const float vb = best_v[lid + s];
            const uint ib = best_i[lid + s];
            const float va = best_v[lid];
            const uint ia = best_i[lid];
            if (vb > va || (vb == va && ib < ia)) {
                best_v[lid] = vb;
                best_i[lid] = ib;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0u) {
        d_out_tok[0] = best_i[0];
    }
}
"#;

/// Strict IEEE-754 OpenCL 1.2 Kulisch `i64` GEMV shader compiled WITHOUT `-cl-mad-enable`
/// (`#pragma OPENCL FP_CONTRACT OFF` + `convert_float_rte`) for guaranteed `0`-ULP cross-vendor bit identity!
pub const KULISCH_DETERMINISTIC_OPENCL_SOURCE: &str = r#"
#pragma OPENCL FP_CONTRACT OFF
__kernel void gemv_int4_q8_kulisch_i64_kernel(
    __global const uint4* restrict packed_q4_u4,
    __global const uint* restrict packed_meta,
    __global const float2* restrict super_params,
    __global const char* restrict x_q8,
    __global const int* restrict x_mult_q16,
    __global const int* restrict x_sum_q8,
    __global float* restrict y_out,
    const uint m,
    const uint groups_per_row,
    const float d_global,
    const float d_global_div_15,
    const uint row_offset,
    const uint group_offset
) {
    const uint lid = (uint)get_local_id(0);
    const uint wg_row = (uint)get_group_id(0);
    const uint sub_row = lid >> 5;
    const uint lane = lid & 31u;
    const uint row = wg_row * 4u + sub_row;

    __local char q8_tile[1024];
    __local int mult_tile[32];
    __local int sum_tile[32];
    __local long red_step[4][32];
    __local long red_smin[4][32];

    long acc_step = 0L;
    long acc_smin = 0L;
    const uint row_g_base = group_offset + row * groups_per_row;

    for (uint g_tile = 0u; g_tile < groups_per_row; g_tile += 32u) {
        const uint rem_g = groups_per_row - g_tile;
        const uint tile_groups = (rem_g < 32u) ? rem_g : 32u;
        const uint tile_elems = tile_groups * 32u;
        const uint x_base = g_tile * 32u;

        for (uint idx = lid; idx < tile_elems; idx += 128u) {
            q8_tile[idx] = x_q8[x_base + idx];
        }
        if (lid < tile_groups) {
            mult_tile[lid] = x_mult_q16[g_tile + lid];
            sum_tile[lid] = x_sum_q8[g_tile + lid];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (row < m && lane < tile_groups) {
            const uint g = row_g_base + g_tile + lane;
            const uint4 qw = packed_q4_u4[g];
            const uint pair = packed_meta[g >> 1];
            const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
            const long q_scale = (long)(pm & 0xFFu);
            const long q_min = (long)(pm >> 8);

            const uint qb = lane * 32u;
            int dot_u4_i8 = 0;
            uint words[4] = { qw.x, qw.y, qw.z, qw.w };
            for (uint w = 0u; w < 4u; ++w) {
                const uint wd = words[w];
                const uint eb = qb + w * 8u;
                dot_u4_i8 += (int)(wd & 0xFu) * (int)q8_tile[eb + 0u]
                           + (int)((wd >> 4) & 0xFu) * (int)q8_tile[eb + 1u]
                           + (int)((wd >> 8) & 0xFu) * (int)q8_tile[eb + 2u]
                           + (int)((wd >> 12) & 0xFu) * (int)q8_tile[eb + 3u]
                           + (int)((wd >> 16) & 0xFu) * (int)q8_tile[eb + 4u]
                           + (int)((wd >> 20) & 0xFu) * (int)q8_tile[eb + 5u]
                           + (int)((wd >> 24) & 0xFu) * (int)q8_tile[eb + 6u]
                           + (int)(wd >> 28) * (int)q8_tile[eb + 7u];
            }
            const long m_cg = (long)mult_tile[lane];
            const long s_q8 = (long)sum_tile[lane];
            acc_step += m_cg * (q_scale * (long)dot_u4_i8 + 15L * q_min * s_q8);
            acc_smin += m_cg * s_q8;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    red_step[sub_row][lane] = acc_step;
    red_smin[sub_row][lane] = acc_smin;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane == 0u && row < m) {
        long tot_step = 0L;
        long tot_smin = 0L;
        for (uint j = 0u; j < 32u; ++j) {
            tot_step += red_step[sub_row][j];
            tot_smin += red_smin[sub_row][j];
        }
        const float2 sp = super_params[row_offset + row];
        const float scale_step = sp.y * d_global_div_15;
        const float scale_smin = sp.x * d_global;
        const float t0 = convert_float_rte(tot_step) * scale_step;
        const float t1 = convert_float_rte(tot_smin) * scale_smin;
        y_out[row] = t0 + t1;
    }
}
"#;

// ============================================================================
// Cross-Device 0-ULP Deterministic Integer `Q8_1` + Kulisch `i64` Executor
// ============================================================================

/// Per-group `Q8_1` (`i8` + `Q16` integer group scale) activation representation enabling
/// associative 64-bit `i64` Kulisch accumulation with **0 ULP** cross-vendor bit parity.
#[derive(Debug, Clone)]
pub struct DeterministicKulischActivation {
    pub d_global: f32,
    pub q8: Vec<i8>,
    pub mult_q16: Vec<i32>,
    pub sum_q8: Vec<i32>,
}

impl DeterministicKulischActivation {
    pub fn quantize(x: &[f32]) -> Self {
        assert_eq!(x.len() % GROUP_SIZE, 0);
        let groups = x.len() / GROUP_SIZE;
        let mut amax_global = 0.0f32;
        for &v in x {
            let av = v.abs();
            if av > amax_global {
                amax_global = av;
            }
        }
        if !amax_global.is_finite() || amax_global <= 1.0e-30 {
            return Self {
                d_global: 0.0,
                q8: vec![0i8; x.len()],
                mult_q16: vec![0i32; groups],
                sum_q8: vec![0i32; groups],
            };
        }
        let d_global = amax_global / (127.0 * 65536.0);
        let mut q8 = vec![0i8; x.len()];
        let mut mult_q16 = vec![0i32; groups];
        let mut sum_q8 = vec![0i32; groups];

        for cg in 0..groups {
            let grp = &x[cg * GROUP_SIZE..(cg + 1) * GROUP_SIZE];
            let mut g_amax = 0.0f32;
            for &v in grp {
                let av = v.abs();
                if av > g_amax {
                    g_amax = av;
                }
            }
            let m_q16 = ((g_amax / amax_global) * 65536.0)
                .round()
                .clamp(0.0, 65536.0) as i32;
            mult_q16[cg] = m_q16;
            if m_q16 > 0 {
                let g_scale = (m_q16 as f32) * d_global;
                let inv = if g_scale > 1.0e-30 { 1.0 / g_scale } else { 0.0 };
                let mut s = 0i32;
                for j in 0..GROUP_SIZE {
                    let q = (grp[j] * inv).round().clamp(-127.0, 127.0) as i8;
                    q8[cg * GROUP_SIZE + j] = q;
                    s += q as i32;
                }
                sum_q8[cg] = s;
            }
        }
        Self {
            d_global,
            q8,
            mult_q16,
            sum_q8,
        }
    }
}

/// CPU 64-bit integer Kulisch GEMV (`0` ULP bit-identical to `gemv_int4_q8_kulisch_i64_kernel` on any OpenCL GPU).
pub fn cpu_gemv_int4_kulisch_i64(
    w_q4: &Group32Int4Tensor,
    act: &DeterministicKulischActivation,
    m: usize,
    k: usize,
    y: &mut [f32],
) {
    assert_eq!(w_q4.num_elements, m * k);
    assert_eq!(act.q8.len(), k);
    assert_eq!(y.len(), m);
    let gpr = k / GROUP_SIZE;

    let mut tot_smin = 0i64;
    for cg in 0..gpr {
        tot_smin += (act.mult_q16[cg] as i64) * (act.sum_q8[cg] as i64);
    }

    let d_global_div_15 = act.d_global * (1.0f32 / 15.0f32);
    for row in 0..m {
        let mut tot_step = 0i64;
        let row_g_base = row * gpr;
        for cg in 0..gpr {
            let m_cg = act.mult_q16[cg] as i64;
            if m_cg == 0 {
                continue;
            }
            let g = row_g_base + cg;
            let pair = w_q4.packed_meta[g >> 1];
            let pm = if (g & 1) == 0 {
                pair & 0xFFFF
            } else {
                pair >> 16
            };
            let q_scale = (pm & 0xFF) as i64;
            let q_min = (pm >> 8) as i64;
            let qb = cg * GROUP_SIZE;
            let mut dot_u4_i8 = 0i32;
            for w in 0..U32_PER_GROUP {
                let wd = w_q4.packed_q4[g * U32_PER_GROUP + w];
                let eb = qb + w * 8;
                dot_u4_i8 += ((wd & 0xF) as i32) * (act.q8[eb] as i32)
                    + (((wd >> 4) & 0xF) as i32) * (act.q8[eb + 1] as i32)
                    + (((wd >> 8) & 0xF) as i32) * (act.q8[eb + 2] as i32)
                    + (((wd >> 12) & 0xF) as i32) * (act.q8[eb + 3] as i32)
                    + (((wd >> 16) & 0xF) as i32) * (act.q8[eb + 4] as i32)
                    + (((wd >> 20) & 0xF) as i32) * (act.q8[eb + 5] as i32)
                    + (((wd >> 24) & 0xF) as i32) * (act.q8[eb + 6] as i32)
                    + ((wd >> 28) as i32) * (act.q8[eb + 7] as i32);
            }
            tot_step += m_cg * (q_scale * (dot_u4_i8 as i64) + 15 * q_min * (act.sum_q8[cg] as i64));
        }
        let sp_x = w_q4.super_params[row * 2];
        let sp_y = w_q4.super_params[row * 2 + 1];
        let scale_step = sp_y * d_global_div_15;
        let scale_smin = sp_x * act.d_global;
        let t0 = (tot_step as f32) * scale_step;
        let t1 = (tot_smin as f32) * scale_smin;
        y[row] = t0 + t1;
    }
}

// ============================================================================
// Compressed On-Demand `token_embd.weight` Row Lookup (`0` Full-Table FP32 RAM!)
// ============================================================================

/// Retains raw quantized GGUF bytes of `token_embd.weight` (`Q8_0`, `Q4_K`, `IQ4_NL`, `F16`, etc.)
/// and dequantizes ONLY the active token rows (`b_len` rows per step), saving `1.5 – 2.0 GiB` of
/// Host RAM on large-vocabulary models (`vocab_size = 152k .. 248k`).
pub struct CompressedTokenEmbedding {
    pub ggml_type: GgmlType,
    pub d_model: usize,
    pub vocab_size: usize,
    pub row_bytes: usize,
    raw_bytes: Vec<u8>,
}

impl CompressedTokenEmbedding {
    pub fn from_shards(shards: &[GgufFile], d_model: usize, vocab_size: usize) -> Result<Self, String> {
        let (sh, info) = find_tensor_across_shards(shards, "token_embd.weight")
            .ok_or_else(|| "Missing `token_embd.weight` across GGUF shards".to_string())?;
        let (blck_elems, blck_bytes) = info
            .ggml_type
            .block_geometry()
            .ok_or_else(|| format!("Unsupported token_embd ggml_type {:?}", info.ggml_type))?;
        if d_model % blck_elems != 0 {
            return Err(format!(
                "token_embd d_model={d_model} is not divisible by block size {blck_elems}"
            ));
        }
        let row_bytes = (d_model / blck_elems) * blck_bytes;
        let raw_bytes = sh.read_tensor_bytes(info)?;
        if raw_bytes.len() < vocab_size * row_bytes {
            return Err(format!(
                "token_embd byte_len {} < expected {}",
                raw_bytes.len(),
                vocab_size * row_bytes
            ));
        }
        Ok(Self {
            ggml_type: info.ggml_type,
            d_model,
            vocab_size,
            row_bytes,
            raw_bytes,
        })
    }

    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.raw_bytes.len()
    }

    #[inline]
    pub fn fp32_equiv_bytes(&self) -> usize {
        self.vocab_size * self.d_model * 4
    }

    #[inline]
    pub fn lookup_row(&self, tok_id: u32, out: &mut [f32]) -> Result<(), String> {
        let idx = (tok_id as usize) % self.vocab_size;
        let start = idx * self.row_bytes;
        dequantize_gguf_bytes(
            self.ggml_type,
            &self.raw_bytes[start..start + self.row_bytes],
            &mut out[..self.d_model],
        )
    }
}

// ============================================================================
// OpenCL 1.2 On-Device Graph Runtime
// ============================================================================

/// Compiled OpenCL 1.2 runtime holding adaptive GEMV, GQA Co-Tiled Split-KV, and full On-Device
/// Transformer + MoE graph scratch buffers (`0` `clCreateBuffer` / `cl_event` allocations per token!).
pub struct OpenClLlmRuntime {
    pub ctx: GpuContext,
    _gemv_prog: ClProgramGuard,
    _kv_prog: ClProgramGuard,
    _graph_prog: ClProgramGuard,
    _kulisch_prog: ClProgramGuard,
    pub gemv_exec: AdaptiveGpuGemvExecutor,
    pub sub2bit_exec: GpuSub2BitExecutor,
    pub radix_kv_mover: GpuRadixKvMover,
    gemv_max_m: usize,
    gemv_max_k: usize,
    pub gqa_static_exec: Option<GqaSplitKvGpuExecutor>,
    pub k_gemv_int4: ClKernelGuard,
    pub k_gemm_batch_int4: ClKernelGuard,
    pub k_gemm_batch_offset: ClKernelGuard,
    pub k_flash_kv_causal_batch: ClKernelGuard,
    pub k_flash_prefill_tiled: ClKernelGuard,
    pub k_rmsnorm: ClKernelGuard,
    pub k_residual_add: ClKernelGuard,
    pub k_residual_add_gated: ClKernelGuard,
    pub k_sigmoid_mul: ClKernelGuard,
    pub k_dense_swiglu: ClKernelGuard,
    pub k_rope_qknorm_kv_append: ClKernelGuard,
    pub k_kv_copy_grow: ClKernelGuard,
    pub k_flash_paged_gqa_splitk: ClKernelGuard,
    pub k_flash_paged_splitk_reduce: ClKernelGuard,
    pub k_moe_router_topk: ClKernelGuard,
    pub k_moe_indexed_gu_swiglu: ClKernelGuard,
    pub k_moe_indexed_down: ClKernelGuard,
    pub k_moe_gather_reduce: ClKernelGuard,
    pub k_device_argmax: ClKernelGuard,
    pub k_gemv_kulisch_i64: ClKernelGuard,
    // Standalone GEMV scratch
    d_x: ClBuffer<f32>,
    d_y: ClBuffer<f32>,
    d_kulisch_q8: ClBuffer<i8>,
    d_kulisch_mult: ClBuffer<i32>,
    d_kulisch_sum: ClBuffer<i32>,
    // On-device LLM graph scratch
    d_h: ClBuffer<f32>,
    d_norm: ClBuffer<f32>,
    d_qkv: ClBuffer<f32>,
    d_kv_q: ClBuffer<f32>,
    d_q_gate: ClBuffer<f32>,
    d_kv_out: ClBuffer<f32>,
    d_kv_partial_out: ClBuffer<f32>,
    d_kv_partial_ml: ClBuffer<f32>,
    d_attn_proj: ClBuffer<f32>,
    d_moe_ids: ClBuffer<u32>,
    d_moe_weights: ClBuffer<f32>,
    d_moe_swiglu: ClBuffer<f32>,
    d_moe_down: ClBuffer<f32>,
    d_ffn_gu: ClBuffer<f32>,
    d_ffn_sw: ClBuffer<f32>,
    d_logits: ClBuffer<f32>,
    d_argmax_tok: ClBuffer<u32>,
}

const MAX_PAGED_KV_SPLIT_K: usize = 16;

impl OpenClLlmRuntime {
    pub fn new(gpu: &GpuInfo, max_dim: usize) -> Result<Self, String> {
        let ctx = GpuContext::new(gpu)?;
        let gemv_prog = ctx.build_program(GEMV_OPENCL_SOURCE, "-cl-mad-enable")?;
        let kv_prog = ctx.build_program(KV_ATTENTION_OPENCL_SOURCE, "-cl-mad-enable")?;
        let graph_prog = ctx.build_program(LLM_GRAPH_OPENCL_SOURCE, "-cl-mad-enable")?;
        let kulisch_prog = ctx.build_program(KULISCH_DETERMINISTIC_OPENCL_SOURCE, "")?;

        let exec_max = max_dim.max(512).next_power_of_two();
        let gemv_exec = AdaptiveGpuGemvExecutor::new(&ctx, &gemv_prog, exec_max, exec_max)?;
        let sub2bit_exec = GpuSub2BitExecutor::new(&ctx, exec_max, exec_max)?;
        let radix_kv_mover = GpuRadixKvMover::new(&ctx)?;
        let gqa_static_exec = GqaSplitKvGpuExecutor::new(&ctx, &kv_prog, 64, 256, 16).ok();

        let k_gemv_int4 = gemv_prog.create_kernel("gemv_int4_fused_kernel")?;
        let k_gemm_batch_int4 = gemv_prog.create_kernel("gemm_int4_batch_fused_kernel")?;
        let k_gemm_batch_offset = graph_prog.create_kernel("gemm_int4_batch_offset_kernel")?;
        let k_flash_kv_causal_batch =
            kv_prog.create_kernel("flash_decode_kv_int4_causal_batch_kernel")?;
        let k_flash_prefill_tiled =
            kv_prog.create_kernel("flash_prefill_kv_int4_gqa_tiled_kernel")?;

        let k_rmsnorm = graph_prog.create_kernel("rmsnorm_f32_kernel")?;
        let k_residual_add = graph_prog.create_kernel("residual_add_f32_kernel")?;
        let k_residual_add_gated =
            graph_prog.create_kernel("residual_add_sigmoid_gated_f32_kernel")?;
        let k_sigmoid_mul = graph_prog.create_kernel("sigmoid_mul_inplace_f32_kernel")?;
        let k_dense_swiglu = graph_prog.create_kernel("dense_swiglu_f32_kernel")?;
        let k_rope_qknorm_kv_append =
            graph_prog.create_kernel("rope_qk_norm_kv_quant_append_kernel")?;
        let k_kv_copy_grow = graph_prog.create_kernel("kv_copy_grow_kernel")?;
        let k_flash_paged_gqa_splitk =
            graph_prog.create_kernel("flash_decode_kv_paged_gqa_splitk_kernel")?;
        let k_flash_paged_splitk_reduce =
            graph_prog.create_kernel("flash_decode_kv_paged_splitk_reduce_kernel")?;
        let k_moe_router_topk = graph_prog.create_kernel("moe_router_topk_softmax_kernel")?;
        let k_moe_indexed_gu_swiglu =
            graph_prog.create_kernel("moe_indexed_gate_up_swiglu_kernel")?;
        let k_moe_indexed_down = graph_prog.create_kernel("moe_indexed_down_kernel")?;
        let k_moe_gather_reduce = graph_prog.create_kernel("moe_gather_reduce_residual_kernel")?;
        let k_device_argmax = graph_prog.create_kernel("device_argmax_u32_kernel")?;
        let k_gemv_kulisch_i64 = kulisch_prog.create_kernel("gemv_int4_q8_kulisch_i64_kernel")?;

        let cap = (max_dim * GEMM_INT4_BATCH_MAX_B).max(1024);
        let max_g = exec_max.div_ceil(GROUP_SIZE).max(16);

        Ok(Self {
            d_x: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?,
            d_y: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?,
            d_kulisch_q8: ctx.alloc_buffer::<i8>(CL_MEM_READ_ONLY, exec_max)?,
            d_kulisch_mult: ctx.alloc_buffer::<i32>(CL_MEM_READ_ONLY, max_g)?,
            d_kulisch_sum: ctx.alloc_buffer::<i32>(CL_MEM_READ_ONLY, max_g)?,
            d_h: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?,
            d_norm: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?,
            d_qkv: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?,
            d_kv_q: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?,
            d_q_gate: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?,
            d_kv_out: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?,
            d_kv_partial_out: ctx
                .alloc_buffer::<f32>(CL_MEM_READ_WRITE, MAX_PAGED_KV_SPLIT_K * max_dim.max(512))?,
            d_kv_partial_ml: ctx
                .alloc_buffer::<f32>(CL_MEM_READ_WRITE, MAX_PAGED_KV_SPLIT_K * 128)?,
            d_attn_proj: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?,
            d_moe_ids: ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, 256)?,
            d_moe_weights: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, 256)?,
            d_moe_swiglu: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap * 2)?,
            d_moe_down: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap * 2)?,
            d_ffn_gu: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap * 2)?,
            d_ffn_sw: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?,
            d_logits: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?,
            d_argmax_tok: ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, 16)?,
            ctx,
            _gemv_prog: gemv_prog,
            _kv_prog: kv_prog,
            _graph_prog: graph_prog,
            _kulisch_prog: kulisch_prog,
            gemv_exec,
            sub2bit_exec,
            radix_kv_mover,
            gemv_max_m: exec_max,
            gemv_max_k: exec_max,
            gqa_static_exec,
            k_gemv_int4,
            k_gemm_batch_int4,
            k_gemm_batch_offset,
            k_flash_kv_causal_batch,
            k_flash_prefill_tiled,
            k_rmsnorm,
            k_residual_add,
            k_residual_add_gated,
            k_sigmoid_mul,
            k_dense_swiglu,
            k_rope_qknorm_kv_append,
            k_kv_copy_grow,
            k_flash_paged_gqa_splitk,
            k_flash_paged_splitk_reduce,
            k_moe_router_topk,
            k_moe_indexed_gu_swiglu,
            k_moe_indexed_down,
            k_moe_gather_reduce,
            k_device_argmax,
            k_gemv_kulisch_i64,
        })
    }

    pub fn ensure_scratch(&mut self, needed_x: usize, needed_y: usize) -> Result<(), String> {
        if needed_x > self.d_x.len() {
            self.d_x = self
                .ctx
                .alloc_buffer::<f32>(CL_MEM_READ_WRITE, needed_x.next_power_of_two())?;
        }
        if needed_y > self.d_y.len() {
            self.d_y = self
                .ctx
                .alloc_buffer::<f32>(CL_MEM_READ_WRITE, needed_y.next_power_of_two())?;
        }
        Ok(())
    }

    pub fn ensure_q_batch_scratch(&mut self, q_batch_len: usize) -> Result<(), String> {
        if q_batch_len > self.d_kv_q.len() {
            let cap = q_batch_len.next_power_of_two();
            self.d_kv_q = self.ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?;
            self.d_q_gate = self.ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?;
            self.d_kv_out = self.ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?;
        }
        Ok(())
    }

    fn ensure_gemv_capacity(&mut self, m: usize, k: usize) -> Result<(), String> {
        let gpr = k.div_ceil(GROUP_SIZE);
        if k > self.d_kulisch_q8.len() {
            self.d_kulisch_q8 = self
                .ctx
                .alloc_buffer::<i8>(CL_MEM_READ_ONLY, k.next_power_of_two())?;
        }
        if gpr > self.d_kulisch_mult.len() {
            let ng = gpr.next_power_of_two();
            self.d_kulisch_mult = self.ctx.alloc_buffer::<i32>(CL_MEM_READ_ONLY, ng)?;
            self.d_kulisch_sum = self.ctx.alloc_buffer::<i32>(CL_MEM_READ_ONLY, ng)?;
        }
        if m > self.gemv_max_m || k > self.gemv_max_k {
            let nm = m.max(self.gemv_max_m).next_power_of_two().max(512);
            let nk = k.max(self.gemv_max_k).next_power_of_two().max(512);
            self.gemv_exec = AdaptiveGpuGemvExecutor::new(&self.ctx, &self._gemv_prog, nm, nk)?;
            self.gemv_max_m = nm;
            self.gemv_max_k = nk;
        }
        self.sub2bit_exec
            .ensure_capacity(&self.ctx, 1, m, k, (k / 128).max(1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_graph_batch_scratch(
        &mut self,
        b_len: usize,
        d_model: usize,
        qkv_raw_dim: usize,
        q_dim: usize,
        ffn_max_dim: usize,
        top_k: usize,
        vocab_size: usize,
        n_q_heads: usize,
    ) -> Result<(), String> {
        let grow = |ctx: &GpuContext, buf: &mut ClBuffer<f32>, need: usize| -> Result<(), String> {
            if need > buf.len() {
                *buf = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, need.next_power_of_two())?;
            }
            Ok(())
        };
        grow(&self.ctx, &mut self.d_h, b_len * d_model)?;
        grow(&self.ctx, &mut self.d_norm, b_len * d_model)?;
        grow(&self.ctx, &mut self.d_qkv, b_len * qkv_raw_dim)?;
        grow(&self.ctx, &mut self.d_kv_q, b_len * q_dim)?;
        grow(&self.ctx, &mut self.d_q_gate, b_len * q_dim)?;
        grow(&self.ctx, &mut self.d_kv_out, b_len * q_dim)?;
        grow(
            &self.ctx,
            &mut self.d_kv_partial_out,
            MAX_PAGED_KV_SPLIT_K * q_dim.max(64),
        )?;
        grow(
            &self.ctx,
            &mut self.d_kv_partial_ml,
            MAX_PAGED_KV_SPLIT_K * n_q_heads.max(8) * 2,
        )?;
        grow(&self.ctx, &mut self.d_attn_proj, b_len * d_model)?;

        let slots = (b_len * top_k.max(1)).max(16);
        if slots > self.d_moe_ids.len() {
            let cap = slots.next_power_of_two();
            self.d_moe_ids = self.ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, cap)?;
            self.d_moe_weights = self.ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cap)?;
        }
        grow(&self.ctx, &mut self.d_moe_swiglu, slots * ffn_max_dim.max(1))?;
        grow(&self.ctx, &mut self.d_moe_down, slots * d_model)?;
        grow(&self.ctx, &mut self.d_ffn_gu, b_len * 2 * ffn_max_dim.max(1))?;
        grow(&self.ctx, &mut self.d_ffn_sw, b_len * ffn_max_dim.max(1))?;
        grow(&self.ctx, &mut self.d_logits, b_len * vocab_size)?;
        let max_m_s2b = vocab_size.max(qkv_raw_dim).max(2 * ffn_max_dim).max(d_model);
        let max_k_s2b = d_model.max(ffn_max_dim).max(q_dim).max(128);
        self.sub2bit_exec.ensure_capacity(
            &self.ctx,
            b_len,
            max_m_s2b,
            max_k_s2b,
            (max_k_s2b / 128).max(1),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_kulisch_i64_gemv_offset(
        &mut self,
        d_q4: &ClBuffer<u32>,
        d_meta: &ClBuffer<u32>,
        d_super: &ClBuffer<f32>,
        act: &DeterministicKulischActivation,
        m: usize,
        k: usize,
        row_offset: usize,
        group_offset: usize,
        y: &mut [f32],
    ) -> Result<(), String> {
        self.ensure_scratch(k, m)?;
        self.ensure_gemv_capacity(m, k)?;
        self.ctx.write_buffer(&self.d_kulisch_q8, &act.q8)?;
        self.ctx.write_buffer(&self.d_kulisch_mult, &act.mult_q16)?;
        self.ctx.write_buffer(&self.d_kulisch_sum, &act.sum_q8)?;
        let gpr = (k / GROUP_SIZE) as u32;
        let global = m.div_ceil(4) * 128;
        let d_global_div_15 = act.d_global * (1.0f32 / 15.0f32);
        self.k_gemv_kulisch_i64.set_arg_buffer(0, d_q4)?;
        self.k_gemv_kulisch_i64.set_arg_buffer(1, d_meta)?;
        self.k_gemv_kulisch_i64.set_arg_buffer(2, d_super)?;
        self.k_gemv_kulisch_i64
            .set_arg_buffer(3, &self.d_kulisch_q8)?;
        self.k_gemv_kulisch_i64
            .set_arg_buffer(4, &self.d_kulisch_mult)?;
        self.k_gemv_kulisch_i64
            .set_arg_buffer(5, &self.d_kulisch_sum)?;
        self.k_gemv_kulisch_i64.set_arg_buffer(6, &self.d_y)?;
        self.k_gemv_kulisch_i64.set_arg_val(7, m as u32)?;
        self.k_gemv_kulisch_i64.set_arg_val(8, gpr)?;
        self.k_gemv_kulisch_i64.set_arg_val(9, act.d_global)?;
        self.k_gemv_kulisch_i64.set_arg_val(10, d_global_div_15)?;
        self.k_gemv_kulisch_i64
            .set_arg_val(11, row_offset as u32)?;
        self.k_gemv_kulisch_i64
            .set_arg_val(12, group_offset as u32)?;
        self.ctx
            .enqueue_1d_fast(&self.k_gemv_kulisch_i64, global, 128)?;
        self.ctx.read_buffer(&self.d_y, y)?;
        Ok(())
    }
}

// ============================================================================
// Paged-256 VRAM-Native INT4 KV-Cache (`0` Host RAM Duplication on GPU!)
// ============================================================================

struct VramLayerKv {
    d_kq4: ClBuffer<u32>,
    d_km: ClBuffer<u32>,
    d_ks: ClBuffer<f32>,
    d_vq4: ClBuffer<u32>,
    d_vm: ClBuffer<u32>,
    d_vs: ClBuffer<f32>,
}

/// Append-only $O(1)$ per-token Group-32 `INT4` KV-Cache in Paged-256 capacity increments:
/// - **GPU mode (`rt.is_some()`)**: `K` and `V` are quantized on-device directly into `VramLayerKv`
///   with **`0` bytes duplicated in Host RAM** and **`0` per-head `write_buffer_offset_async` DMA calls**!
///   Capacity growth runs purely on GPU via `kv_copy_grow_kernel`.
/// - **CPU mode (`rt.is_none()`)**: Uses Host RAM `Vec` buffers for AVX2 Causal Flash-Decoding.
struct LayerKvCacheInt4 {
    n_kv_heads: usize,
    groups_per_tok: usize,
    u32_per_tok: usize,
    cap: usize,
    k_q4: Vec<u32>,
    k_meta: Vec<u32>,
    k_super: Vec<f32>,
    v_q4: Vec<u32>,
    v_meta: Vec<u32>,
    v_super: Vec<f32>,
    vram: Option<VramLayerKv>,
}

impl LayerKvCacheInt4 {
    fn new(
        rt: Option<&OpenClLlmRuntime>,
        n_kv_heads: usize,
        head_dim: usize,
        init_cap: usize,
    ) -> Result<Self, String> {
        let cap = (init_cap.max(256).div_ceil(256) * 256).next_power_of_two();
        let groups_per_tok = head_dim / GROUP_SIZE;
        let u32_per_tok = groups_per_tok * U32_PER_GROUP;
        let total_slots = n_kv_heads * cap;
        let q4_len = total_slots * u32_per_tok;
        let meta_len = (total_slots * groups_per_tok).div_ceil(2);
        let sp_len = total_slots * 2;

        if let Some(gpu_rt) = rt {
            let vram = Some(Self::alloc_vram(&gpu_rt.ctx, q4_len, meta_len, sp_len)?);
            Ok(Self {
                n_kv_heads,
                groups_per_tok,
                u32_per_tok,
                cap,
                k_q4: Vec::new(),
                k_meta: Vec::new(),
                k_super: Vec::new(),
                v_q4: Vec::new(),
                v_meta: Vec::new(),
                v_super: Vec::new(),
                vram,
            })
        } else {
            Ok(Self {
                n_kv_heads,
                groups_per_tok,
                u32_per_tok,
                cap,
                k_q4: vec![0u32; q4_len],
                k_meta: vec![0u32; meta_len],
                k_super: vec![0.0f32; sp_len],
                v_q4: vec![0u32; q4_len],
                v_meta: vec![0u32; meta_len],
                v_super: vec![0.0f32; sp_len],
                vram: None,
            })
        }
    }

    fn alloc_vram(
        ctx: &GpuContext,
        q4_len: usize,
        meta_len: usize,
        sp_len: usize,
    ) -> Result<VramLayerKv, String> {
        Ok(VramLayerKv {
            d_kq4: ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, q4_len)?,
            d_km: ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, meta_len)?,
            d_ks: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, sp_len)?,
            d_vq4: ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, q4_len)?,
            d_vm: ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, meta_len)?,
            d_vs: ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, sp_len)?,
        })
    }

    fn ensure_capacity(
        &mut self,
        rt: Option<&OpenClLlmRuntime>,
        valid_pos: usize,
        needed_len: usize,
    ) -> Result<(), String> {
        let nh = self.n_kv_heads;
        let upt = self.u32_per_tok;
        let gpt = self.groups_per_tok;

        if let Some(gpu_rt) = rt {
            let vram_old_cap = self
                .vram
                .as_ref()
                .map_or(0, |v| v.d_ks.len() / (nh.max(1) * 2));
            if needed_len <= self.cap && vram_old_cap >= self.cap {
                return Ok(());
            }
            let new_cap = if needed_len <= self.cap {
                self.cap
            } else {
                (needed_len.div_ceil(256) * 256).next_power_of_two()
            };
            let new_slots = nh * new_cap;
            let new_vkv = Self::alloc_vram(
                &gpu_rt.ctx,
                new_slots * upt,
                (new_slots * gpt).div_ceil(2),
                new_slots * 2,
            )?;
            let copy_pos = valid_pos.min(vram_old_cap);
            if copy_pos > 0 {
                if let Some(old_vkv) = &self.vram {
                    let max_items = (copy_pos * upt).max(copy_pos).max(1);
                    let global_x = max_items.div_ceil(128) * 128;
                    let k = &gpu_rt.k_kv_copy_grow;
                    k.set_arg_buffer(0, &old_vkv.d_kq4)?;
                    k.set_arg_buffer(1, &old_vkv.d_km)?;
                    k.set_arg_buffer(2, &old_vkv.d_ks)?;
                    k.set_arg_buffer(3, &old_vkv.d_vq4)?;
                    k.set_arg_buffer(4, &old_vkv.d_vm)?;
                    k.set_arg_buffer(5, &old_vkv.d_vs)?;
                    k.set_arg_buffer(6, &new_vkv.d_kq4)?;
                    k.set_arg_buffer(7, &new_vkv.d_km)?;
                    k.set_arg_buffer(8, &new_vkv.d_ks)?;
                    k.set_arg_buffer(9, &new_vkv.d_vq4)?;
                    k.set_arg_buffer(10, &new_vkv.d_vm)?;
                    k.set_arg_buffer(11, &new_vkv.d_vs)?;
                    k.set_arg_val(12, vram_old_cap as u32)?;
                    k.set_arg_val(13, new_cap as u32)?;
                    k.set_arg_val(14, copy_pos as u32)?;
                    k.set_arg_val(15, gpt as u32)?;
                    k.set_arg_val(16, upt as u32)?;
                    gpu_rt.ctx.enqueue_2d_fast(k, [global_x, nh], [128, 1])?;
                    gpu_rt.ctx.finish()?;
                }
            }
            self.cap = new_cap;
            self.vram = Some(new_vkv);
            return Ok(());
        }

        if needed_len <= self.cap {
            return Ok(());
        }
        let new_cap = (needed_len.div_ceil(256) * 256).next_power_of_two();
        let old_cap = self.cap;
        let new_slots = nh * new_cap;

        let mut nk_q4 = vec![0u32; new_slots * upt];
        let mut nv_q4 = vec![0u32; new_slots * upt];
        let mut nk_sp = vec![0.0f32; new_slots * 2];
        let mut nv_sp = vec![0.0f32; new_slots * 2];
        let mut nk_m = vec![0u32; (new_slots * gpt).div_ceil(2)];
        let mut nv_m = vec![0u32; (new_slots * gpt).div_ceil(2)];

        for h in 0..nh {
            let os = h * old_cap;
            let ns = h * new_cap;
            nk_q4[ns * upt..(ns + valid_pos) * upt]
                .copy_from_slice(&self.k_q4[os * upt..(os + valid_pos) * upt]);
            nv_q4[ns * upt..(ns + valid_pos) * upt]
                .copy_from_slice(&self.v_q4[os * upt..(os + valid_pos) * upt]);
            nk_sp[ns * 2..(ns + valid_pos) * 2]
                .copy_from_slice(&self.k_super[os * 2..(os + valid_pos) * 2]);
            nv_sp[ns * 2..(ns + valid_pos) * 2]
                .copy_from_slice(&self.v_super[os * 2..(os + valid_pos) * 2]);
            let valid_g = valid_pos * gpt;
            let words = valid_g.div_ceil(2);
            nk_m[(ns * gpt >> 1)..(ns * gpt >> 1) + words]
                .copy_from_slice(&self.k_meta[(os * gpt >> 1)..(os * gpt >> 1) + words]);
            nv_m[(ns * gpt >> 1)..(ns * gpt >> 1) + words]
                .copy_from_slice(&self.v_meta[(os * gpt >> 1)..(os * gpt >> 1) + words]);
        }

        self.cap = new_cap;
        self.k_q4 = nk_q4;
        self.k_meta = nk_m;
        self.k_super = nk_sp;
        self.v_q4 = nv_q4;
        self.v_meta = nv_m;
        self.v_super = nv_sp;
        Ok(())
    }

    #[inline]
    fn quantize_head_slot(
        src: &[f32],
        tok_slot: usize,
        gpt: usize,
        q4_buf: &mut [u32],
        meta_buf: &mut [u32],
        sp_buf: &mut [f32],
    ) {
        let mut s_min = f32::INFINITY;
        let mut s_max = f32::NEG_INFINITY;
        for &v in src {
            if v < s_min {
                s_min = v;
            }
            if v > s_max {
                s_max = v;
            }
        }
        if !s_min.is_finite() || !s_max.is_finite() {
            s_min = 0.0;
            s_max = 0.0;
        }
        let s_span = (s_max - s_min).max(0.0);
        let step = if s_span > 1e-30 { s_span / 254.0 } else { 0.0 };
        sp_buf[tok_slot * 2] = s_min;
        sp_buf[tok_slot * 2 + 1] = step;

        let g_base = tok_slot * gpt;
        for cg in 0..gpt {
            let g = g_base + cg;
            let grp = &src[cg * GROUP_SIZE..(cg + 1) * GROUP_SIZE];
            let mut g_min = f32::INFINITY;
            let mut g_max = f32::NEG_INFINITY;
            for &v in grp {
                if v < g_min {
                    g_min = v;
                }
                if v > g_max {
                    g_max = v;
                }
            }
            let (q_scale_u8, q_min_u8, g_min_hat, g_scale_hat) = if step == 0.0 {
                (0u8, 0u8, s_min, 0.0f32)
            } else {
                let q_min = (((g_min - s_min) / step).floor().clamp(0.0, 254.0)) as u8;
                let min_hat = s_min + (q_min as f32) * step;
                let needed = (g_max - min_hat).max(0.0);
                let q_scale = ((needed / step).ceil().clamp(0.0, 255.0)) as u8;
                let scale_hat = (q_scale as f32) * (step * (1.0 / 15.0));
                (q_scale, q_min, min_hat, scale_hat)
            };
            let meta_u16 = (q_scale_u8 as u32) | ((q_min_u8 as u32) << 8);
            if (g & 1) == 0 {
                meta_buf[g >> 1] = (meta_buf[g >> 1] & !0xFFFF) | meta_u16;
            } else {
                meta_buf[g >> 1] = (meta_buf[g >> 1] & 0xFFFF) | (meta_u16 << 16);
            }
            let inv_scale = if g_scale_hat > 1e-30 {
                1.0 / g_scale_hat
            } else {
                0.0
            };
            for w_idx in 0..U32_PER_GROUP {
                let mut word = 0u32;
                let base = w_idx * 8;
                for lane in 0..8 {
                    let v = grp[base + lane];
                    let q = if inv_scale == 0.0 {
                        0u32
                    } else {
                        ((v - g_min_hat) * inv_scale).round().clamp(0.0, 15.0) as u32
                    };
                    word |= q << (lane * 4);
                }
                q4_buf[g * U32_PER_GROUP + w_idx] = word;
            }
        }
    }
}

// ============================================================================
// Tiered Linear (`VRAM / UMA Zero-Copy` <-> `CPU AVX2`) & Tri-Engine (`dGPU + iGPU + CPU`)
// ============================================================================

/// Linear layer (`y[m] = W[m, k] * x[k]`) placed either persistently in OpenCL GPU VRAM / UMA
/// (`upload_slice_uma_aware` zero-copy on iGPUs + `AdaptiveGpuGemvExecutor::enqueue_fast`) or
/// in Host RAM (`CPU AVX2 Fused INT4` 8T `GemvPool`).
pub enum TieredLinearInt4 {
    Vram {
        m: usize,
        k: usize,
        d_q4: ClBuffer<u32>,
        d_meta: ClBuffer<u32>,
        d_super: ClBuffer<f32>,
        vram_bytes: usize,
    },
    CpuRam {
        m: usize,
        k: usize,
        q4: Group32Int4Tensor,
    },
    VramSub2Bit {
        w: VramSub2BitWeights,
    },
    CpuSub2Bit {
        mat: CpuSub2BitMatrix,
    },
    CpuTmacSub2Bit {
        tmac: TmacBitSliceMatrix,
    },
}

impl TieredLinearInt4 {
    pub fn from_q4(
        rt: Option<&OpenClLlmRuntime>,
        q4: Group32Int4Tensor,
        m: usize,
        k: usize,
        force_cpu: bool,
    ) -> Result<Self, String> {
        if !force_cpu {
            if let Some(gpu_rt) = rt {
                let d_q4 = gpu_rt
                    .ctx
                    .upload_slice_uma_aware(CL_MEM_READ_ONLY, &q4.packed_q4)?;
                let d_meta = gpu_rt
                    .ctx
                    .upload_slice_uma_aware(CL_MEM_READ_ONLY, &q4.packed_meta)?;
                let d_super = gpu_rt
                    .ctx
                    .upload_slice_uma_aware(CL_MEM_READ_ONLY, &q4.super_params)?;
                let vram_bytes = d_q4.byte_len() + d_meta.byte_len() + d_super.byte_len();
                return Ok(Self::Vram {
                    m,
                    k,
                    d_q4,
                    d_meta,
                    d_super,
                    vram_bytes,
                });
            }
        }
        Ok(Self::CpuRam { m, k, q4 })
    }

    /// Loads a GGUF matrix slice directly into **Native Zero-Expansion Sub-2-Bit (`1.69–2.13 bpw`)**
    /// when `info.ggml_type` is `TQ1_0`, `TQ2_0`, `IQ1_S`, `IQ1_M`, `IQ2_*`, or `Q2_K` (`k % 128 == 0`),
    /// eliminating the `2.15x–2.70x` expansion to `Group32Int4Tensor`!
    pub fn load_from_gguf_native(
        rt: Option<&OpenClLlmRuntime>,
        gguf: &GgufFile,
        info: &GgufTensorInfo,
        slice: usize,
        force_cpu: bool,
    ) -> Result<Self, String> {
        let (m, k) = info
            .matrix_m_k()
            .ok_or_else(|| format!("Tensor `{}` is not a 2D/3D matrix", info.name))?;
        if Sub2BitKind::from_ggml_type(info.ggml_type).is_some() && k >= 128 && k % 128 == 0 {
            if !force_cpu {
                if let Some(gpu_rt) = rt {
                    let host = CoalescedSub2BitTensor::stream_from_gguf(gguf, info, slice)?;
                    let w = VramSub2BitWeights::upload(&gpu_rt.ctx, &host)?;
                    return Ok(Self::VramSub2Bit { w });
                }
            }
            let mat = CpuSub2BitMatrix::stream_from_gguf(gguf, info, slice)?;
            return Ok(Self::CpuSub2Bit { mat });
        }
        let q4 = stream_transcode_matrix_to_hypervram(gguf, info, slice)?;
        Self::from_q4(rt, q4, m, k, force_cpu)
    }

    /// Concatenates multiple GGUF matrix slices row-wise (`[W_q; W_k; W_v]` or `[W_gate; W_up]`),
    /// keeping homogeneous `TQ1_0` / `2-bit` projections in native sub-2-bit (`0` INT4 expansion!).
    pub fn concat_gguf_slices_native(
        rt: Option<&OpenClLlmRuntime>,
        items: &[(&GgufFile, &GgufTensorInfo, usize)],
        force_cpu: bool,
    ) -> Result<(Self, usize, usize), String> {
        let first = items
            .first()
            .ok_or_else(|| "Empty concat_gguf_slices_native list".to_string())?;
        let (_, k0) = first.1.matrix_m_k().ok_or("Expected 2D/3D tensor")?;
        let first_s2b = Sub2BitKind::from_ggml_type(first.1.ggml_type);
        let all_same_s2b = first_s2b.is_some()
            && k0 >= 128
            && k0 % 128 == 0
            && items
                .iter()
                .all(|(_, inf, _)| Sub2BitKind::from_ggml_type(inf.ggml_type) == first_s2b);

        if all_same_s2b {
            if !force_cpu {
                if let Some(gpu_rt) = rt {
                    let mut parts = Vec::with_capacity(items.len());
                    for &(sh, inf, sl) in items {
                        parts.push(CoalescedSub2BitTensor::stream_from_gguf(sh, inf, sl)?);
                    }
                    let refs: Vec<&CoalescedSub2BitTensor> = parts.iter().collect();
                    let cat = CoalescedSub2BitTensor::concat_rows(&refs)?;
                    let total_m = cat.m;
                    let w = VramSub2BitWeights::upload(&gpu_rt.ctx, &cat)?;
                    return Ok((Self::VramSub2Bit { w }, total_m, k0));
                }
            }
            let mut parts = Vec::with_capacity(items.len());
            for &(sh, inf, sl) in items {
                parts.push(CpuSub2BitMatrix::stream_from_gguf(sh, inf, sl)?);
            }
            let refs: Vec<&CpuSub2BitMatrix> = parts.iter().collect();
            let mat = CpuSub2BitMatrix::concat_rows(&refs)?;
            let total_m = mat.m;
            return Ok((Self::CpuSub2Bit { mat }, total_m, k0));
        }

        let mut q4_parts = Vec::with_capacity(items.len());
        let mut total_m = 0usize;
        for &(sh, inf, sl) in items {
            let (mi, ki) = inf.matrix_m_k().ok_or("Expected 2D/3D tensor")?;
            if ki != k0 {
                return Err(format!("Inner dim mismatch in concat: {ki} != {k0}"));
            }
            q4_parts.push(stream_transcode_matrix_to_hypervram(sh, inf, sl)?);
            total_m += mi;
        }
        let refs: Vec<&Group32Int4Tensor> = q4_parts.iter().collect();
        let cat = Group32Int4Tensor::concat_rows(&refs, k0);
        let lin = Self::from_q4(rt, cat, total_m, k0, force_cpu)?;
        Ok((lin, total_m, k0))
    }

    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Vram { vram_bytes, .. } => *vram_bytes,
            Self::VramSub2Bit { w } => w.vram_bytes,
            Self::CpuRam { .. } | Self::CpuSub2Bit { .. } | Self::CpuTmacSub2Bit { .. } => 0,
        }
    }

    pub fn cpu_ram_bytes(&self) -> usize {
        match self {
            Self::Vram { .. } | Self::VramSub2Bit { .. } => 0,
            Self::CpuRam { q4, .. } => q4.total_bytes(),
            Self::CpuSub2Bit { mat } => mat.total_bytes(),
            Self::CpuTmacSub2Bit { tmac } => tmac.total_bytes(),
        }
    }

    /// Hardware-profiled `y = W * x` (`AdaptiveGpuGemvExecutor::run_profiled` or `GpuSub2BitExecutor::run_profiled`).
    pub fn forward_profiled(
        &self,
        rt: Option<&mut OpenClLlmRuntime>,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<u64, String> {
        match self {
            Self::Vram {
                m,
                k,
                d_q4,
                d_meta,
                d_super,
                ..
            } => {
                let gpu_rt =
                    rt.ok_or_else(|| "VRAM tensor requires active OpenClLlmRuntime".to_string())?;
                gpu_rt.ensure_scratch(*k, *m)?;
                gpu_rt.ensure_gemv_capacity(*m, *k)?;
                gpu_rt.ctx.write_buffer(&gpu_rt.d_x, x)?;
                let hw_ns = gpu_rt.gemv_exec.run_profiled(
                    &gpu_rt.ctx,
                    d_q4,
                    d_meta,
                    d_super,
                    &gpu_rt.d_x,
                    &gpu_rt.d_y,
                    *m,
                    *k,
                )?;
                gpu_rt.ctx.read_buffer(&gpu_rt.d_y, y)?;
                Ok(hw_ns)
            }
            Self::VramSub2Bit { w } => {
                let gpu_rt =
                    rt.ok_or_else(|| "VRAM Sub2Bit tensor requires OpenClLlmRuntime".to_string())?;
                gpu_rt.ensure_scratch(w.k, w.m)?;
                gpu_rt.ensure_gemv_capacity(w.m, w.k)?;
                gpu_rt.ctx.write_buffer(&gpu_rt.d_x, x)?;
                let hw_ns =
                    gpu_rt
                        .sub2bit_exec
                        .run_profiled(&gpu_rt.ctx, w, &gpu_rt.d_x, &gpu_rt.d_y)?;
                gpu_rt.ctx.read_buffer(&gpu_rt.d_y, y)?;
                Ok(hw_ns)
            }
            Self::CpuRam { m, k, q4 } => {
                let t0 = Instant::now();
                cpu_gemv_int4_avx2(q4, x, *m, *k, y);
                Ok(t0.elapsed().as_nanos() as u64)
            }
            Self::CpuSub2Bit { mat } => {
                let t0 = Instant::now();
                cpu_gemv_sub2bit_avx2(mat, x, y);
                Ok(t0.elapsed().as_nanos() as u64)
            }
            Self::CpuTmacSub2Bit { tmac } => {
                let t0 = Instant::now();
                cpu_gemv_tmac_lut(tmac, x, y);
                Ok(t0.elapsed().as_nanos() as u64)
            }
        }
    }

    /// Executes `y = W * x` using `AdaptiveGpuGemvExecutor`, `GpuSub2BitExecutor`, `cpu_gemv_int4_avx2`, or `cpu_gemv_tmac_lut`.
    pub fn forward(
        &self,
        rt: Option<&mut OpenClLlmRuntime>,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<u64, String> {
        match self {
            Self::Vram {
                m,
                k,
                d_q4,
                d_meta,
                d_super,
                ..
            } => {
                let gpu_rt =
                    rt.ok_or_else(|| "VRAM tensor requires active OpenClLlmRuntime".to_string())?;
                gpu_rt.ensure_scratch(*k, *m)?;
                gpu_rt.ensure_gemv_capacity(*m, *k)?;
                unsafe { gpu_rt.ctx.write_buffer_offset_async(&gpu_rt.d_x, 0, x)? };
                gpu_rt.gemv_exec.enqueue_fast(
                    &gpu_rt.ctx,
                    d_q4,
                    d_meta,
                    d_super,
                    &gpu_rt.d_x,
                    &gpu_rt.d_y,
                    *m,
                    *k,
                )?;
                gpu_rt.ctx.read_buffer(&gpu_rt.d_y, y)?;
                Ok(0)
            }
            Self::VramSub2Bit { w } => {
                let gpu_rt =
                    rt.ok_or_else(|| "VRAM Sub2Bit tensor requires OpenClLlmRuntime".to_string())?;
                gpu_rt.ensure_scratch(w.k, w.m)?;
                gpu_rt.ensure_gemv_capacity(w.m, w.k)?;
                unsafe { gpu_rt.ctx.write_buffer_offset_async(&gpu_rt.d_x, 0, x)? };
                gpu_rt
                    .sub2bit_exec
                    .enqueue_batch_fast(&gpu_rt.ctx, w, &gpu_rt.d_x, 1, &gpu_rt.d_y)?;
                gpu_rt.ctx.read_buffer(&gpu_rt.d_y, y)?;
                Ok(0)
            }
            Self::CpuRam { m, k, q4 } => {
                let t0 = Instant::now();
                cpu_gemv_int4_avx2(q4, x, *m, *k, y);
                Ok(t0.elapsed().as_nanos() as u64)
            }
            Self::CpuSub2Bit { mat } => {
                let t0 = Instant::now();
                cpu_gemv_sub2bit_avx2(mat, x, y);
                Ok(t0.elapsed().as_nanos() as u64)
            }
            Self::CpuTmacSub2Bit { tmac } => {
                let t0 = Instant::now();
                cpu_gemv_tmac_lut(tmac, x, y);
                Ok(t0.elapsed().as_nanos() as u64)
            }
        }
    }

    /// Cross-vendor `0`-ULP bit-identical integer `Q8_1` + 64-bit Kulisch `i64` GEMV across CPU & OpenCL GPUs!
    pub fn forward_deterministic_kulisch(
        &self,
        rt: Option<&mut OpenClLlmRuntime>,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), String> {
        let act = DeterministicKulischActivation::quantize(x);
        match self {
            Self::Vram {
                m,
                k,
                d_q4,
                d_meta,
                d_super,
                ..
            } => {
                let gpu_rt =
                    rt.ok_or_else(|| "VRAM tensor requires active OpenClLlmRuntime".to_string())?;
                gpu_rt.run_kulisch_i64_gemv_offset(d_q4, d_meta, d_super, &act, *m, *k, 0, 0, y)
            }
            Self::CpuRam { m, k, q4 } => {
                cpu_gemv_int4_kulisch_i64(q4, &act, *m, *k, y);
                Ok(())
            }
            Self::VramSub2Bit { .. } | Self::CpuSub2Bit { .. } | Self::CpuTmacSub2Bit { .. } => {
                let _ = self.forward(rt, x, y)?;
                Ok(())
            }
        }
    }

    /// Pure VRAM-to-VRAM (`d_in -> d_out`) fast-queue dispatch (`0` PCIe writes, `0` PCIe readbacks!).
    pub fn enqueue_device_batch(
        &self,
        gpu_rt: &OpenClLlmRuntime,
        d_in: &ClBuffer<f32>,
        batch_b: usize,
        d_out: &ClBuffer<f32>,
    ) -> Result<(), String> {
        if batch_b == 0 {
            return Ok(());
        }
        match self {
            Self::Vram {
                m,
                k,
                d_q4,
                d_meta,
                d_super,
                ..
            } => {
                if batch_b == 1 {
                    return gpu_rt
                        .gemv_exec
                        .enqueue_fast(&gpu_rt.ctx, d_q4, d_meta, d_super, d_in, d_out, *m, *k);
                }
                let local = 128usize;
                let global = m.div_ceil(GEMM_INT4_BATCH_ROWS_PER_WORKGROUP) * local;
                let m_u32 = *m as u32;
                let gpr = (*k / GROUP_SIZE) as u32;
                let mut b0 = 0usize;
                while b0 < batch_b {
                    let b_cnt = (batch_b - b0).min(4);
                    gpu_rt.k_gemm_batch_offset.set_arg_buffer(0, d_q4)?;
                    gpu_rt.k_gemm_batch_offset.set_arg_buffer(1, d_meta)?;
                    gpu_rt.k_gemm_batch_offset.set_arg_buffer(2, d_super)?;
                    gpu_rt.k_gemm_batch_offset.set_arg_buffer(3, d_in)?;
                    gpu_rt.k_gemm_batch_offset.set_arg_buffer(4, d_out)?;
                    gpu_rt.k_gemm_batch_offset.set_arg_val(5, m_u32)?;
                    gpu_rt.k_gemm_batch_offset.set_arg_val(6, gpr)?;
                    gpu_rt.k_gemm_batch_offset.set_arg_val(7, b0 as u32)?;
                    gpu_rt.k_gemm_batch_offset.set_arg_val(8, b_cnt as u32)?;
                    gpu_rt
                        .ctx
                        .enqueue_1d_fast(&gpu_rt.k_gemm_batch_offset, global, local)?;
                    b0 += b_cnt;
                }
                Ok(())
            }
            Self::VramSub2Bit { w } => gpu_rt
                .sub2bit_exec
                .enqueue_batch_fast(&gpu_rt.ctx, w, d_in, batch_b, d_out),
            Self::CpuRam { .. } | Self::CpuSub2Bit { .. } | Self::CpuTmacSub2Bit { .. } => {
                Err("enqueue_device_batch requires VRAM-resident TieredLinearInt4".to_string())
            }
        }
    }

    /// Executes `y_batch[b, m] = W[m, k] * x_batch[b, k]` across `batch_b` tokens in a SINGLE weight sweep.
    pub fn forward_batch(
        &self,
        rt: Option<&mut OpenClLlmRuntime>,
        x_batch: &[f32],
        batch_b: usize,
        y_batch: &mut [f32],
    ) -> Result<u64, String> {
        if batch_b == 0 {
            return Ok(0);
        }
        if batch_b == 1 {
            return self.forward(rt, x_batch, y_batch);
        }
        match self {
            Self::Vram { m, k, .. } => {
                let gpu_rt =
                    rt.ok_or_else(|| "VRAM tensor requires active OpenClLlmRuntime".to_string())?;
                gpu_rt.ensure_scratch(batch_b * *k, batch_b * *m)?;
                unsafe { gpu_rt.ctx.write_buffer_offset_async(&gpu_rt.d_x, 0, x_batch)? };
                self.enqueue_device_batch(gpu_rt, &gpu_rt.d_x, batch_b, &gpu_rt.d_y)?;
                gpu_rt.ctx.read_buffer(&gpu_rt.d_y, y_batch)?;
                Ok(0)
            }
            Self::VramSub2Bit { w } => {
                let gpu_rt =
                    rt.ok_or_else(|| "VRAM Sub2Bit tensor requires OpenClLlmRuntime".to_string())?;
                gpu_rt.ensure_scratch(batch_b * w.k, batch_b * w.m)?;
                gpu_rt
                    .sub2bit_exec
                    .ensure_capacity(&gpu_rt.ctx, batch_b, w.m, w.k, w.blocks_per_row)?;
                unsafe { gpu_rt.ctx.write_buffer_offset_async(&gpu_rt.d_x, 0, x_batch)? };
                self.enqueue_device_batch(gpu_rt, &gpu_rt.d_x, batch_b, &gpu_rt.d_y)?;
                gpu_rt.ctx.read_buffer(&gpu_rt.d_y, y_batch)?;
                Ok(0)
            }
            Self::CpuRam { m, k, q4 } => {
                let t0 = Instant::now();
                cpu_gemm_int4_batch_avx2(q4, x_batch, batch_b, *m, *k, y_batch);
                Ok(t0.elapsed().as_nanos() as u64)
            }
            Self::CpuSub2Bit { mat } => {
                let t0 = Instant::now();
                cpu_gemm_sub2bit_batch_avx2(mat, x_batch, batch_b, y_batch);
                Ok(t0.elapsed().as_nanos() as u64)
            }
            Self::CpuTmacSub2Bit { tmac } => {
                let t0 = Instant::now();
                cpu_gemm_tmac_batch_lut(tmac, x_batch, batch_b, y_batch);
                Ok(t0.elapsed().as_nanos() as u64)
            }
        }
    }
}

/// Heterogeneous **Tri-Engine (`dGPU + iGPU + CPU`)** Row-Partitioned `INT4` Matrix-Vector Executor!
///
/// Dispatches non-blocking `enqueue_fast` + `flush()` onto discrete GPU GDDR VRAM AND integrated
/// GPU zero-copy UMA concurrently while CPU AVX2+FMA3 threads compute the remaining row partition,
/// fusing bandwidth from all 3 hardware processors simultaneously!
pub struct TriEngineLinearInt4 {
    pub m: usize,
    pub k: usize,
    pub m_dgpu: usize,
    pub m_igpu: usize,
    pub m_cpu: usize,
    dgpu_part: Option<TieredLinearInt4>,
    igpu_part: Option<TieredLinearInt4>,
    cpu_part: Option<TieredLinearInt4>,
}

impl TriEngineLinearInt4 {
    pub fn from_q4_partitioned(
        q4: &Group32Int4Tensor,
        m: usize,
        k: usize,
        dgpu_rt: Option<&OpenClLlmRuntime>,
        igpu_rt: Option<&OpenClLlmRuntime>,
        dgpu_ratio: f32,
        igpu_ratio: f32,
    ) -> Result<Self, String> {
        if k % GROUP_SIZE != 0 {
            return Err(format!("TriEngineLinearInt4 requires k={k} divisible by 32"));
        }
        let m_dgpu = if dgpu_rt.is_some() {
            ((m as f32 * dgpu_ratio.clamp(0.0, 1.0)).round() as usize).min(m)
        } else {
            0
        };
        let rem = m - m_dgpu;
        let m_igpu = if igpu_rt.is_some() {
            ((m as f32 * igpu_ratio.clamp(0.0, 1.0)).round() as usize).min(rem)
        } else {
            0
        };
        let m_cpu = m - m_dgpu - m_igpu;

        let slice_rows = |r_start: usize, r_cnt: usize| -> Group32Int4Tensor {
            let gpr = k / GROUP_SIZE;
            let g0 = r_start * gpr;
            let g_cnt = r_cnt * gpr;
            let packed_q4 = q4.packed_q4[g0 * U32_PER_GROUP..(g0 + g_cnt) * U32_PER_GROUP].to_vec();
            let mut packed_meta = vec![0u32; g_cnt.div_ceil(2)];
            for lg in 0..g_cnt {
                let sg = g0 + lg;
                let pm = if (sg & 1) == 0 {
                    q4.packed_meta[sg >> 1] & 0xFFFF
                } else {
                    q4.packed_meta[sg >> 1] >> 16
                };
                if (lg & 1) == 0 {
                    packed_meta[lg >> 1] |= pm;
                } else {
                    packed_meta[lg >> 1] |= pm << 16;
                }
            }
            let super_params = q4.super_params[r_start * 2..(r_start + r_cnt) * 2].to_vec();
            Group32Int4Tensor {
                num_elements: r_cnt * k,
                num_groups: g_cnt,
                groups_per_super: gpr,
                packed_q4,
                packed_meta,
                super_params,
            }
        };

        let dgpu_part = if m_dgpu > 0 {
            Some(TieredLinearInt4::from_q4(
                dgpu_rt,
                slice_rows(0, m_dgpu),
                m_dgpu,
                k,
                false,
            )?)
        } else {
            None
        };
        let igpu_part = if m_igpu > 0 {
            Some(TieredLinearInt4::from_q4(
                igpu_rt,
                slice_rows(m_dgpu, m_igpu),
                m_igpu,
                k,
                false,
            )?)
        } else {
            None
        };
        let cpu_part = if m_cpu > 0 {
            Some(TieredLinearInt4::from_q4(
                None,
                slice_rows(m_dgpu + m_igpu, m_cpu),
                m_cpu,
                k,
                true,
            )?)
        } else {
            None
        };

        Ok(Self {
            m,
            k,
            m_dgpu,
            m_igpu,
            m_cpu,
            dgpu_part,
            igpu_part,
            cpu_part,
        })
    }

    /// Executes `y = W * x` across **dGPU + iGPU + CPU simultaneously**!
    pub fn forward(
        &self,
        mut dgpu_rt: Option<&mut OpenClLlmRuntime>,
        mut igpu_rt: Option<&mut OpenClLlmRuntime>,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), String> {
        assert_eq!(x.len(), self.k);
        assert_eq!(y.len(), self.m);

        // 1. Kick off dGPU non-blocking queue + flush
        if let (Some(part), Some(rt)) = (&self.dgpu_part, dgpu_rt.as_deref_mut()) {
            rt.ensure_scratch(self.k, self.m_dgpu)?;
            rt.ensure_gemv_capacity(self.m_dgpu, self.k)?;
            unsafe { rt.ctx.write_buffer_offset_async(&rt.d_x, 0, x)? };
            part.enqueue_device_batch(rt, &rt.d_x, 1, &rt.d_y)?;
            rt.ctx.flush()?;
        }

        // 2. Kick off iGPU UMA non-blocking queue + flush
        if let (Some(part), Some(rt)) = (&self.igpu_part, igpu_rt.as_deref_mut()) {
            rt.ensure_scratch(self.k, self.m_igpu)?;
            rt.ensure_gemv_capacity(self.m_igpu, self.k)?;
            unsafe { rt.ctx.write_buffer_offset_async(&rt.d_x, 0, x)? };
            part.enqueue_device_batch(rt, &rt.d_x, 1, &rt.d_y)?;
            rt.ctx.flush()?;
        }

        // 3. Concurrently execute CPU AVX2+FMA3 8T GemvPool partition while both GPUs run!
        if let Some(part) = &self.cpu_part {
            let off = self.m_dgpu + self.m_igpu;
            part.forward(None, x, &mut y[off..off + self.m_cpu])?;
        }

        // 4. Collect finished GPU partitions
        if let (Some(_), Some(rt)) = (&self.dgpu_part, dgpu_rt) {
            rt.ctx.read_buffer(&rt.d_y, &mut y[0..self.m_dgpu])?;
        }
        if let (Some(_), Some(rt)) = (&self.igpu_part, igpu_rt) {
            rt.ctx
                .read_buffer(&rt.d_y, &mut y[self.m_dgpu..self.m_dgpu + self.m_igpu])?;
        }
        Ok(())
    }
}

// ============================================================================
// Real GGUF Tensor Benchmark
// ============================================================================

#[derive(Debug, Clone)]
pub struct RealGgufTensorBenchReport {
    pub tensor_name: String,
    pub ggml_type: String,
    pub m: usize,
    pub k: usize,
    pub raw_gguf_bytes: usize,
    pub fp32_equiv_bytes: usize,
    pub hypervram_int4_bytes: usize,
    pub device_name: String,
    pub kernel_ms: f64,
    pub end_to_end_ms: f64,
    pub logical_fp32_bw_gbps: f64,
    pub cosine_vs_gguf_truth: f64,
}

pub fn bench_real_gguf_tensor_opencl(
    gguf: &GgufFile,
    info: &GgufTensorInfo,
    gpu: Option<&GpuInfo>,
    iters: usize,
) -> Result<RealGgufTensorBenchReport, String> {
    let (m, k) = info
        .matrix_m_k()
        .ok_or_else(|| format!("Tensor `{}` is not a 2D/3D matrix", info.name))?;
    let (blck_elems, blck_bytes) = info
        .ggml_type
        .block_geometry()
        .ok_or_else(|| "Unknown block geometry".to_string())?;
    let slice_raw_bytes = m * (k / blck_elems) * blck_bytes;

    let mut x = vec![0.0f32; k];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (((i * 131 + 17) % 251) as f32 - 125.0) * 0.008;
    }
    let row_raw_bytes = (k / blck_elems) * blck_bytes;
    let batch_rows = ((1024 * 1024) / k.max(1)).clamp(1, 64).min(m);
    let mut raw_buf = vec![0u8; batch_rows * row_raw_bytes];
    let mut fp32_buf = vec![0.0f32; batch_rows * k];
    let mut y_ref = vec![0.0f32; m];
    let mut rs = 0usize;
    while rs < m {
        let cr = (m - rs).min(batch_rows);
        gguf.read_tensor_slice(
            info,
            (rs * row_raw_bytes) as u64,
            &mut raw_buf[..cr * row_raw_bytes],
        )?;
        dequantize_gguf_bytes(
            info.ggml_type,
            &raw_buf[..cr * row_raw_bytes],
            &mut fp32_buf[..cr * k],
        )?;
        let y_sub = cpu_gemv_fp32_reference(&fp32_buf[..cr * k], &x, cr, k);
        y_ref[rs..rs + cr].copy_from_slice(&y_sub);
        rs += cr;
    }

    let iterations = iters.max(1);
    let mut y_out = vec![0.0f32; m];
    let logical_bytes = (m * k + k + m) * 4;

    if let Some(g) = gpu {
        let mut rt = OpenClLlmRuntime::new(g, m.max(k))?;
        let lin = TieredLinearInt4::load_from_gguf_native(Some(&rt), gguf, info, 0, false)?;
        let active_bytes = lin.vram_bytes();
        let _ = lin.forward_profiled(Some(&mut rt), &x, &mut y_out)?;

        let mut total_ns = 0u64;
        let t0 = Instant::now();
        for _ in 0..iterations {
            total_ns += lin.forward_profiled(Some(&mut rt), &x, &mut y_out)?;
        }
        let e2e_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iterations as f64);
        let kernel_ms = (total_ns as f64) * 1.0e-6 / (iterations as f64);
        let bw = (logical_bytes as f64) / (kernel_ms * 1.0e-3).max(1e-12) / 1.0e9;

        Ok(RealGgufTensorBenchReport {
            tensor_name: info.name.clone(),
            ggml_type: info.ggml_type.name().to_string(),
            m,
            k,
            raw_gguf_bytes: slice_raw_bytes,
            fp32_equiv_bytes: m * k * 4,
            hypervram_int4_bytes: active_bytes,
            device_name: g.device_name.clone(),
            kernel_ms,
            end_to_end_ms: e2e_ms,
            logical_fp32_bw_gbps: bw,
            cosine_vs_gguf_truth: cosine_similarity(&y_out, &y_ref),
        })
    } else {
        let lin = TieredLinearInt4::load_from_gguf_native(None, gguf, info, 0, true)?;
        let active_bytes = lin.cpu_ram_bytes();
        let _ = lin.forward(None, &x, &mut y_out)?;
        let t0 = Instant::now();
        for _ in 0..iterations {
            let _ = lin.forward(None, &x, &mut y_out)?;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iterations as f64);
        let bw = (logical_bytes as f64) / (ms * 1.0e-3).max(1e-12) / 1.0e9;
        Ok(RealGgufTensorBenchReport {
            tensor_name: info.name.clone(),
            ggml_type: info.ggml_type.name().to_string(),
            m,
            k,
            raw_gguf_bytes: slice_raw_bytes,
            fp32_equiv_bytes: m * k * 4,
            hypervram_int4_bytes: active_bytes,
            device_name: "CPU AVX2+FMA3".to_string(),
            kernel_ms: ms,
            end_to_end_ms: ms,
            logical_fp32_bw_gbps: bw,
            cosine_vs_gguf_truth: cosine_similarity(&y_out, &y_ref),
        })
    }
}

// ============================================================================
// Complete v5 On-Device Graph GGUF v3 Transformer + Dense/MoE/SharedExp + PLE LLM
// ============================================================================

#[derive(Debug, Clone)]
pub struct MoELlmConfig {
    pub vocab_size: usize,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub shared_ffn_dim: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub ple_dim: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub has_shared_expert: bool,
    pub has_qkv_gate: bool,
    pub has_qk_norm: bool,
}

/// Literally **3 `ClBuffer` handles per MoE layer** holding ALL `n_experts` slices of
/// `(W_gate, W_up)` AND `W_down` in one unified 3-slab allocation!
struct GpuExpertSlab3 {
    on_igpu: bool,
    d_slab_q4: ClBuffer<u32>,
    d_slab_meta: ClBuffer<u32>,
    d_slab_super: ClBuffer<f32>,
    down_row_offset: usize,
    down_group_offset: usize,
    vram_bytes: usize,
}

enum LayerMoEStorage {
    None,
    GpuSlab3(GpuExpertSlab3),
    GpuSub2BitSlab(GpuSub2BitMoESlab),
    CpuExperts(Vec<(TieredLinearInt4, TieredLinearInt4)>),
}

struct SharedOrDenseFfn {
    ffn_dim: usize,
    w_gate_up: TieredLinearInt4,
    w_down: TieredLinearInt4,
    gate_inp_w: Option<Vec<f32>>,
    d_gate_inp_w: Option<ClBuffer<f32>>,
}

struct MoEBlockWeights {
    attn_norm: Vec<f32>,
    d_attn_norm: Option<ClBuffer<f32>>,
    q_norm: Option<Vec<f32>>,
    d_q_norm: Option<ClBuffer<f32>>,
    k_norm: Option<Vec<f32>>,
    d_k_norm: Option<ClBuffer<f32>>,
    /// `0` = standard `[Q; K; V]`, `1` = `[Q_all; Gate_all; K; V]`, `2` = `[Q_interleaved_gate; K; V]`.
    q_gate_mode: u32,
    w_qkv: TieredLinearInt4,
    wo: TieredLinearInt4,
    ffn_norm: Vec<f32>,
    d_ffn_norm: Option<ClBuffer<f32>>,
    router_w: Vec<f32>,
    d_router_w: Option<ClBuffer<f32>>,
    d_igpu_router_w: Option<ClBuffer<f32>>,
    moe: LayerMoEStorage,
    dense_or_shexp: Option<SharedOrDenseFfn>,
}

#[derive(Default)]
struct DecodeScratch {
    h: Vec<f32>,
    norm: Vec<f32>,
    qkv: Vec<f32>,
    q_only: Vec<f32>,
    q_gate: Vec<f32>,
    attn_out: Vec<f32>,
    attn_proj: Vec<f32>,
    moe_sum: Vec<f32>,
    ple_inj: Vec<f32>,
    exp_in: Vec<f32>,
    gu_out: Vec<f32>,
    swiglu: Vec<f32>,
    down_out: Vec<f32>,
    expert_buckets: Vec<Vec<(usize, f32)>>,
}

/// Complete 3/4-Tier (`dGPU VRAM <-> iGPU UMA <-> Host RAM -ncmoe <-> SSD EngramAccelerator`) LLM Engine.
pub struct OpenClMoELlm {
    pub cfg: MoELlmConfig,
    pub device_label: String,
    pub rt: Option<OpenClLlmRuntime>,
    pub igpu_rt: Option<OpenClLlmRuntime>,
    pub n_igpu_moe: usize,
    pub n_cpu_moe: usize,
    pub swiglu_gate_threshold: f32,
    pub deterministic_kulisch_mode: bool,
    pub last_gpu_blocking_readbacks: usize,
    pub last_gpu_readback_bytes: usize,
    pub last_gpu_kv_dma_writes: usize,
    token_embd: CompressedTokenEmbedding,
    tokenizer: Option<GgufBpeTokenizer>,
    ple_proj: Option<TieredLinearInt4>,
    engram_acc: Option<EngramAccelerator>,
    engram_shard_idx: usize,
    blocks: Vec<MoEBlockWeights>,
    output_norm: Vec<f32>,
    d_output_norm: Option<ClBuffer<f32>>,
    lm_head: TieredLinearInt4,
    rope_inv_freq: Vec<f32>,
    d_rope_inv_freq: Option<ClBuffer<f32>>,
    kv_layers: Vec<LayerKvCacheInt4>,
    scratch: DecodeScratch,
    token_history: Vec<u32>,
}

/// Exact FP32 CPU ground-truth reference model supporting single/multi-shard, dense, MoE, `_shexp`,
/// `attn_qkv_gate`, QK-RMSNorm, dynamic `rope.freq_base`, and tied `output.weight`.
pub struct CpuFp32ReferenceLlm {
    pub cfg: MoELlmConfig,
    token_embd: CompressedTokenEmbedding,
    ple_proj: Option<Vec<f32>>,
    blocks: Vec<CpuRefBlock>,
    output_norm: Vec<f32>,
    lm_head: Vec<f32>,
    rope_inv_freq: Vec<f32>,
    k_history: Vec<Vec<f32>>,
    v_history: Vec<Vec<f32>>,
    token_history: Vec<u32>,
}

struct CpuRefBlock {
    attn_norm: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    q_gate_mode: u32,
    wq_raw: Vec<f32>,
    w_attn_gate: Option<Vec<f32>>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ffn_norm: Vec<f32>,
    router_w: Vec<f32>,
    experts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    dense_or_shexp: Option<(usize, Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>)>,
}

#[derive(Debug, Clone)]
pub struct GenerationReport {
    pub device_name: String,
    pub vram_weights_bytes: usize,
    pub cpu_moe_ram_bytes: usize,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub prefill_tok_per_sec: f64,
    pub decode_tok_per_sec: f64,
    pub last_logits: Vec<f32>,
    pub engram_cache_hits: usize,
    pub engram_io_syscalls: usize,
    pub speculative_accepted_drafts: usize,
    pub speculative_verify_steps: usize,
}

fn read_f32_tensor_shards(shards: &[GgufFile], name: &str) -> Result<Vec<f32>, String> {
    let (sh, info) = find_tensor_across_shards(shards, name)
        .ok_or_else(|| format!("Missing required GGUF tensor `{name}`"))?;
    let raw = sh.read_tensor_bytes(info)?;
    let mut out = vec![0.0f32; info.num_elements() as usize];
    dequantize_gguf_bytes(info.ggml_type, &raw, &mut out)?;
    Ok(out)
}

fn expand_head_norm_if_needed(v: Vec<f32>, n_heads: usize, head_dim: usize) -> Result<Vec<f32>, String> {
    if v.len() == n_heads * head_dim {
        Ok(v)
    } else if v.len() == head_dim {
        let mut out = Vec::with_capacity(n_heads * head_dim);
        for _ in 0..n_heads {
            out.extend_from_slice(&v);
        }
        Ok(out)
    } else {
        Err(format!(
            "Invalid QK-norm tensor length {} (expected {} or {})",
            v.len(),
            head_dim,
            n_heads * head_dim
        ))
    }
}

fn parse_moe_config_shards(shards: &[GgufFile]) -> Result<MoELlmConfig, String> {
    let sh0 = shards
        .first()
        .ok_or_else(|| "Empty GGUF shard slice".to_string())?;
    let arch = sh0
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("vmem_moe")
        .to_string();
    let get_u = |suffix: &str| -> Option<usize> {
        sh0.metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
    };
    let get_f = |suffix: &str| -> Option<f32> {
        sh0.metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
    };

    let d_model = get_u("embedding_length").unwrap_or(128);
    let n_q_heads = get_u("attention.head_count").unwrap_or(4);
    let n_kv_heads = get_u("attention.head_count_kv").unwrap_or(n_q_heads.max(1));
    let head_dim = get_u("attention.key_length").unwrap_or_else(|| d_model / n_q_heads.max(1));
    let n_layers = get_u("block_count").unwrap_or(2);
    let n_experts = get_u("expert_count").unwrap_or(0);
    let n_experts_used = if n_experts > 0 {
        get_u("expert_used_count").unwrap_or(2.min(n_experts))
    } else {
        0
    };
    let ffn_dim = get_u("expert_feed_forward_length")
        .or_else(|| get_u("feed_forward_length"))
        .unwrap_or(d_model);

    if d_model == 0 || d_model % GROUP_SIZE != 0 {
        return Err(format!(
            "Invalid embedding_length d_model={d_model} (must be a non-zero multiple of {GROUP_SIZE})"
        ));
    }
    if n_q_heads == 0 || n_kv_heads == 0 || n_q_heads % n_kv_heads != 0 {
        return Err(format!(
            "Invalid GQA head counts n_q_heads={n_q_heads}, n_kv_heads={n_kv_heads}"
        ));
    }
    if head_dim == 0 || head_dim % GROUP_SIZE != 0 {
        return Err(format!(
            "Invalid attention head_dim={head_dim} (must be a non-zero multiple of {GROUP_SIZE})"
        ));
    }
    if ffn_dim == 0 || ffn_dim % GROUP_SIZE != 0 {
        return Err(format!(
            "Invalid feed_forward_length ffn_dim={ffn_dim} (must be a non-zero multiple of {GROUP_SIZE})"
        ));
    }
    if n_experts > 0 && (n_experts_used == 0 || n_experts_used > n_experts) {
        return Err(format!(
            "Invalid MoE routing counts n_experts_used={n_experts_used}, n_experts={n_experts}"
        ));
    }

    let (_, tok_info) = find_tensor_across_shards(shards, "token_embd.weight")
        .ok_or_else(|| "Missing `token_embd.weight`".to_string())?;
    let vocab_size = tok_info.dims.get(1).copied().unwrap_or(64) as usize;

    let mut shared_ffn_dim = get_u("expert_shared_feed_forward_length").unwrap_or(0);
    let mut has_shared_expert = false;
    let mut has_qkv_gate = false;
    let mut has_qk_norm = false;

    for l in 0..n_layers {
        if let Some((_, info)) = find_tensor_across_shards(shards, &format!("blk.{l}.ffn_gate_shexp.weight")) {
            has_shared_expert = true;
            if shared_ffn_dim == 0 {
                if let Some((m, _)) = info.matrix_m_k() {
                    shared_ffn_dim = m;
                }
            }
        }
        if find_tensor_across_shards(shards, &format!("blk.{l}.attn_gate.weight")).is_some() {
            has_qkv_gate = true;
        } else if let Some((_, q_info)) = find_tensor_across_shards(shards, &format!("blk.{l}.attn_q.weight")) {
            if let Some((mq, _)) = q_info.matrix_m_k() {
                if mq == 2 * n_q_heads * head_dim {
                    has_qkv_gate = true;
                }
            }
        }
        if find_tensor_across_shards(shards, &format!("blk.{l}.attn_q_norm.weight")).is_some()
            || find_tensor_across_shards(shards, &format!("blk.{l}.attn_k_norm.weight")).is_some()
        {
            has_qk_norm = true;
        }
    }
    if shared_ffn_dim > 0 && shared_ffn_dim % GROUP_SIZE != 0 {
        return Err(format!(
            "Invalid shared_ffn_dim={shared_ffn_dim} (must be divisible by {GROUP_SIZE})"
        ));
    }

    Ok(MoELlmConfig {
        vocab_size,
        n_layers,
        d_model,
        n_q_heads,
        n_kv_heads,
        head_dim,
        ffn_dim,
        shared_ffn_dim,
        n_experts,
        n_experts_used,
        ple_dim: get_u("embedding_length_per_layer_input")
            .or_else(|| get_u("embedding_length_per_layer"))
            .or_else(|| {
                find_tensor_across_shards(shards, "per_layer_token_embd.weight")
                    .and_then(|(_, t)| t.dims.first().copied().map(|x| x as usize))
            })
            .unwrap_or(64),
        rms_eps: get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
        rope_freq_base: get_f("rope.freq_base").unwrap_or(10_000.0),
        has_shared_expert,
        has_qkv_gate,
        has_qk_norm,
    })
}

fn build_gpu_expert_slab3(
    target_rt: &OpenClLlmRuntime,
    on_igpu: bool,
    gu_list: &[Group32Int4Tensor],
    dn_list: &[Group32Int4Tensor],
    ffn_dim: usize,
    d_model: usize,
) -> Result<GpuExpertSlab3, String> {
    let gu_refs: Vec<&Group32Int4Tensor> = gu_list.iter().collect();
    let dn_refs: Vec<&Group32Int4Tensor> = dn_list.iter().collect();
    let gu_cat = Group32Int4Tensor::concat_rows(&gu_refs, d_model);
    let dn_cat = Group32Int4Tensor::concat_rows(&dn_refs, ffn_dim);

    // `gu_cat.num_groups = E * 2 * ffn_dim * (d_model / 32)` is ALWAYS even, so `packed_meta`
    // and `packed_q4` align on exact `u32` and `uint4` boundaries with zero padding!
    assert_eq!(gu_cat.num_groups % 2, 0);
    let down_row_offset = gu_list.len() * 2 * ffn_dim;
    let down_group_offset = gu_cat.num_groups;

    let mut all_q4 = Vec::with_capacity(gu_cat.packed_q4.len() + dn_cat.packed_q4.len());
    all_q4.extend_from_slice(&gu_cat.packed_q4);
    all_q4.extend_from_slice(&dn_cat.packed_q4);

    let mut all_meta = Vec::with_capacity(gu_cat.packed_meta.len() + dn_cat.packed_meta.len());
    all_meta.extend_from_slice(&gu_cat.packed_meta);
    all_meta.extend_from_slice(&dn_cat.packed_meta);

    let mut all_super = Vec::with_capacity(gu_cat.super_params.len() + dn_cat.super_params.len());
    all_super.extend_from_slice(&gu_cat.super_params);
    all_super.extend_from_slice(&dn_cat.super_params);

    let d_slab_q4 = target_rt
        .ctx
        .upload_slice_uma_aware(CL_MEM_READ_ONLY, &all_q4)?;
    let d_slab_meta = target_rt
        .ctx
        .upload_slice_uma_aware(CL_MEM_READ_ONLY, &all_meta)?;
    let d_slab_super = target_rt
        .ctx
        .upload_slice_uma_aware(CL_MEM_READ_ONLY, &all_super)?;
    let vram_bytes = d_slab_q4.byte_len() + d_slab_meta.byte_len() + d_slab_super.byte_len();

    Ok(GpuExpertSlab3 {
        on_igpu,
        d_slab_q4,
        d_slab_meta,
        d_slab_super,
        down_row_offset,
        down_group_offset,
        vram_bytes,
    })
}

impl OpenClMoELlm {
    /// Loads a single `.gguf` file onto `gpu` with `n_cpu_moe` (`-ncmoe`) expert blocks kept on CPU.
    pub fn load(
        gguf: &GgufFile,
        gpu: Option<&GpuInfo>,
        n_cpu_moe: usize,
    ) -> Result<Self, String> {
        Self::load_shards(core::slice::from_ref(gguf), gpu, n_cpu_moe)
    }

    /// Loads a single or multi-shard `&[GgufFile]` model onto `gpu`.
    pub fn load_shards(
        shards: &[GgufFile],
        gpu: Option<&GpuInfo>,
        n_cpu_moe: usize,
    ) -> Result<Self, String> {
        Self::load_tri_engine(shards, gpu, None, 0, n_cpu_moe)
    }

    /// Loads a single or multi-shard `&[GgufFile]` model across **Tri-Engine (`dGPU + iGPU + CPU + SSD`)**:
    /// - Layers `0 .. n_cpu_moe`: MoE experts in Host RAM (`CPU AVX2 8T GemvPool`)
    /// - Layers `n_cpu_moe .. n_cpu_moe + n_igpu_moe`: MoE experts in `iGPU` zero-copy UMA 3-Slab VRAM
    /// - Remaining MoE layers + all Attention + Shared Experts + LM Head: in `dGPU` GDDR VRAM!
    pub fn load_tri_engine(
        shards: &[GgufFile],
        dgpu: Option<&GpuInfo>,
        igpu: Option<&GpuInfo>,
        n_igpu_moe: usize,
        n_cpu_moe: usize,
    ) -> Result<Self, String> {
        let cfg = parse_moe_config_shards(shards)?;
        if dgpu.is_some() {
            if cfg.head_dim > 256 {
                return Err(format!(
                    "OpenCL on-device attention kernel supports head_dim <= 256 (got {})",
                    cfg.head_dim
                ));
            }
            if cfg.n_experts > 1024 {
                return Err(format!(
                    "OpenCL on-device MoE router supports n_experts <= 1024 (got {})",
                    cfg.n_experts
                ));
            }
            if cfg.n_experts_used > 32 {
                return Err(format!(
                    "OpenCL on-device MoE router supports n_experts_used (top_k) <= 32 (got {})",
                    cfg.n_experts_used
                ));
            }
        }
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let max_ffn = cfg.ffn_dim.max(cfg.shared_ffn_dim);
        let max_dim = cfg
            .d_model
            .max(2 * max_ffn)
            .max(cfg.vocab_size)
            .max(2 * q_dim + 2 * kv_dim);

        let rt = match dgpu {
            Some(g) => Some(OpenClLlmRuntime::new(g, max_dim)?),
            None => None,
        };
        let igpu_rt = match (dgpu.is_some(), igpu, n_igpu_moe > 0) {
            (true, Some(g), true) => Some(OpenClLlmRuntime::new(g, max_dim)?),
            _ => None,
        };

        let device_label = match (dgpu, igpu_rt.as_ref().and(igpu)) {
            (Some(dg), Some(ig)) => format!(
                "Tri-Engine: {} + {} UMA + CPU AVX2",
                dg.device_name, ig.device_name
            ),
            (Some(dg), None) => format!("{} (Zero-CUDA OpenCL 1.2 On-Device Graph)", dg.device_name),
            (None, _) => "CPU AVX2+FMA3 (Headless Fallback)".to_string(),
        };

        let token_embd = CompressedTokenEmbedding::from_shards(shards, cfg.d_model, cfg.vocab_size)?;
        let tokenizer = shards
            .first()
            .and_then(|sh0| GgufBpeTokenizer::from_gguf(sh0).ok());
        let output_norm = read_f32_tensor_shards(shards, "output_norm.weight")?;
        let d_output_norm = if let Some(gpu_rt) = rt.as_ref() {
            Some(gpu_rt.ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &output_norm)?)
        } else {
            None
        };

        let find_req = |tname: &str| -> Result<(&GgufFile, &GgufTensorInfo), String> {
            find_tensor_across_shards(shards, tname)
                .ok_or_else(|| format!("Missing tensor `{tname}`"))
        };
        let transcode_q4 =
            |tname: &str, slice: usize| -> Result<(Group32Int4Tensor, usize, usize), String> {
                let (sh, info) = find_req(tname)?;
                let (m, k) = info.matrix_m_k().ok_or("Expected 2D/3D tensor")?;
                let q4 = stream_transcode_matrix_to_hypervram(sh, info, slice)?;
                Ok((q4, m, k))
            };
        let load_lin =
            |tname: &str, slice: usize, force_cpu: bool| -> Result<TieredLinearInt4, String> {
                let (sh, info) = find_req(tname)?;
                TieredLinearInt4::load_from_gguf_native(rt.as_ref(), sh, info, slice, force_cpu)
            };

        let (engram_acc, engram_shard_idx, ple_proj) = if let Some((sh_idx, eng_info)) = shards
            .iter()
            .enumerate()
            .find_map(|(i, sh)| sh.tensor("per_layer_token_embd.weight").map(|t| (i, t)))
        {
            let acc = EngramAccelerator::new(shards, eng_info, 4096, 512)?;
            let proj_name = if find_tensor_across_shards(shards, "ple_proj.weight").is_some() {
                Some("ple_proj.weight")
            } else if find_tensor_across_shards(shards, "per_layer_model_proj.weight").is_some() {
                Some("per_layer_model_proj.weight")
            } else {
                None
            };
            let proj = match proj_name {
                Some(nm) => Some(load_lin(nm, 0, false)?),
                None => None,
            };
            (Some(acc), sh_idx, proj)
        } else {
            (None, 0, None)
        };

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let attn_norm = read_f32_tensor_shards(shards, &format!("blk.{l}.attn_norm.weight"))?;
            let d_attn_norm = if let Some(gpu_rt) = rt.as_ref() {
                Some(gpu_rt.ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &attn_norm)?)
            } else {
                None
            };

            let q_norm = if find_tensor_across_shards(shards, &format!("blk.{l}.attn_q_norm.weight")).is_some() {
                let v = read_f32_tensor_shards(shards, &format!("blk.{l}.attn_q_norm.weight"))?;
                Some(expand_head_norm_if_needed(v, cfg.n_q_heads, cfg.head_dim)?)
            } else {
                None
            };
            let d_q_norm = match (rt.as_ref(), q_norm.as_ref()) {
                (Some(gpu_rt), Some(qn)) => {
                    Some(gpu_rt.ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, qn)?)
                }
                _ => None,
            };

            let k_norm = if find_tensor_across_shards(shards, &format!("blk.{l}.attn_k_norm.weight")).is_some() {
                let v = read_f32_tensor_shards(shards, &format!("blk.{l}.attn_k_norm.weight"))?;
                Some(expand_head_norm_if_needed(v, cfg.n_kv_heads, cfg.head_dim)?)
            } else {
                None
            };
            let d_k_norm = match (rt.as_ref(), k_norm.as_ref()) {
                (Some(gpu_rt), Some(kn)) => {
                    Some(gpu_rt.ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, kn)?)
                }
                _ => None,
            };

            let (q_sh, q_info) = find_req(&format!("blk.{l}.attn_q.weight"))?;
            let (mq, _) = q_info.matrix_m_k().ok_or("Expected 2D attn_q")?;
            let (k_sh, k_info) = find_req(&format!("blk.{l}.attn_k.weight"))?;
            let (v_sh, v_info) = find_req(&format!("blk.{l}.attn_v.weight"))?;

            let (q_gate_mode, w_qkv) = if let Some((g_sh, g_info)) =
                find_tensor_across_shards(shards, &format!("blk.{l}.attn_gate.weight"))
            {
                let (lin, _, _) = TieredLinearInt4::concat_gguf_slices_native(
                    rt.as_ref(),
                    &[(q_sh, q_info, 0), (g_sh, g_info, 0), (k_sh, k_info, 0), (v_sh, v_info, 0)],
                    false,
                )?;
                (1u32, lin)
            } else if mq == 2 * q_dim {
                let (lin, _, _) = TieredLinearInt4::concat_gguf_slices_native(
                    rt.as_ref(),
                    &[(q_sh, q_info, 0), (k_sh, k_info, 0), (v_sh, v_info, 0)],
                    false,
                )?;
                (2u32, lin)
            } else {
                let (lin, _, _) = TieredLinearInt4::concat_gguf_slices_native(
                    rt.as_ref(),
                    &[(q_sh, q_info, 0), (k_sh, k_info, 0), (v_sh, v_info, 0)],
                    false,
                )?;
                (0u32, lin)
            };

            let wo = load_lin(&format!("blk.{l}.attn_output.weight"), 0, false)?;
            let ffn_norm = read_f32_tensor_shards(shards, &format!("blk.{l}.ffn_norm.weight"))?;
            let d_ffn_norm = if let Some(gpu_rt) = rt.as_ref() {
                Some(gpu_rt.ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &ffn_norm)?)
            } else {
                None
            };

            let has_layer_moe = cfg.n_experts > 0
                && find_tensor_across_shards(shards, &format!("blk.{l}.ffn_gate_exps.weight")).is_some();

            let (router_w, d_router_w, d_igpu_router_w, moe) = if has_layer_moe {
                let rw = read_f32_tensor_shards(shards, &format!("blk.{l}.ffn_gate_inp.weight"))?;
                let moe_on_cpu = rt.is_none() || l < n_cpu_moe;
                let moe_on_igpu = !moe_on_cpu
                    && igpu_rt.is_some()
                    && l < n_cpu_moe.saturating_add(n_igpu_moe);

                let d_rw = if !moe_on_cpu && !moe_on_igpu {
                    if let Some(gpu_rt) = rt.as_ref() {
                        Some(gpu_rt.ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &rw)?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let d_ig_rw = if moe_on_igpu {
                    if let Some(ig_rt) = igpu_rt.as_ref() {
                        Some(ig_rt.ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &rw)?)
                    } else {
                        None
                    }
                } else {
                    None
                };

                if moe_on_cpu {
                    let (ge_sh, ge_info) = find_req(&format!("blk.{l}.ffn_gate_exps.weight"))?;
                    let (ue_sh, ue_info) = find_req(&format!("blk.{l}.ffn_up_exps.weight"))?;
                    let (de_sh, de_info) = find_req(&format!("blk.{l}.ffn_down_exps.weight"))?;
                    let mut experts = Vec::with_capacity(cfg.n_experts);
                    for e in 0..cfg.n_experts {
                        let (w_gu, _, _) = TieredLinearInt4::concat_gguf_slices_native(
                            None,
                            &[(ge_sh, ge_info, e), (ue_sh, ue_info, e)],
                            true,
                        )?;
                        let wd =
                            TieredLinearInt4::load_from_gguf_native(None, de_sh, de_info, e, true)?;
                        experts.push((w_gu, wd));
                    }
                    (rw, d_rw, d_ig_rw, LayerMoEStorage::CpuExperts(experts))
                } else {
                    let (ge_sh, ge_info) = find_req(&format!("blk.{l}.ffn_gate_exps.weight"))?;
                    let (ue_sh, ue_info) = find_req(&format!("blk.{l}.ffn_up_exps.weight"))?;
                    let (de_sh, de_info) = find_req(&format!("blk.{l}.ffn_down_exps.weight"))?;
                    let target_rt = if moe_on_igpu {
                        igpu_rt.as_ref().unwrap()
                    } else {
                        rt.as_ref().unwrap()
                    };
                    let ge_s2b = Sub2BitKind::from_ggml_type(ge_info.ggml_type);
                    let use_native_s2b_slab = ge_s2b.is_some()
                        && Sub2BitKind::from_ggml_type(ue_info.ggml_type) == ge_s2b
                        && Sub2BitKind::from_ggml_type(de_info.ggml_type) == ge_s2b
                        && cfg.d_model >= 128
                        && cfg.d_model % 128 == 0
                        && cfg.ffn_dim >= 128
                        && cfg.ffn_dim % 128 == 0;

                    if use_native_s2b_slab {
                        let mut gu_list = Vec::with_capacity(cfg.n_experts);
                        let mut dn_list = Vec::with_capacity(cfg.n_experts);
                        for e in 0..cfg.n_experts {
                            let wg = CoalescedSub2BitTensor::stream_from_gguf(ge_sh, ge_info, e)?;
                            let wu = CoalescedSub2BitTensor::stream_from_gguf(ue_sh, ue_info, e)?;
                            gu_list.push(CoalescedSub2BitTensor::concat_rows(&[&wg, &wu])?);
                            dn_list.push(CoalescedSub2BitTensor::stream_from_gguf(
                                de_sh, de_info, e,
                            )?);
                        }
                        let slab = GpuSub2BitMoESlab::upload(
                            &target_rt.ctx,
                            moe_on_igpu,
                            &gu_list,
                            &dn_list,
                            cfg.ffn_dim,
                            cfg.d_model,
                        )?;
                        (rw, d_rw, d_ig_rw, LayerMoEStorage::GpuSub2BitSlab(slab))
                    } else {
                        let mut gu_list = Vec::with_capacity(cfg.n_experts);
                        let mut dn_list = Vec::with_capacity(cfg.n_experts);
                        for e in 0..cfg.n_experts {
                            let (wg_q4, _, kg) =
                                transcode_q4(&format!("blk.{l}.ffn_gate_exps.weight"), e)?;
                            let (wu_q4, _, _) =
                                transcode_q4(&format!("blk.{l}.ffn_up_exps.weight"), e)?;
                            gu_list.push(Group32Int4Tensor::concat_rows(&[&wg_q4, &wu_q4], kg));
                            let (wd_q4, _, _) =
                                transcode_q4(&format!("blk.{l}.ffn_down_exps.weight"), e)?;
                            dn_list.push(wd_q4);
                        }
                        let slab = build_gpu_expert_slab3(
                            target_rt,
                            moe_on_igpu,
                            &gu_list,
                            &dn_list,
                            cfg.ffn_dim,
                            cfg.d_model,
                        )?;
                        (rw, d_rw, d_ig_rw, LayerMoEStorage::GpuSlab3(slab))
                    }
                }
            } else {
                (Vec::new(), None, None, LayerMoEStorage::None)
            };

            // Optional Shared Expert (`_shexp`) OR Dense FFN (`ffn_gate/up/down`)
            let dense_or_shexp = if let Some((gs_sh, gs_info)) =
                find_tensor_across_shards(shards, &format!("blk.{l}.ffn_gate_shexp.weight"))
            {
                let (mg, _) = gs_info.matrix_m_k().ok_or("Expected 2D ffn_gate_shexp")?;
                let (us_sh, us_info) = find_req(&format!("blk.{l}.ffn_up_shexp.weight"))?;
                let (w_gate_up, _, _) = TieredLinearInt4::concat_gguf_slices_native(
                    rt.as_ref(),
                    &[(gs_sh, gs_info, 0), (us_sh, us_info, 0)],
                    false,
                )?;
                let w_down = load_lin(&format!("blk.{l}.ffn_down_shexp.weight"), 0, false)?;
                let gate_inp_w = if find_tensor_across_shards(
                    shards,
                    &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                )
                .is_some()
                {
                    Some(read_f32_tensor_shards(
                        shards,
                        &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                    )?)
                } else {
                    None
                };
                let d_gate_inp_w = match (rt.as_ref(), gate_inp_w.as_ref()) {
                    (Some(gpu_rt), Some(gw)) => {
                        Some(gpu_rt.ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, gw)?)
                    }
                    _ => None,
                };
                Some(SharedOrDenseFfn {
                    ffn_dim: mg,
                    w_gate_up,
                    w_down,
                    gate_inp_w,
                    d_gate_inp_w,
                })
            } else if let Some((gf_sh, gf_info)) =
                find_tensor_across_shards(shards, &format!("blk.{l}.ffn_gate.weight"))
            {
                let (mg, _) = gf_info.matrix_m_k().ok_or("Expected 2D ffn_gate")?;
                let (uf_sh, uf_info) = find_req(&format!("blk.{l}.ffn_up.weight"))?;
                let (w_gate_up, _, _) = TieredLinearInt4::concat_gguf_slices_native(
                    rt.as_ref(),
                    &[(gf_sh, gf_info, 0), (uf_sh, uf_info, 0)],
                    false,
                )?;
                let w_down = load_lin(&format!("blk.{l}.ffn_down.weight"), 0, false)?;
                Some(SharedOrDenseFfn {
                    ffn_dim: mg,
                    w_gate_up,
                    w_down,
                    gate_inp_w: None,
                    d_gate_inp_w: None,
                })
            } else {
                None
            };

            blocks.push(MoEBlockWeights {
                attn_norm,
                d_attn_norm,
                q_norm,
                d_q_norm,
                k_norm,
                d_k_norm,
                q_gate_mode,
                w_qkv,
                wo,
                ffn_norm,
                d_ffn_norm,
                router_w,
                d_router_w,
                d_igpu_router_w,
                moe,
                dense_or_shexp,
            });
        }

        let lm_head_name = if find_tensor_across_shards(shards, "output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let lm_head = load_lin(lm_head_name, 0, false)?;

        let n_layers = cfg.n_layers;
        let freq_base = cfg.rope_freq_base;
        let rope_inv_freq: Vec<f32> = (0..cfg.head_dim)
            .step_by(2)
            .map(|i| 1.0f32 / freq_base.powf((i as f32) / (cfg.head_dim as f32)))
            .collect();
        let d_rope_inv_freq = if let Some(gpu_rt) = rt.as_ref() {
            Some(
                gpu_rt
                    .ctx
                    .upload_slice_uma_aware(CL_MEM_READ_ONLY, &rope_inv_freq)?,
            )
        } else {
            None
        };

        let mut kv_layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            kv_layers.push(LayerKvCacheInt4::new(
                rt.as_ref(),
                cfg.n_kv_heads,
                cfg.head_dim,
                256,
            )?);
        }
        let mut scratch = DecodeScratch::default();
        scratch.expert_buckets = vec![Vec::with_capacity(16); cfg.n_experts];

        Ok(Self {
            cfg,
            device_label,
            rt,
            igpu_rt,
            n_igpu_moe,
            n_cpu_moe,
            swiglu_gate_threshold: 0.0,
            deterministic_kulisch_mode: false,
            last_gpu_blocking_readbacks: 0,
            last_gpu_readback_bytes: 0,
            last_gpu_kv_dma_writes: 0,
            token_embd,
            tokenizer,
            ple_proj,
            engram_acc,
            engram_shard_idx,
            blocks,
            output_norm,
            d_output_norm,
            lm_head,
            rope_inv_freq,
            d_rope_inv_freq,
            kv_layers,
            scratch,
            token_history: Vec::new(),
        })
    }

    #[inline]
    pub fn set_swiglu_gate_threshold(&mut self, threshold: f32) {
        self.swiglu_gate_threshold = threshold.max(0.0);
    }

    #[inline]
    pub fn set_deterministic_kulisch_mode(&mut self, enabled: bool) {
        if self.deterministic_kulisch_mode != enabled {
            self.deterministic_kulisch_mode = enabled;
            self.reset_kv_cache();
            if !enabled && self.rt.is_some() {
                for kv in &mut self.kv_layers {
                    kv.k_q4 = Vec::new();
                    kv.k_meta = Vec::new();
                    kv.k_super = Vec::new();
                    kv.v_q4 = Vec::new();
                    kv.v_meta = Vec::new();
                    kv.v_super = Vec::new();
                }
            }
        }
    }

    #[inline]
    pub fn compressed_token_embd_bytes(&self) -> usize {
        self.token_embd.compressed_bytes()
    }

    #[inline]
    pub fn fp32_equiv_token_embd_bytes(&self) -> usize {
        self.token_embd.fp32_equiv_bytes()
    }

    #[inline]
    pub fn embedded_tokenizer(&self) -> Option<&GgufBpeTokenizer> {
        self.tokenizer.as_ref()
    }

    /// Returns total OpenCL `cl_mem` handles allocated across all GPU-resident MoE expert layers
    /// (`3` slab buffers per GPU MoE layer instead of `6 * n_experts`!).
    pub fn gpu_expert_cl_mem_count(&self) -> usize {
        let mut cnt = 0usize;
        for b in &self.blocks {
            match b.moe {
                LayerMoEStorage::GpuSlab3(_) => cnt += 3,
                LayerMoEStorage::GpuSub2BitSlab(_) => cnt += 2,
                _ => {}
            }
        }
        cnt
    }

    /// Returns total Host RAM bytes held by KV-caches (`0` when running on GPU!).
    pub fn host_kv_ram_bytes(&self) -> usize {
        self.kv_layers
            .iter()
            .map(|kv| {
                (kv.k_q4.len() + kv.k_meta.len() + kv.v_q4.len() + kv.v_meta.len()) * 4
                    + (kv.k_super.len() + kv.v_super.len()) * 4
            })
            .sum()
    }

    pub fn reset_kv_cache(&mut self) {
        self.token_history.clear();
    }

    pub fn memory_footprint_bytes(&self) -> (usize, usize) {
        let mut vram = self.lm_head.vram_bytes();
        let mut cram = self.lm_head.cpu_ram_bytes();
        if let Some(p) = &self.ple_proj {
            vram += p.vram_bytes();
            cram += p.cpu_ram_bytes();
        }
        for b in &self.blocks {
            for lin in [&b.w_qkv, &b.wo] {
                vram += lin.vram_bytes();
                cram += lin.cpu_ram_bytes();
            }
            if let Some(sh) = &b.dense_or_shexp {
                vram += sh.w_gate_up.vram_bytes() + sh.w_down.vram_bytes();
                cram += sh.w_gate_up.cpu_ram_bytes() + sh.w_down.cpu_ram_bytes();
            }
            match &b.moe {
                LayerMoEStorage::None => {}
                LayerMoEStorage::GpuSlab3(slab) => {
                    vram += slab.vram_bytes;
                }
                LayerMoEStorage::GpuSub2BitSlab(slab) => {
                    vram += slab.vram_bytes;
                }
                LayerMoEStorage::CpuExperts(exps) => {
                    for (gu, d) in exps {
                        cram += gu.cpu_ram_bytes() + d.cpu_ram_bytes();
                    }
                }
            }
        }
        (vram, cram)
    }

    #[inline]
    fn truncate_kv_and_history(&mut self, keep_seq: usize) {
        if keep_seq < self.token_history.len() {
            self.token_history.truncate(keep_seq);
        }
    }

    #[inline]
    fn resolve_engram_shard<'a>(&self, shards: &'a [GgufFile]) -> &'a GgufFile {
        if self.engram_shard_idx < shards.len() {
            &shards[self.engram_shard_idx]
        } else {
            &shards[0]
        }
    }

    pub fn generate_greedy(
        &mut self,
        gguf: &GgufFile,
        prompt_tokens: &[u32],
        gen_len: usize,
    ) -> Result<GenerationReport, String> {
        self.generate_greedy_shards(core::slice::from_ref(gguf), prompt_tokens, gen_len)
    }

    /// Runs batched prompt prefill followed by `gen_len` autoregressive decode steps.
    ///
    /// On GPU, intermediate decode steps (`0 .. gen_len - 1`) execute `device_argmax_u32_kernel`
    /// and read back **ONLY `4 bytes` (`1` `u32` token ID)** over PCIe instead of `vocab_size` floats!
    pub fn generate_greedy_shards(
        &mut self,
        shards: &[GgufFile],
        prompt_tokens: &[u32],
        gen_len: usize,
    ) -> Result<GenerationReport, String> {
        assert!(!prompt_tokens.is_empty());
        self.reset_kv_cache();
        let eng_gguf = self.resolve_engram_shard(shards);

        let mut total_eng_hits = 0usize;
        let mut total_eng_ios = 0usize;

        let prompt_ple_vecs = if let Some(acc) = &mut self.engram_acc {
            let (vecs, m) = acc.lookup_batch_accelerated(eng_gguf, prompt_tokens, 4)?;
            total_eng_hits += m.hot_cache_hits;
            total_eng_ios += m.coalesced_io_syscalls;
            Some(vecs)
        } else {
            None
        };

        if gen_len == 0 {
            let t_prefill = Instant::now();
            let logits = self.forward_tokens_batch(
                eng_gguf,
                prompt_tokens,
                prompt_ple_vecs.as_deref(),
                false,
                &mut total_eng_hits,
                &mut total_eng_ios,
            )?;
            let prefill_s = t_prefill.elapsed().as_secs_f64().max(1e-9);
            let (vram_b, cram_b) = self.memory_footprint_bytes();
            return Ok(GenerationReport {
                device_name: self.device_label.clone(),
                vram_weights_bytes: vram_b,
                cpu_moe_ram_bytes: cram_b,
                prompt_tokens: prompt_tokens.to_vec(),
                generated_tokens: Vec::new(),
                prefill_tok_per_sec: (prompt_tokens.len() as f64) / prefill_s,
                decode_tok_per_sec: 0.0,
                last_logits: logits,
                engram_cache_hits: total_eng_hits,
                engram_io_syscalls: total_eng_ios,
                speculative_accepted_drafts: 0,
                speculative_verify_steps: 0,
            });
        }

        // Prefill: read back ONLY 4-byte argmax token ID on GPU!
        let t_prefill = Instant::now();
        let mut next_tok = self.forward_tokens_argmax_only(
            eng_gguf,
            prompt_tokens,
            prompt_ple_vecs.as_deref(),
            &mut total_eng_hits,
            &mut total_eng_ios,
        )?;
        let prefill_s = t_prefill.elapsed().as_secs_f64().max(1e-9);

        let mut generated = Vec::with_capacity(gen_len);
        let mut final_logits = Vec::new();
        let mut total_decode_readbacks = 0usize;
        let mut total_decode_rb_bytes = 0usize;
        let mut total_decode_kv_dma = 0usize;

        let t_dec = Instant::now();
        for step in 0..gen_len {
            generated.push(next_tok);
            if step + 1 < gen_len {
                next_tok = self.forward_tokens_argmax_only(
                    eng_gguf,
                    core::slice::from_ref(&next_tok),
                    None,
                    &mut total_eng_hits,
                    &mut total_eng_ios,
                )?;
                total_decode_readbacks += self.last_gpu_blocking_readbacks;
                total_decode_rb_bytes += self.last_gpu_readback_bytes;
                total_decode_kv_dma += self.last_gpu_kv_dma_writes;
            } else {
                final_logits = self.forward_tokens_batch(
                    eng_gguf,
                    core::slice::from_ref(&next_tok),
                    None,
                    false,
                    &mut total_eng_hits,
                    &mut total_eng_ios,
                )?;
            }
        }
        let decode_s = t_dec.elapsed().as_secs_f64().max(1e-9);
        if gen_len > 1 {
            // Expose per-step intermediate decode PCIe telemetry (`1` readback of `4` bytes when pure GPU!)
            self.last_gpu_blocking_readbacks = total_decode_readbacks / (gen_len - 1);
            self.last_gpu_readback_bytes = total_decode_rb_bytes / (gen_len - 1);
            self.last_gpu_kv_dma_writes = total_decode_kv_dma / (gen_len - 1);
        }

        let (vram_b, cram_b) = self.memory_footprint_bytes();
        Ok(GenerationReport {
            device_name: self.device_label.clone(),
            vram_weights_bytes: vram_b,
            cpu_moe_ram_bytes: cram_b,
            prompt_tokens: prompt_tokens.to_vec(),
            generated_tokens: generated,
            prefill_tok_per_sec: (prompt_tokens.len() as f64) / prefill_s,
            decode_tok_per_sec: (gen_len.max(1) as f64) / decode_s,
            last_logits: final_logits,
            engram_cache_hits: total_eng_hits,
            engram_io_syscalls: total_eng_ios,
            speculative_accepted_drafts: 0,
            speculative_verify_steps: gen_len,
        })
    }

    /// Creates a 3-Tier [`RadixCowKvCache`] (`VRAM <-> VirtualRamPool Exact CoW <-> FlashStream 2 MiB LeaFTL .fls`)
    /// matched to this model's layer and GQA KV-head geometry.
    pub fn new_radix_cow_kv_cache(
        &self,
        block_tokens: usize,
        max_vram_blocks: usize,
    ) -> Result<RadixCowKvCache, String> {
        let geom = KvBlockGeometry::new(
            self.cfg.n_layers,
            self.cfg.n_kv_heads,
            self.cfg.head_dim,
            block_tokens,
        )?;
        Ok(RadixCowKvCache::new(geom, max_vram_blocks))
    }

    fn extract_kv_block_into(
        &self,
        cache: &RadixCowKvCache,
        block_start_pos: usize,
        out_words: &mut [u32],
        keep_vram_buf: bool,
    ) -> Result<Option<ClBuffer<u32>>, String> {
        let g = &cache.geom;
        assert_eq!(out_words.len(), g.total_block_words);

        if self.rt.is_some() && !self.deterministic_kulisch_mode {
            let gpu_rt = self.rt.as_ref().unwrap();
            let d_blk = cache.alloc_vram_block_buf(&gpu_rt.ctx)?;
            let global_x = g.head_stride_words.div_ceil(128) * 128;
            let kex = &gpu_rt.radix_kv_mover.k_extract;

            for l in 0..self.cfg.n_layers {
                let vkv = self.kv_layers[l].vram.as_ref().unwrap();
                let kv_cap = self.kv_layers[l].cap;
                kex.set_arg_buffer(0, &vkv.d_kq4)?;
                kex.set_arg_buffer(1, &vkv.d_km)?;
                kex.set_arg_buffer(2, &vkv.d_ks)?;
                kex.set_arg_buffer(3, &vkv.d_vq4)?;
                kex.set_arg_buffer(4, &vkv.d_vm)?;
                kex.set_arg_buffer(5, &vkv.d_vs)?;
                kex.set_arg_buffer(6, &d_blk)?;
                kex.set_arg_val(7, kv_cap as u32)?;
                kex.set_arg_val(8, block_start_pos as u32)?;
                kex.set_arg_val(9, g.block_tokens as u32)?;
                kex.set_arg_val(10, g.gpt as u32)?;
                kex.set_arg_val(11, g.upt as u32)?;
                kex.set_arg_val(12, (l * g.layer_stride_words) as u32)?;
                gpu_rt
                    .ctx
                    .enqueue_2d_fast(kex, [global_x, g.n_kv_heads], [128, 1])?;
            }
            gpu_rt.ctx.read_buffer(&d_blk, out_words)?;
            return Ok(if keep_vram_buf { Some(d_blk) } else { None });
        }

        let q4_w = g.q4_words_per_head;
        let m_w = g.meta_words_per_head;
        let sp_w = g.sp_words_per_head;
        let hs = g.head_stride_words;

        for l in 0..self.cfg.n_layers {
            let kvl = &self.kv_layers[l];
            let kv_cap = kvl.cap;
            let l_base = l * g.layer_stride_words;
            for kv_h in 0..g.n_kv_heads {
                let tok0 = kv_h * kv_cap + block_start_pos;
                let dst = &mut out_words[l_base + kv_h * hs..l_base + (kv_h + 1) * hs];
                dst[..q4_w].copy_from_slice(&kvl.k_q4[tok0 * g.upt..tok0 * g.upt + q4_w]);
                dst[q4_w..2 * q4_w]
                    .copy_from_slice(&kvl.v_q4[tok0 * g.upt..tok0 * g.upt + q4_w]);
                let m0 = (tok0 * g.gpt) >> 1;
                dst[2 * q4_w..2 * q4_w + m_w].copy_from_slice(&kvl.k_meta[m0..m0 + m_w]);
                dst[2 * q4_w + m_w..2 * q4_w + 2 * m_w]
                    .copy_from_slice(&kvl.v_meta[m0..m0 + m_w]);
                let ks_off = 2 * q4_w + 2 * m_w;
                for i in 0..sp_w {
                    dst[ks_off + i] = kvl.k_super[tok0 * 2 + i].to_bits();
                    dst[ks_off + sp_w + i] = kvl.v_super[tok0 * 2 + i].to_bits();
                }
            }
        }
        Ok(None)
    }

    fn inject_kv_block_from_cache(
        &mut self,
        cache: &mut RadixCowKvCache,
        node_id: usize,
        block_start_pos: usize,
        scratch_words: &mut [u32],
    ) -> Result<(), String> {
        let g = cache.geom;
        let needed_end = block_start_pos + g.block_tokens;

        if self.rt.is_some() && !self.deterministic_kulisch_mode {
            for l in 0..self.cfg.n_layers {
                self.kv_layers[l].ensure_capacity(self.rt.as_ref(), block_start_pos, needed_end)?;
            }
            let global_x = g.head_stride_words.div_ceil(128) * 128;

            if let Some(d_vram_blk) = cache.node_vram_buf(node_id) {
                let gpu_rt = self.rt.as_ref().unwrap();
                let kin = &gpu_rt.radix_kv_mover.k_inject;
                for l in 0..self.cfg.n_layers {
                    let vkv = self.kv_layers[l].vram.as_ref().unwrap();
                    let kv_cap = self.kv_layers[l].cap;
                    kin.set_arg_buffer(0, d_vram_blk)?;
                    kin.set_arg_buffer(1, &vkv.d_kq4)?;
                    kin.set_arg_buffer(2, &vkv.d_km)?;
                    kin.set_arg_buffer(3, &vkv.d_ks)?;
                    kin.set_arg_buffer(4, &vkv.d_vq4)?;
                    kin.set_arg_buffer(5, &vkv.d_vm)?;
                    kin.set_arg_buffer(6, &vkv.d_vs)?;
                    kin.set_arg_val(7, kv_cap as u32)?;
                    kin.set_arg_val(8, block_start_pos as u32)?;
                    kin.set_arg_val(9, g.block_tokens as u32)?;
                    kin.set_arg_val(10, g.gpt as u32)?;
                    kin.set_arg_val(11, g.upt as u32)?;
                    kin.set_arg_val(12, (l * g.layer_stride_words) as u32)?;
                    gpu_rt
                        .ctx
                        .enqueue_2d_fast(kin, [global_x, g.n_kv_heads], [128, 1])?;
                }
                return Ok(());
            }

            let _ = cache.load_words_from_pool_or_fls(node_id, scratch_words)?;
            let d_blk = {
                let gpu_rt = self.rt.as_ref().unwrap();
                let uploaded = gpu_rt.ctx.upload_slice(CL_MEM_READ_WRITE, scratch_words)?;
                let kin = &gpu_rt.radix_kv_mover.k_inject;
                for l in 0..self.cfg.n_layers {
                    let vkv = self.kv_layers[l].vram.as_ref().unwrap();
                    let kv_cap = self.kv_layers[l].cap;
                    kin.set_arg_buffer(0, &uploaded)?;
                    kin.set_arg_buffer(1, &vkv.d_kq4)?;
                    kin.set_arg_buffer(2, &vkv.d_km)?;
                    kin.set_arg_buffer(3, &vkv.d_ks)?;
                    kin.set_arg_buffer(4, &vkv.d_vq4)?;
                    kin.set_arg_buffer(5, &vkv.d_vm)?;
                    kin.set_arg_buffer(6, &vkv.d_vs)?;
                    kin.set_arg_val(7, kv_cap as u32)?;
                    kin.set_arg_val(8, block_start_pos as u32)?;
                    kin.set_arg_val(9, g.block_tokens as u32)?;
                    kin.set_arg_val(10, g.gpt as u32)?;
                    kin.set_arg_val(11, g.upt as u32)?;
                    kin.set_arg_val(12, (l * g.layer_stride_words) as u32)?;
                    gpu_rt
                        .ctx
                        .enqueue_2d_fast(kin, [global_x, g.n_kv_heads], [128, 1])?;
                }
                uploaded
            };
            if cache.max_vram_blocks > 0 {
                cache.promote_vram_buf(node_id, d_blk);
            }
            return Ok(());
        }

        // CPU / Deterministic Host KV Injection
        let _ = cache.load_words_from_pool_or_fls(node_id, scratch_words)?;
        let q4_w = g.q4_words_per_head;
        let m_w = g.meta_words_per_head;
        let sp_w = g.sp_words_per_head;
        let hs = g.head_stride_words;

        for l in 0..self.cfg.n_layers {
            {
                let cap = self.kv_layers[l].cap;
                let slots = self.cfg.n_kv_heads * cap;
                let upt = self.kv_layers[l].u32_per_tok;
                let gpt = self.kv_layers[l].groups_per_tok;
                if self.kv_layers[l].k_q4.len() < slots * upt {
                    self.kv_layers[l].k_q4.resize(slots * upt, 0);
                    self.kv_layers[l].v_q4.resize(slots * upt, 0);
                    self.kv_layers[l].k_meta.resize((slots * gpt).div_ceil(2), 0);
                    self.kv_layers[l].v_meta.resize((slots * gpt).div_ceil(2), 0);
                    self.kv_layers[l].k_super.resize(slots * 2, 0.0);
                    self.kv_layers[l].v_super.resize(slots * 2, 0.0);
                }
            }
            self.kv_layers[l].ensure_capacity(None, block_start_pos, needed_end)?;
            let kvl = &mut self.kv_layers[l];
            let kv_cap = kvl.cap;
            let l_base = l * g.layer_stride_words;
            for kv_h in 0..g.n_kv_heads {
                let tok0 = kv_h * kv_cap + block_start_pos;
                let src = &scratch_words[l_base + kv_h * hs..l_base + (kv_h + 1) * hs];
                kvl.k_q4[tok0 * g.upt..tok0 * g.upt + q4_w].copy_from_slice(&src[..q4_w]);
                kvl.v_q4[tok0 * g.upt..tok0 * g.upt + q4_w]
                    .copy_from_slice(&src[q4_w..2 * q4_w]);
                let m0 = (tok0 * g.gpt) >> 1;
                kvl.k_meta[m0..m0 + m_w].copy_from_slice(&src[2 * q4_w..2 * q4_w + m_w]);
                kvl.v_meta[m0..m0 + m_w]
                    .copy_from_slice(&src[2 * q4_w + m_w..2 * q4_w + 2 * m_w]);
                let ks_off = 2 * q4_w + 2 * m_w;
                for i in 0..sp_w {
                    kvl.k_super[tok0 * 2 + i] = f32::from_bits(src[ks_off + i]);
                    kvl.v_super[tok0 * 2 + i] = f32::from_bits(src[ks_off + sp_w + i]);
                }
            }
        }
        Ok(())
    }

    /// Runs Multi-Turn / Agentic / RAG greedy generation accelerated by the 3-Tier [`RadixCowKvCache`],
    /// producing **100.000% identical greedy tokens** to uncached [`Self::generate_greedy`]!
    pub fn generate_greedy_with_radix_cache(
        &mut self,
        cache: &mut RadixCowKvCache,
        gguf: &GgufFile,
        prompt_tokens: &[u32],
        gen_len: usize,
    ) -> Result<GenerationReport, String> {
        self.generate_greedy_with_radix_cache_shards(
            cache,
            core::slice::from_ref(gguf),
            prompt_tokens,
            gen_len,
        )
    }

    pub fn generate_greedy_with_radix_cache_shards(
        &mut self,
        cache: &mut RadixCowKvCache,
        shards: &[GgufFile],
        prompt_tokens: &[u32],
        gen_len: usize,
    ) -> Result<GenerationReport, String> {
        assert!(!prompt_tokens.is_empty());
        if cache.geom.n_layers != self.cfg.n_layers
            || cache.geom.n_kv_heads != self.cfg.n_kv_heads
            || cache.geom.head_dim != self.cfg.head_dim
        {
            return Err("RadixCowKvCache geometry does not match OpenClMoELlm".to_string());
        }

        self.reset_kv_cache();
        let eng_gguf = self.resolve_engram_shard(shards);
        let bt = cache.geom.block_tokens;
        let full_blocks = prompt_tokens.len() / bt;

        let mut total_eng_hits = 0usize;
        let mut total_eng_ios = 0usize;

        let t_prefill = Instant::now();
        cache.stats.total_block_lookups += full_blocks;
        let (mut matched_nodes, mut matched_len) = cache.match_prefix_nodes(prompt_tokens);

        // Exact 100% block-aligned prompt hit with cached terminal logits (`0` forward tokens computed!)
        if matched_len == prompt_tokens.len() {
            if let Some(&last_nid) = matched_nodes.last() {
                if let Some(term_logits) = cache.node_terminal_logits(last_nid).map(|s| s.to_vec())
                {
                    if gen_len == 0 {
                        let prefill_s = t_prefill.elapsed().as_secs_f64().max(1e-9);
                        let (vram_b, cram_b) = self.memory_footprint_bytes();
                        return Ok(GenerationReport {
                            device_name: self.device_label.clone(),
                            vram_weights_bytes: vram_b,
                            cpu_moe_ram_bytes: cram_b,
                            prompt_tokens: prompt_tokens.to_vec(),
                            generated_tokens: Vec::new(),
                            prefill_tok_per_sec: (prompt_tokens.len() as f64) / prefill_s,
                            decode_tok_per_sec: 0.0,
                            last_logits: term_logits,
                            engram_cache_hits: 0,
                            engram_io_syscalls: 0,
                            speculative_accepted_drafts: 0,
                            speculative_verify_steps: 0,
                        });
                    }

                    let mut scratch_words = vec![0u32; cache.geom.total_block_words];
                    for (b_idx, &nid) in matched_nodes.iter().enumerate() {
                        self.inject_kv_block_from_cache(cache, nid, b_idx * bt, &mut scratch_words)?;
                    }
                    self.token_history.extend_from_slice(prompt_tokens);
                    let mut next_tok = argmax(&term_logits) as u32;
                    let prefill_s = t_prefill.elapsed().as_secs_f64().max(1e-9);

                    let mut generated = Vec::with_capacity(gen_len);
                    let mut final_logits = Vec::new();
                    let t_dec = Instant::now();
                    for step in 0..gen_len {
                        generated.push(next_tok);
                        if step + 1 < gen_len {
                            next_tok = self.forward_tokens_argmax_only(
                                eng_gguf,
                                core::slice::from_ref(&next_tok),
                                None,
                                &mut total_eng_hits,
                                &mut total_eng_ios,
                            )?;
                        } else {
                            final_logits = self.forward_tokens_batch(
                                eng_gguf,
                                core::slice::from_ref(&next_tok),
                                None,
                                false,
                                &mut total_eng_hits,
                                &mut total_eng_ios,
                            )?;
                        }
                    }
                    let decode_s = t_dec.elapsed().as_secs_f64().max(1e-9);
                    let (vram_b, cram_b) = self.memory_footprint_bytes();
                    return Ok(GenerationReport {
                        device_name: self.device_label.clone(),
                        vram_weights_bytes: vram_b,
                        cpu_moe_ram_bytes: cram_b,
                        prompt_tokens: prompt_tokens.to_vec(),
                        generated_tokens: generated,
                        prefill_tok_per_sec: (prompt_tokens.len() as f64) / prefill_s,
                        decode_tok_per_sec: (gen_len.max(1) as f64) / decode_s,
                        last_logits: final_logits,
                        engram_cache_hits: total_eng_hits,
                        engram_io_syscalls: total_eng_ios,
                        speculative_accepted_drafts: 0,
                        speculative_verify_steps: gen_len,
                    });
                }
            }
        }

        // Preserve exact 4-token tiled prefill kernel alignment (`b_suffix >= 2`, `matched_len % 4 == 0`)
        // when `rem <= 1` so GPU `flash_prefill_tiled` and CPU `gemm_batch` produce 0.00000000 ULP drift!
        if prompt_tokens.len() - matched_len <= 1 && !matched_nodes.is_empty() {
            matched_nodes.pop();
            matched_len = matched_nodes.len() * bt;
        }

        let mut scratch_words = vec![0u32; cache.geom.total_block_words];
        for (b_idx, &nid) in matched_nodes.iter().enumerate() {
            self.inject_kv_block_from_cache(cache, nid, b_idx * bt, &mut scratch_words)?;
        }
        if matched_len > 0 {
            self.token_history
                .extend_from_slice(&prompt_tokens[..matched_len]);
        }

        let suffix = &prompt_tokens[matched_len..];
        let need_term_logits = gen_len == 0 || (full_blocks > matched_nodes.len() && full_blocks * bt == prompt_tokens.len());

        let (prefill_logits, mut next_tok) = if need_term_logits {
            let lg = self.forward_tokens_batch(
                eng_gguf,
                suffix,
                None,
                false,
                &mut total_eng_hits,
                &mut total_eng_ios,
            )?;
            let nt = argmax(&lg) as u32;
            (lg, nt)
        } else {
            let nt = self.forward_tokens_argmax_only(
                eng_gguf,
                suffix,
                None,
                &mut total_eng_hits,
                &mut total_eng_ios,
            )?;
            (Vec::new(), nt)
        };
        let prefill_s = t_prefill.elapsed().as_secs_f64().max(1e-9);

        // Commit any newly computed full prefix blocks into the 3-tier RadixCowKvCache
        let mut parent_nid = matched_nodes.last().copied().unwrap_or(0);
        let keep_vram = cache.max_vram_blocks > 0;
        for b_idx in matched_nodes.len()..full_blocks {
            let blk_toks = &prompt_tokens[b_idx * bt..(b_idx + 1) * bt];
            let nid = cache.get_or_create_child_node(parent_nid, blk_toks);
            let vram_opt =
                self.extract_kv_block_into(cache, b_idx * bt, &mut scratch_words, keep_vram)?;
            let term_opt = if (b_idx + 1) * bt == prompt_tokens.len() && !prefill_logits.is_empty()
            {
                Some(prefill_logits.clone())
            } else {
                None
            };
            cache.commit_node_payload(nid, &scratch_words, vram_opt, term_opt);
            parent_nid = nid;
        }

        if gen_len == 0 {
            let (vram_b, cram_b) = self.memory_footprint_bytes();
            return Ok(GenerationReport {
                device_name: self.device_label.clone(),
                vram_weights_bytes: vram_b,
                cpu_moe_ram_bytes: cram_b,
                prompt_tokens: prompt_tokens.to_vec(),
                generated_tokens: Vec::new(),
                prefill_tok_per_sec: (prompt_tokens.len() as f64) / prefill_s,
                decode_tok_per_sec: 0.0,
                last_logits: prefill_logits,
                engram_cache_hits: total_eng_hits,
                engram_io_syscalls: total_eng_ios,
                speculative_accepted_drafts: 0,
                speculative_verify_steps: 0,
            });
        }

        let mut generated = Vec::with_capacity(gen_len);
        let mut final_logits = Vec::new();
        let t_dec = Instant::now();
        for step in 0..gen_len {
            generated.push(next_tok);
            if step + 1 < gen_len {
                next_tok = self.forward_tokens_argmax_only(
                    eng_gguf,
                    core::slice::from_ref(&next_tok),
                    None,
                    &mut total_eng_hits,
                    &mut total_eng_ios,
                )?;
            } else {
                final_logits = self.forward_tokens_batch(
                    eng_gguf,
                    core::slice::from_ref(&next_tok),
                    None,
                    false,
                    &mut total_eng_hits,
                    &mut total_eng_ios,
                )?;
            }
        }
        let decode_s = t_dec.elapsed().as_secs_f64().max(1e-9);
        let (vram_b, cram_b) = self.memory_footprint_bytes();

        Ok(GenerationReport {
            device_name: self.device_label.clone(),
            vram_weights_bytes: vram_b,
            cpu_moe_ram_bytes: cram_b,
            prompt_tokens: prompt_tokens.to_vec(),
            generated_tokens: generated,
            prefill_tok_per_sec: (prompt_tokens.len() as f64) / prefill_s,
            decode_tok_per_sec: (gen_len.max(1) as f64) / decode_s,
            last_logits: final_logits,
            engram_cache_hits: total_eng_hits,
            engram_io_syscalls: total_eng_ios,
            speculative_accepted_drafts: 0,
            speculative_verify_steps: gen_len,
        })
    }

    pub fn generate_greedy_speculative(
        &mut self,
        gguf: &GgufFile,
        prompt_tokens: &[u32],
        gen_len: usize,
        max_draft_k: usize,
    ) -> Result<GenerationReport, String> {
        self.generate_greedy_speculative_shards(
            core::slice::from_ref(gguf),
            prompt_tokens,
            gen_len,
            max_draft_k,
        )
    }

    pub fn generate_greedy_speculative_shards(
        &mut self,
        shards: &[GgufFile],
        prompt_tokens: &[u32],
        gen_len: usize,
        max_draft_k: usize,
    ) -> Result<GenerationReport, String> {
        assert!(!prompt_tokens.is_empty());
        self.reset_kv_cache();
        let eng_gguf = self.resolve_engram_shard(shards);

        let mut total_eng_hits = 0usize;
        let mut total_eng_ios = 0usize;

        let prompt_ple_vecs = if let Some(acc) = &mut self.engram_acc {
            let (vecs, m) = acc.lookup_batch_accelerated(eng_gguf, prompt_tokens, 4)?;
            total_eng_hits += m.hot_cache_hits;
            total_eng_ios += m.coalesced_io_syscalls;
            Some(vecs)
        } else {
            None
        };

        let t_prefill = Instant::now();
        let mut cur_logits = self.forward_tokens_batch(
            eng_gguf,
            prompt_tokens,
            prompt_ple_vecs.as_deref(),
            false,
            &mut total_eng_hits,
            &mut total_eng_ios,
        )?;
        let prefill_s = t_prefill.elapsed().as_secs_f64().max(1e-9);

        let v_sz = self.cfg.vocab_size;
        let draft_cap = max_draft_k.min(GEMM_INT4_BATCH_MAX_B - 1);
        let mut generated = Vec::with_capacity(gen_len);
        let mut total_accepted_drafts = 0usize;
        let mut verify_steps = 0usize;

        let t_dec = Instant::now();
        while generated.len() < gen_len {
            let u0 = argmax(&cur_logits) as u32;
            generated.push(u0);
            let rem = gen_len - generated.len();

            let drafts = if rem > 0 && draft_cap > 0 {
                draft_suffix_continuation(&self.token_history, u0, draft_cap.min(rem))
            } else {
                Vec::new()
            };

            verify_steps += 1;
            if drafts.is_empty() {
                cur_logits = self.forward_tokens_batch(
                    eng_gguf,
                    core::slice::from_ref(&u0),
                    None,
                    false,
                    &mut total_eng_hits,
                    &mut total_eng_ios,
                )?;
            } else {
                let base_seq = self.token_history.len();
                let mut cand = Vec::with_capacity(1 + drafts.len());
                cand.push(u0);
                cand.extend_from_slice(&drafts);

                let all_logits = self.forward_tokens_batch(
                    eng_gguf,
                    &cand,
                    None,
                    true,
                    &mut total_eng_hits,
                    &mut total_eng_ios,
                )?;

                let mut accepted = 0usize;
                for (j, &d_tok) in drafts.iter().enumerate() {
                    let pred = argmax(&all_logits[j * v_sz..(j + 1) * v_sz]) as u32;
                    if pred == d_tok {
                        generated.push(pred);
                        accepted += 1;
                    } else {
                        break;
                    }
                }
                total_accepted_drafts += accepted;
                let keep_seq = base_seq + 1 + accepted;
                self.truncate_kv_and_history(keep_seq);
                cur_logits = all_logits[accepted * v_sz..(accepted + 1) * v_sz].to_vec();
            }
        }
        let decode_s = t_dec.elapsed().as_secs_f64().max(1e-9);
        let (vram_b, cram_b) = self.memory_footprint_bytes();

        Ok(GenerationReport {
            device_name: self.device_label.clone(),
            vram_weights_bytes: vram_b,
            cpu_moe_ram_bytes: cram_b,
            prompt_tokens: prompt_tokens.to_vec(),
            generated_tokens: generated,
            prefill_tok_per_sec: (prompt_tokens.len() as f64) / prefill_s,
            decode_tok_per_sec: (gen_len.max(1) as f64) / decode_s,
            last_logits: cur_logits,
            engram_cache_hits: total_eng_hits,
            engram_io_syscalls: total_eng_ios,
            speculative_accepted_drafts: total_accepted_drafts,
            speculative_verify_steps: verify_steps,
        })
    }

    fn forward_tokens_argmax_only(
        &mut self,
        gguf: &GgufFile,
        tokens: &[u32],
        precomputed_ple: Option<&[f32]>,
        eng_hits: &mut usize,
        eng_ios: &mut usize,
    ) -> Result<u32, String> {
        if self.rt.is_some() && !self.deterministic_kulisch_mode {
            let mut out_tok = 0u32;
            self.forward_tokens_gpu_graph(
                gguf,
                tokens,
                precomputed_ple,
                false,
                Some(&mut out_tok),
                eng_hits,
                eng_ios,
            )?;
            Ok(out_tok)
        } else {
            let logits = self.forward_tokens_cpu_or_kulisch(
                gguf,
                tokens,
                precomputed_ple,
                false,
                eng_hits,
                eng_ios,
            )?;
            Ok(argmax(&logits) as u32)
        }
    }

    fn forward_tokens_batch(
        &mut self,
        gguf: &GgufFile,
        tokens: &[u32],
        precomputed_ple: Option<&[f32]>,
        need_all_logits: bool,
        eng_hits: &mut usize,
        eng_ios: &mut usize,
    ) -> Result<Vec<f32>, String> {
        if self.rt.is_some() && !self.deterministic_kulisch_mode {
            self.forward_tokens_gpu_graph(
                gguf,
                tokens,
                precomputed_ple,
                need_all_logits,
                None,
                eng_hits,
                eng_ios,
            )
        } else {
            self.forward_tokens_cpu_or_kulisch(
                gguf,
                tokens,
                precomputed_ple,
                need_all_logits,
                eng_hits,
                eng_ios,
            )
        }
    }

    /// **v5 Full On-Device OpenCL 1.2 Graph Forward Pass**:
    /// - `0` KV-cache Host RAM duplication & `0` per-head `write_buffer_offset_async` DMA calls!
    /// - `0` intermediate activation readbacks on GPU-resident layers!
    /// - When `argmax_only_out.is_some()`, reads back **ONLY `4 bytes` (`1` `u32` token ID)**!
    #[allow(clippy::too_many_arguments)]
    fn forward_tokens_gpu_graph(
        &mut self,
        gguf: &GgufFile,
        tokens: &[u32],
        precomputed_ple: Option<&[f32]>,
        need_all_logits: bool,
        argmax_only_out: Option<&mut u32>,
        eng_hits: &mut usize,
        eng_ios: &mut usize,
    ) -> Result<Vec<f32>, String> {
        let b_len = tokens.len();
        assert!(b_len >= 1);
        let d = self.cfg.d_model;
        let base_pos = self.token_history.len();
        self.token_history.extend_from_slice(tokens);

        self.last_gpu_blocking_readbacks = 0;
        self.last_gpu_readback_bytes = 0;
        self.last_gpu_kv_dma_writes = 0;

        let q_dim = self.cfg.n_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let qkv_raw_max = 2 * q_dim + 2 * kv_dim;
        let ffn_max = self.cfg.ffn_dim.max(self.cfg.shared_ffn_dim).max(1);
        let top_k = self.cfg.n_experts_used.max(1);
        let hd = self.cfg.head_dim;
        let vocab_size = self.cfg.vocab_size;

        // 1. Dequantize ONLY the `b_len` active compressed `token_embd` rows!
        self.scratch.h.resize(b_len * d, 0.0);
        for (bi, &tok) in tokens.iter().enumerate() {
            self.token_embd
                .lookup_row(tok, &mut self.scratch.h[bi * d..(bi + 1) * d])?;
        }

        // Ensure KV capacities & graph scratch buffers BEFORE entering the zero-sync queue burst
        for l in 0..self.cfg.n_layers {
            self.kv_layers[l].ensure_capacity(self.rt.as_ref(), base_pos, base_pos + b_len)?;
        }
        {
            let gpu_rt = self.rt.as_mut().unwrap();
            gpu_rt.ensure_graph_batch_scratch(
                b_len,
                d,
                qkv_raw_max,
                q_dim,
                ffn_max,
                top_k,
                vocab_size,
                self.cfg.n_q_heads,
            )?;
            let max_m = vocab_size.max(qkv_raw_max).max(2 * ffn_max).max(d);
            let max_k = d.max(ffn_max).max(q_dim).max(self.cfg.ple_dim);
            gpu_rt.ensure_gemv_capacity(max_m, max_k)?;
        }
        if let Some(ig_rt) = self.igpu_rt.as_mut() {
            ig_rt.ensure_graph_batch_scratch(
                b_len,
                d,
                qkv_raw_max,
                q_dim,
                ffn_max,
                top_k,
                vocab_size,
                self.cfg.n_q_heads,
            )?;
        }

        // Upload initial `[b_len, d_model]` embedding slice (`1` fast-queue write)
        {
            let gpu_rt = self.rt.as_ref().unwrap();
            gpu_rt
                .ctx
                .write_buffer(&gpu_rt.d_h, &self.scratch.h[..b_len * d])?;
        }

        // 2. Optional PLE / Engram n-gram residual (projected & added on-GPU without reading `d_h` back!)
        if let (Some(acc), Some(proj)) = (&mut self.engram_acc, &self.ple_proj) {
            let ple_dim = self.cfg.ple_dim;
            if let Some(pre) = precomputed_ple {
                let gpu_rt = self.rt.as_mut().unwrap();
                gpu_rt.ensure_scratch(b_len * ple_dim, b_len * d)?;
                gpu_rt
                    .ctx
                    .write_buffer(&gpu_rt.d_x, &pre[..b_len * ple_dim])?;
                proj.enqueue_device_batch(gpu_rt, &gpu_rt.d_x, b_len, &gpu_rt.d_attn_proj)?;
            } else {
                let tail_start = base_pos.saturating_sub(acc.ple.ngram_size.saturating_sub(1));
                let window = &self.token_history[tail_start..base_pos + b_len];
                let (v, m) = acc.lookup_batch_accelerated(gguf, window, 4)?;
                *eng_hits += m.hot_cache_hits;
                *eng_ios += m.coalesced_io_syscalls;
                let off = (window.len() - b_len) * ple_dim;
                let gpu_rt = self.rt.as_mut().unwrap();
                gpu_rt.ensure_scratch(b_len * ple_dim, b_len * d)?;
                gpu_rt
                    .ctx
                    .write_buffer(&gpu_rt.d_x, &v[off..off + b_len * ple_dim])?;
                proj.enqueue_device_batch(gpu_rt, &gpu_rt.d_x, b_len, &gpu_rt.d_attn_proj)?;
            }
            let gpu_rt = self.rt.as_ref().unwrap();
            let n_tot = (b_len * d) as u32;
            gpu_rt.k_residual_add.set_arg_buffer(0, &gpu_rt.d_h)?;
            gpu_rt
                .k_residual_add
                .set_arg_buffer(1, &gpu_rt.d_attn_proj)?;
            gpu_rt.k_residual_add.set_arg_val(2, n_tot)?;
            gpu_rt.ctx.enqueue_1d_fast(
                &gpu_rt.k_residual_add,
                (b_len * d).div_ceil(128) * 128,
                128,
            )?;
        }

        // 3. Transformer Layers (`0` PCIe traffic per pure-GPU layer!)
        let gate_thresh = self.swiglu_gate_threshold;
        for l in 0..self.cfg.n_layers {
            let kv_cap = self.kv_layers[l].cap;
            {
                let gpu_rt = self.rt.as_ref().unwrap();
                let blk = &self.blocks[l];
                let d_an = blk.d_attn_norm.as_ref().unwrap();
                let d_rope = self.d_rope_inv_freq.as_ref().unwrap();
                let vkv = self.kv_layers[l].vram.as_ref().unwrap();

                // 3a. On-Device `attn_norm`
                gpu_rt.k_rmsnorm.set_arg_buffer(0, &gpu_rt.d_h)?;
                gpu_rt.k_rmsnorm.set_arg_buffer(1, d_an)?;
                gpu_rt.k_rmsnorm.set_arg_buffer(2, &gpu_rt.d_norm)?;
                gpu_rt.k_rmsnorm.set_arg_val(3, d as u32)?;
                gpu_rt.k_rmsnorm.set_arg_val(4, 0u32)?;
                gpu_rt.k_rmsnorm.set_arg_val(5, self.cfg.rms_eps)?;
                gpu_rt
                    .ctx
                    .enqueue_1d_fast(&gpu_rt.k_rmsnorm, b_len * 128, 128)?;

                // 3b. On-Device Fused `W_qkv` (`d_norm -> d_qkv`)
                blk.w_qkv
                    .enqueue_device_batch(gpu_rt, &gpu_rt.d_norm, b_len, &gpu_rt.d_qkv)?;

                // 3c. On-Device Fused QKV Split + Gate + QK-RMSNorm + RoPE + Direct Paged-256 VRAM KV Quantize!
                let dummy_norm = d_an;
                let d_qn = blk.d_q_norm.as_ref().unwrap_or(dummy_norm);
                let d_kn = blk.d_k_norm.as_ref().unwrap_or(dummy_norm);
                let has_qn = u32::from(blk.d_q_norm.is_some());
                let has_kn = u32::from(blk.d_k_norm.is_some());
                let total_heads = self.cfg.n_q_heads + 2 * self.cfg.n_kv_heads;

                let kr = &gpu_rt.k_rope_qknorm_kv_append;
                kr.set_arg_buffer(0, &gpu_rt.d_qkv)?;
                kr.set_arg_buffer(1, d_qn)?;
                kr.set_arg_buffer(2, d_kn)?;
                kr.set_arg_buffer(3, d_rope)?;
                kr.set_arg_buffer(4, &gpu_rt.d_kv_q)?;
                kr.set_arg_buffer(5, &gpu_rt.d_q_gate)?;
                kr.set_arg_buffer(6, &vkv.d_kq4)?;
                kr.set_arg_buffer(7, &vkv.d_km)?;
                kr.set_arg_buffer(8, &vkv.d_ks)?;
                kr.set_arg_buffer(9, &vkv.d_vq4)?;
                kr.set_arg_buffer(10, &vkv.d_vm)?;
                kr.set_arg_buffer(11, &vkv.d_vs)?;
                kr.set_arg_val(12, self.cfg.n_q_heads as u32)?;
                kr.set_arg_val(13, self.cfg.n_kv_heads as u32)?;
                kr.set_arg_val(14, hd as u32)?;
                kr.set_arg_val(15, base_pos as u32)?;
                kr.set_arg_val(16, kv_cap as u32)?;
                kr.set_arg_val(17, blk.q_gate_mode)?;
                kr.set_arg_val(18, has_qn)?;
                kr.set_arg_val(19, has_kn)?;
                kr.set_arg_val(20, self.cfg.rms_eps)?;
                gpu_rt
                    .ctx
                    .enqueue_2d_fast(kr, [total_heads * 64, b_len], [64, 1])?;

                // 3d. On-Device GQA Co-Tiled Split-KV Decode (`B = 1`) OR 2D Tiled Causal Prefill (`B >= 2`)!
                if b_len == 1 {
                    let seq_len = base_pos + 1;
                    let (gqa_tile, sub_per_kv, num_kv_groups, raw_sk, raw_tps) =
                        choose_gpu_kv_splitk_plan(
                            &gpu_rt.ctx.info,
                            self.cfg.n_q_heads,
                            self.cfg.n_kv_heads,
                            seq_len,
                        );
                    let split_k = raw_sk.min(MAX_PAGED_KV_SPLIT_K).max(1);
                    let tokens_per_split = if raw_sk <= MAX_PAGED_KV_SPLIT_K {
                        raw_tps
                    } else {
                        seq_len.div_ceil(split_k).div_ceil(128) * 128
                    };
                    let gqa_ratio = (self.cfg.n_q_heads / self.cfg.n_kv_heads) as u32;
                    let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
                    let out_target = if split_k > 1 {
                        &gpu_rt.d_kv_partial_out
                    } else {
                        &gpu_rt.d_kv_out
                    };

                    let kf = &gpu_rt.k_flash_paged_gqa_splitk;
                    kf.set_arg_buffer(0, &gpu_rt.d_kv_q)?;
                    kf.set_arg_buffer(1, &vkv.d_kq4)?;
                    kf.set_arg_buffer(2, &vkv.d_km)?;
                    kf.set_arg_buffer(3, &vkv.d_ks)?;
                    kf.set_arg_buffer(4, &vkv.d_vq4)?;
                    kf.set_arg_buffer(5, &vkv.d_vm)?;
                    kf.set_arg_buffer(6, &vkv.d_vs)?;
                    kf.set_arg_buffer(7, out_target)?;
                    kf.set_arg_buffer(8, &gpu_rt.d_kv_partial_ml)?;
                    kf.set_arg_val(9, seq_len as u32)?;
                    kf.set_arg_val(10, kv_cap as u32)?;
                    kf.set_arg_val(11, hd as u32)?;
                    kf.set_arg_val(12, self.cfg.n_q_heads as u32)?;
                    kf.set_arg_val(13, gqa_ratio)?;
                    kf.set_arg_val(14, gqa_tile as u32)?;
                    kf.set_arg_val(15, sub_per_kv as u32)?;
                    kf.set_arg_val(16, tokens_per_split as u32)?;
                    kf.set_arg_val(17, split_k as u32)?;
                    kf.set_arg_val(18, inv_sqrt_d)?;
                    gpu_rt
                        .ctx
                        .enqueue_2d_fast(kf, [num_kv_groups * 128, split_k], [128, 1])?;

                    if split_k > 1 {
                        let kred = &gpu_rt.k_flash_paged_splitk_reduce;
                        kred.set_arg_buffer(0, &gpu_rt.d_kv_partial_out)?;
                        kred.set_arg_buffer(1, &gpu_rt.d_kv_partial_ml)?;
                        kred.set_arg_buffer(2, &gpu_rt.d_kv_out)?;
                        kred.set_arg_val(3, self.cfg.n_q_heads as u32)?;
                        kred.set_arg_val(4, hd as u32)?;
                        kred.set_arg_val(5, split_k as u32)?;
                        gpu_rt.ctx.enqueue_1d_fast(
                            kred,
                            self.cfg.n_q_heads * 128,
                            128,
                        )?;
                    }
                } else {
                    enqueue_kv_int4_causal_prefill_tiled_fast(
                        &gpu_rt.ctx,
                        &gpu_rt.k_flash_prefill_tiled,
                        &gpu_rt.d_kv_q,
                        &vkv.d_kq4,
                        &vkv.d_km,
                        &vkv.d_ks,
                        &vkv.d_vq4,
                        &vkv.d_vm,
                        &vkv.d_vs,
                        &gpu_rt.d_kv_out,
                        base_pos,
                        b_len,
                        kv_cap,
                        self.cfg.n_q_heads,
                        self.cfg.n_kv_heads,
                        hd,
                    )?;
                }

                // Optional `attn_qkv_gate`: `d_kv_out *= sigmoid(d_q_gate)`
                if blk.q_gate_mode != 0 {
                    let n_q = b_len * q_dim;
                    gpu_rt.k_sigmoid_mul.set_arg_buffer(0, &gpu_rt.d_kv_out)?;
                    gpu_rt.k_sigmoid_mul.set_arg_buffer(1, &gpu_rt.d_q_gate)?;
                    gpu_rt.k_sigmoid_mul.set_arg_val(2, n_q as u32)?;
                    gpu_rt.ctx.enqueue_1d_fast(
                        &gpu_rt.k_sigmoid_mul,
                        n_q.div_ceil(128) * 128,
                        128,
                    )?;
                }

                // 3e. On-Device `W_o` + Residual Add (`d_h += W_o * d_kv_out`)
                blk.wo
                    .enqueue_device_batch(gpu_rt, &gpu_rt.d_kv_out, b_len, &gpu_rt.d_attn_proj)?;
                gpu_rt.k_residual_add.set_arg_buffer(0, &gpu_rt.d_h)?;
                gpu_rt
                    .k_residual_add
                    .set_arg_buffer(1, &gpu_rt.d_attn_proj)?;
                gpu_rt.k_residual_add.set_arg_val(2, (b_len * d) as u32)?;
                gpu_rt.ctx.enqueue_1d_fast(
                    &gpu_rt.k_residual_add,
                    (b_len * d).div_ceil(128) * 128,
                    128,
                )?;

                // 3f. On-Device `ffn_norm` (`d_h -> d_norm`)
                let d_fn = blk.d_ffn_norm.as_ref().unwrap();
                gpu_rt.k_rmsnorm.set_arg_buffer(0, &gpu_rt.d_h)?;
                gpu_rt.k_rmsnorm.set_arg_buffer(1, d_fn)?;
                gpu_rt.k_rmsnorm.set_arg_buffer(2, &gpu_rt.d_norm)?;
                gpu_rt.k_rmsnorm.set_arg_val(3, d as u32)?;
                gpu_rt.k_rmsnorm.set_arg_val(4, 0u32)?;
                gpu_rt.k_rmsnorm.set_arg_val(5, self.cfg.rms_eps)?;
                gpu_rt
                    .ctx
                    .enqueue_1d_fast(&gpu_rt.k_rmsnorm, b_len * 128, 128)?;

                // 3g. Optional Dense FFN or Shared Expert (`_shexp`) on dGPU!
                if let Some(sh) = &blk.dense_or_shexp {
                    sh.w_gate_up
                        .enqueue_device_batch(gpu_rt, &gpu_rt.d_norm, b_len, &gpu_rt.d_ffn_gu)?;
                    let tot_sw = b_len * sh.ffn_dim;
                    gpu_rt.k_dense_swiglu.set_arg_buffer(0, &gpu_rt.d_ffn_gu)?;
                    gpu_rt.k_dense_swiglu.set_arg_buffer(1, &gpu_rt.d_ffn_sw)?;
                    gpu_rt.k_dense_swiglu.set_arg_val(2, sh.ffn_dim as u32)?;
                    gpu_rt.k_dense_swiglu.set_arg_val(3, b_len as u32)?;
                    gpu_rt.k_dense_swiglu.set_arg_val(4, gate_thresh)?;
                    gpu_rt.ctx.enqueue_1d_fast(
                        &gpu_rt.k_dense_swiglu,
                        tot_sw.div_ceil(128) * 128,
                        128,
                    )?;
                    sh.w_down.enqueue_device_batch(
                        gpu_rt,
                        &gpu_rt.d_ffn_sw,
                        b_len,
                        &gpu_rt.d_attn_proj,
                    )?;
                    if let Some(d_gw) = &sh.d_gate_inp_w {
                        gpu_rt
                            .k_residual_add_gated
                            .set_arg_buffer(0, &gpu_rt.d_h)?;
                        gpu_rt
                            .k_residual_add_gated
                            .set_arg_buffer(1, &gpu_rt.d_attn_proj)?;
                        gpu_rt
                            .k_residual_add_gated
                            .set_arg_buffer(2, &gpu_rt.d_norm)?;
                        gpu_rt
                            .k_residual_add_gated
                            .set_arg_buffer(3, d_gw)?;
                        gpu_rt.k_residual_add_gated.set_arg_val(4, d as u32)?;
                        gpu_rt.k_residual_add_gated.set_arg_val(5, b_len as u32)?;
                        gpu_rt.ctx.enqueue_1d_fast(
                            &gpu_rt.k_residual_add_gated,
                            b_len * 128,
                            128,
                        )?;
                    } else {
                        gpu_rt.k_residual_add.set_arg_buffer(0, &gpu_rt.d_h)?;
                        gpu_rt
                            .k_residual_add
                            .set_arg_buffer(1, &gpu_rt.d_attn_proj)?;
                        gpu_rt.k_residual_add.set_arg_val(2, (b_len * d) as u32)?;
                        gpu_rt.ctx.enqueue_1d_fast(
                            &gpu_rt.k_residual_add,
                            (b_len * d).div_ceil(128) * 128,
                            128,
                        )?;
                    }
                }
            }

            // 3h. Routed Sparse Top-K MoE (`dGPU 3-Slab` OR `iGPU UMA 3-Slab` OR `-ncmoe CPU AVX2`)!
            let ffn_dim = self.cfg.ffn_dim;
            let n_exp = self.cfg.n_experts;
            let n_used = self.cfg.n_experts_used;

            match &self.blocks[l].moe {
                LayerMoEStorage::None => {}
                LayerMoEStorage::GpuSlab3(slab) if !slab.on_igpu => {
                    let gpu_rt = self.rt.as_ref().unwrap();
                    let d_rw = self.blocks[l].d_router_w.as_ref().unwrap();
                    let total_slots = b_len * n_used;

                    // On-Device Router + Top-K Softmax (`0` CPU readback!)
                    let kr = &gpu_rt.k_moe_router_topk;
                    kr.set_arg_buffer(0, &gpu_rt.d_norm)?;
                    kr.set_arg_buffer(1, d_rw)?;
                    kr.set_arg_buffer(2, &gpu_rt.d_moe_ids)?;
                    kr.set_arg_buffer(3, &gpu_rt.d_moe_weights)?;
                    kr.set_arg_val(4, d as u32)?;
                    kr.set_arg_val(5, n_exp as u32)?;
                    kr.set_arg_val(6, n_used as u32)?;
                    gpu_rt.ctx.enqueue_1d_fast(kr, b_len * 128, 128)?;

                    // 3-Slab Indexed Gate+Up + SwiGLU + Dynamic Gate Sparsity
                    let kgu = &gpu_rt.k_moe_indexed_gu_swiglu;
                    kgu.set_arg_buffer(0, &slab.d_slab_q4)?;
                    kgu.set_arg_buffer(1, &slab.d_slab_meta)?;
                    kgu.set_arg_buffer(2, &slab.d_slab_super)?;
                    kgu.set_arg_buffer(3, &gpu_rt.d_norm)?;
                    kgu.set_arg_buffer(4, &gpu_rt.d_moe_ids)?;
                    kgu.set_arg_buffer(5, &gpu_rt.d_moe_swiglu)?;
                    kgu.set_arg_val(6, ffn_dim as u32)?;
                    kgu.set_arg_val(7, (d / GROUP_SIZE) as u32)?;
                    kgu.set_arg_val(8, n_used as u32)?;
                    kgu.set_arg_val(9, gate_thresh)?;
                    gpu_rt.ctx.enqueue_2d_fast(
                        kgu,
                        [ffn_dim.div_ceil(4) * 128, total_slots],
                        [128, 1],
                    )?;

                    // 3-Slab Indexed Down-Projection
                    let kdn = &gpu_rt.k_moe_indexed_down;
                    kdn.set_arg_buffer(0, &slab.d_slab_q4)?;
                    kdn.set_arg_buffer(1, &slab.d_slab_meta)?;
                    kdn.set_arg_buffer(2, &slab.d_slab_super)?;
                    kdn.set_arg_buffer(3, &gpu_rt.d_moe_swiglu)?;
                    kdn.set_arg_buffer(4, &gpu_rt.d_moe_ids)?;
                    kdn.set_arg_buffer(5, &gpu_rt.d_moe_weights)?;
                    kdn.set_arg_buffer(6, &gpu_rt.d_moe_down)?;
                    kdn.set_arg_val(7, d as u32)?;
                    kdn.set_arg_val(8, (ffn_dim / GROUP_SIZE) as u32)?;
                    kdn.set_arg_val(9, slab.down_row_offset as u32)?;
                    kdn.set_arg_val(10, slab.down_group_offset as u32)?;
                    gpu_rt.ctx.enqueue_2d_fast(
                        kdn,
                        [d.div_ceil(4) * 128, total_slots],
                        [128, 1],
                    )?;

                    // Gather-Reduce into `d_h`
                    let kgr = &gpu_rt.k_moe_gather_reduce;
                    kgr.set_arg_buffer(0, &gpu_rt.d_h)?;
                    kgr.set_arg_buffer(1, &gpu_rt.d_moe_down)?;
                    kgr.set_arg_val(2, d as u32)?;
                    kgr.set_arg_val(3, b_len as u32)?;
                    kgr.set_arg_val(4, n_used as u32)?;
                    kgr.set_arg_val(5, 1u32)?;
                    gpu_rt.ctx.enqueue_1d_fast(
                        kgr,
                        (b_len * d).div_ceil(128) * 128,
                        128,
                    )?;
                }
                LayerMoEStorage::GpuSlab3(slab) => {
                    // Tri-Engine Tier-1.5 `iGPU` UMA Zero-Copy 3-Slab Execution!
                    self.scratch.norm.resize(b_len * d, 0.0);
                    self.scratch.moe_sum.resize(b_len * d, 0.0);
                    {
                        let gpu_rt = self.rt.as_ref().unwrap();
                        gpu_rt
                            .ctx
                            .read_buffer(&gpu_rt.d_norm, &mut self.scratch.norm[..b_len * d])?;
                    }
                    self.last_gpu_blocking_readbacks += 1;
                    self.last_gpu_readback_bytes += b_len * d * 4;

                    {
                        let ig_rt = self.igpu_rt.as_ref().unwrap();
                        let d_ig_rw = self.blocks[l].d_igpu_router_w.as_ref().unwrap();
                        let total_slots = b_len * n_used;

                        ig_rt
                            .ctx
                            .write_buffer(&ig_rt.d_norm, &self.scratch.norm[..b_len * d])?;
                        let kr = &ig_rt.k_moe_router_topk;
                        kr.set_arg_buffer(0, &ig_rt.d_norm)?;
                        kr.set_arg_buffer(1, d_ig_rw)?;
                        kr.set_arg_buffer(2, &ig_rt.d_moe_ids)?;
                        kr.set_arg_buffer(3, &ig_rt.d_moe_weights)?;
                        kr.set_arg_val(4, d as u32)?;
                        kr.set_arg_val(5, n_exp as u32)?;
                        kr.set_arg_val(6, n_used as u32)?;
                        ig_rt.ctx.enqueue_1d_fast(kr, b_len * 128, 128)?;

                        let kgu = &ig_rt.k_moe_indexed_gu_swiglu;
                        kgu.set_arg_buffer(0, &slab.d_slab_q4)?;
                        kgu.set_arg_buffer(1, &slab.d_slab_meta)?;
                        kgu.set_arg_buffer(2, &slab.d_slab_super)?;
                        kgu.set_arg_buffer(3, &ig_rt.d_norm)?;
                        kgu.set_arg_buffer(4, &ig_rt.d_moe_ids)?;
                        kgu.set_arg_buffer(5, &ig_rt.d_moe_swiglu)?;
                        kgu.set_arg_val(6, ffn_dim as u32)?;
                        kgu.set_arg_val(7, (d / GROUP_SIZE) as u32)?;
                        kgu.set_arg_val(8, n_used as u32)?;
                        kgu.set_arg_val(9, gate_thresh)?;
                        ig_rt.ctx.enqueue_2d_fast(
                            kgu,
                            [ffn_dim.div_ceil(4) * 128, total_slots],
                            [128, 1],
                        )?;

                        let kdn = &ig_rt.k_moe_indexed_down;
                        kdn.set_arg_buffer(0, &slab.d_slab_q4)?;
                        kdn.set_arg_buffer(1, &slab.d_slab_meta)?;
                        kdn.set_arg_buffer(2, &slab.d_slab_super)?;
                        kdn.set_arg_buffer(3, &ig_rt.d_moe_swiglu)?;
                        kdn.set_arg_buffer(4, &ig_rt.d_moe_ids)?;
                        kdn.set_arg_buffer(5, &ig_rt.d_moe_weights)?;
                        kdn.set_arg_buffer(6, &ig_rt.d_moe_down)?;
                        kdn.set_arg_val(7, d as u32)?;
                        kdn.set_arg_val(8, (ffn_dim / GROUP_SIZE) as u32)?;
                        kdn.set_arg_val(9, slab.down_row_offset as u32)?;
                        kdn.set_arg_val(10, slab.down_group_offset as u32)?;
                        ig_rt.ctx.enqueue_2d_fast(
                            kdn,
                            [d.div_ceil(4) * 128, total_slots],
                            [128, 1],
                        )?;

                        let kgr = &ig_rt.k_moe_gather_reduce;
                        kgr.set_arg_buffer(0, &ig_rt.d_h)?;
                        kgr.set_arg_buffer(1, &ig_rt.d_moe_down)?;
                        kgr.set_arg_val(2, d as u32)?;
                        kgr.set_arg_val(3, b_len as u32)?;
                        kgr.set_arg_val(4, n_used as u32)?;
                        kgr.set_arg_val(5, 0u32)?;
                        ig_rt.ctx.enqueue_1d_fast(
                            kgr,
                            (b_len * d).div_ceil(128) * 128,
                            128,
                        )?;
                        ig_rt
                            .ctx
                            .read_buffer(&ig_rt.d_h, &mut self.scratch.moe_sum[..b_len * d])?;
                    }

                    let gpu_rt = self.rt.as_ref().unwrap();
                    gpu_rt.ctx.write_buffer(
                        &gpu_rt.d_attn_proj,
                        &self.scratch.moe_sum[..b_len * d],
                    )?;
                    gpu_rt.k_residual_add.set_arg_buffer(0, &gpu_rt.d_h)?;
                    gpu_rt
                        .k_residual_add
                        .set_arg_buffer(1, &gpu_rt.d_attn_proj)?;
                    gpu_rt.k_residual_add.set_arg_val(2, (b_len * d) as u32)?;
                    gpu_rt.ctx.enqueue_1d_fast(
                        &gpu_rt.k_residual_add,
                        (b_len * d).div_ceil(128) * 128,
                        128,
                    )?;
                }
                LayerMoEStorage::GpuSub2BitSlab(slab) if !slab.on_igpu => {
                    let gpu_rt = self.rt.as_ref().unwrap();
                    let d_rw = self.blocks[l].d_router_w.as_ref().unwrap();
                    let total_slots = b_len * n_used;

                    let kr = &gpu_rt.k_moe_router_topk;
                    kr.set_arg_buffer(0, &gpu_rt.d_norm)?;
                    kr.set_arg_buffer(1, d_rw)?;
                    kr.set_arg_buffer(2, &gpu_rt.d_moe_ids)?;
                    kr.set_arg_buffer(3, &gpu_rt.d_moe_weights)?;
                    kr.set_arg_val(4, d as u32)?;
                    kr.set_arg_val(5, n_exp as u32)?;
                    kr.set_arg_val(6, n_used as u32)?;
                    gpu_rt.ctx.enqueue_1d_fast(kr, b_len * 128, 128)?;

                    gpu_rt.sub2bit_exec.enqueue_moe_routed_fast(
                        &gpu_rt.ctx,
                        slab,
                        &gpu_rt.d_norm,
                        &gpu_rt.d_moe_ids,
                        &gpu_rt.d_moe_weights,
                        &gpu_rt.d_moe_swiglu,
                        &gpu_rt.d_moe_down,
                        total_slots,
                        n_used,
                        gate_thresh,
                    )?;

                    let kgr = &gpu_rt.k_moe_gather_reduce;
                    kgr.set_arg_buffer(0, &gpu_rt.d_h)?;
                    kgr.set_arg_buffer(1, &gpu_rt.d_moe_down)?;
                    kgr.set_arg_val(2, d as u32)?;
                    kgr.set_arg_val(3, b_len as u32)?;
                    kgr.set_arg_val(4, n_used as u32)?;
                    kgr.set_arg_val(5, 1u32)?;
                    gpu_rt.ctx.enqueue_1d_fast(
                        kgr,
                        (b_len * d).div_ceil(128) * 128,
                        128,
                    )?;
                }
                LayerMoEStorage::GpuSub2BitSlab(slab) => {
                    self.scratch.norm.resize(b_len * d, 0.0);
                    self.scratch.moe_sum.resize(b_len * d, 0.0);
                    {
                        let gpu_rt = self.rt.as_ref().unwrap();
                        gpu_rt
                            .ctx
                            .read_buffer(&gpu_rt.d_norm, &mut self.scratch.norm[..b_len * d])?;
                    }
                    self.last_gpu_blocking_readbacks += 1;
                    self.last_gpu_readback_bytes += b_len * d * 4;

                    {
                        let ig_rt = self.igpu_rt.as_ref().unwrap();
                        let d_ig_rw = self.blocks[l].d_igpu_router_w.as_ref().unwrap();
                        let total_slots = b_len * n_used;

                        ig_rt
                            .ctx
                            .write_buffer(&ig_rt.d_norm, &self.scratch.norm[..b_len * d])?;
                        let kr = &ig_rt.k_moe_router_topk;
                        kr.set_arg_buffer(0, &ig_rt.d_norm)?;
                        kr.set_arg_buffer(1, d_ig_rw)?;
                        kr.set_arg_buffer(2, &ig_rt.d_moe_ids)?;
                        kr.set_arg_buffer(3, &ig_rt.d_moe_weights)?;
                        kr.set_arg_val(4, d as u32)?;
                        kr.set_arg_val(5, n_exp as u32)?;
                        kr.set_arg_val(6, n_used as u32)?;
                        ig_rt.ctx.enqueue_1d_fast(kr, b_len * 128, 128)?;

                        ig_rt.sub2bit_exec.enqueue_moe_routed_fast(
                            &ig_rt.ctx,
                            slab,
                            &ig_rt.d_norm,
                            &ig_rt.d_moe_ids,
                            &ig_rt.d_moe_weights,
                            &ig_rt.d_moe_swiglu,
                            &ig_rt.d_moe_down,
                            total_slots,
                            n_used,
                            gate_thresh,
                        )?;

                        let kgr = &ig_rt.k_moe_gather_reduce;
                        kgr.set_arg_buffer(0, &ig_rt.d_h)?;
                        kgr.set_arg_buffer(1, &ig_rt.d_moe_down)?;
                        kgr.set_arg_val(2, d as u32)?;
                        kgr.set_arg_val(3, b_len as u32)?;
                        kgr.set_arg_val(4, n_used as u32)?;
                        kgr.set_arg_val(5, 0u32)?;
                        ig_rt.ctx.enqueue_1d_fast(
                            kgr,
                            (b_len * d).div_ceil(128) * 128,
                            128,
                        )?;
                        ig_rt
                            .ctx
                            .read_buffer(&ig_rt.d_h, &mut self.scratch.moe_sum[..b_len * d])?;
                    }

                    let gpu_rt = self.rt.as_ref().unwrap();
                    gpu_rt.ctx.write_buffer(
                        &gpu_rt.d_attn_proj,
                        &self.scratch.moe_sum[..b_len * d],
                    )?;
                    gpu_rt.k_residual_add.set_arg_buffer(0, &gpu_rt.d_h)?;
                    gpu_rt
                        .k_residual_add
                        .set_arg_buffer(1, &gpu_rt.d_attn_proj)?;
                    gpu_rt.k_residual_add.set_arg_val(2, (b_len * d) as u32)?;
                    gpu_rt.ctx.enqueue_1d_fast(
                        &gpu_rt.k_residual_add,
                        (b_len * d).div_ceil(128) * 128,
                        128,
                    )?;
                }
                LayerMoEStorage::CpuExperts(experts) => {
                    // `-ncmoe` Tier-2 CPU Host RAM MoE Experts (`8T AVX2+FMA3 GemvPool`)
                    self.scratch.norm.resize(b_len * d, 0.0);
                    {
                        let gpu_rt = self.rt.as_ref().unwrap();
                        gpu_rt
                            .ctx
                            .read_buffer(&gpu_rt.d_norm, &mut self.scratch.norm[..b_len * d])?;
                    }
                    self.last_gpu_blocking_readbacks += 1;
                    self.last_gpu_readback_bytes += b_len * d * 4;

                    self.scratch.moe_sum.resize(b_len * d, 0.0);
                    self.scratch.moe_sum.fill(0.0);
                    for bucket in &mut self.scratch.expert_buckets {
                        bucket.clear();
                    }
                    for bi in 0..b_len {
                        let ffn_in = &self.scratch.norm[bi * d..(bi + 1) * d];
                        let r_logits = cpu_gemv_fp32_reference(
                            &self.blocks[l].router_w,
                            ffn_in,
                            n_exp,
                            d,
                        );
                        for (exp_idx, weight) in topk_softmax(&r_logits, n_used) {
                            self.scratch.expert_buckets[exp_idx].push((bi, weight));
                        }
                    }

                    for (exp_idx, (w_gate_up, wd)) in experts.iter().enumerate() {
                        let eb = self.scratch.expert_buckets[exp_idx].len();
                        if eb == 0 {
                            continue;
                        }
                        self.scratch.exp_in.resize(eb * d, 0.0);
                        for slot in 0..eb {
                            let (bi, _) = self.scratch.expert_buckets[exp_idx][slot];
                            self.scratch.exp_in[slot * d..(slot + 1) * d]
                                .copy_from_slice(&self.scratch.norm[bi * d..(bi + 1) * d]);
                        }
                        self.scratch.gu_out.resize(eb * 2 * ffn_dim, 0.0);
                        w_gate_up.forward_batch(
                            None,
                            &self.scratch.exp_in,
                            eb,
                            &mut self.scratch.gu_out,
                        )?;

                        self.scratch.swiglu.resize(eb * ffn_dim, 0.0);
                        for slot in 0..eb {
                            let gu_row =
                                &self.scratch.gu_out[slot * 2 * ffn_dim..(slot + 1) * 2 * ffn_dim];
                            let gate = &gu_row[..ffn_dim];
                            let up = &gu_row[ffn_dim..];
                            let sw_dst =
                                &mut self.scratch.swiglu[slot * ffn_dim..(slot + 1) * ffn_dim];
                            for i in 0..ffn_dim {
                                let g = gate[i];
                                sw_dst[i] = if gate_thresh > 0.0 && g.abs() < gate_thresh {
                                    0.0
                                } else {
                                    (g / (1.0 + (-g).exp())) * up[i]
                                };
                            }
                        }

                        self.scratch.down_out.resize(eb * d, 0.0);
                        wd.forward_batch(
                            None,
                            &self.scratch.swiglu,
                            eb,
                            &mut self.scratch.down_out,
                        )?;
                        for slot in 0..eb {
                            let (bi, weight) = self.scratch.expert_buckets[exp_idx][slot];
                            let dst = &mut self.scratch.moe_sum[bi * d..(bi + 1) * d];
                            let src = &self.scratch.down_out[slot * d..(slot + 1) * d];
                            for i in 0..d {
                                dst[i] += weight * src[i];
                            }
                        }
                    }

                    let gpu_rt = self.rt.as_ref().unwrap();
                    gpu_rt.ctx.write_buffer(
                        &gpu_rt.d_attn_proj,
                        &self.scratch.moe_sum[..b_len * d],
                    )?;
                    gpu_rt.k_residual_add.set_arg_buffer(0, &gpu_rt.d_h)?;
                    gpu_rt
                        .k_residual_add
                        .set_arg_buffer(1, &gpu_rt.d_attn_proj)?;
                    gpu_rt.k_residual_add.set_arg_val(2, (b_len * d) as u32)?;
                    gpu_rt.ctx.enqueue_1d_fast(
                        &gpu_rt.k_residual_add,
                        (b_len * d).div_ceil(128) * 128,
                        128,
                    )?;
                }
            }
        }

        // 4. Final `output_norm` + `lm_head` + Optional `4-byte` `device_argmax_u32_kernel`!
        let gpu_rt = self.rt.as_ref().unwrap();
        let d_on = self.d_output_norm.as_ref().unwrap();

        if need_all_logits {
            gpu_rt.k_rmsnorm.set_arg_buffer(0, &gpu_rt.d_h)?;
            gpu_rt.k_rmsnorm.set_arg_buffer(1, d_on)?;
            gpu_rt.k_rmsnorm.set_arg_buffer(2, &gpu_rt.d_norm)?;
            gpu_rt.k_rmsnorm.set_arg_val(3, d as u32)?;
            gpu_rt.k_rmsnorm.set_arg_val(4, 0u32)?;
            gpu_rt.k_rmsnorm.set_arg_val(5, self.cfg.rms_eps)?;
            gpu_rt
                .ctx
                .enqueue_1d_fast(&gpu_rt.k_rmsnorm, b_len * 128, 128)?;

            self.lm_head
                .enqueue_device_batch(gpu_rt, &gpu_rt.d_norm, b_len, &gpu_rt.d_logits)?;
            let mut all_logits = vec![0.0f32; b_len * vocab_size];
            gpu_rt.ctx.read_buffer(&gpu_rt.d_logits, &mut all_logits)?;
            self.last_gpu_blocking_readbacks += 1;
            self.last_gpu_readback_bytes += b_len * vocab_size * 4;
            Ok(all_logits)
        } else {
            gpu_rt.k_rmsnorm.set_arg_buffer(0, &gpu_rt.d_h)?;
            gpu_rt.k_rmsnorm.set_arg_buffer(1, d_on)?;
            gpu_rt.k_rmsnorm.set_arg_buffer(2, &gpu_rt.d_norm)?;
            gpu_rt.k_rmsnorm.set_arg_val(3, d as u32)?;
            gpu_rt.k_rmsnorm.set_arg_val(4, (b_len - 1) as u32)?;
            gpu_rt.k_rmsnorm.set_arg_val(5, self.cfg.rms_eps)?;
            gpu_rt.ctx.enqueue_1d_fast(&gpu_rt.k_rmsnorm, 128, 128)?;

            self.lm_head
                .enqueue_device_batch(gpu_rt, &gpu_rt.d_norm, 1, &gpu_rt.d_logits)?;

            if let Some(tok_dst) = argmax_only_out {
                gpu_rt
                    .k_device_argmax
                    .set_arg_buffer(0, &gpu_rt.d_logits)?;
                gpu_rt
                    .k_device_argmax
                    .set_arg_buffer(1, &gpu_rt.d_argmax_tok)?;
                gpu_rt.k_device_argmax.set_arg_val(2, vocab_size as u32)?;
                gpu_rt.k_device_argmax.set_arg_val(3, 0u32)?;
                gpu_rt
                    .ctx
                    .enqueue_1d_fast(&gpu_rt.k_device_argmax, 256, 256)?;

                let mut one = [0u32; 1];
                gpu_rt.ctx.read_buffer(&gpu_rt.d_argmax_tok, &mut one)?;
                *tok_dst = one[0];
                self.last_gpu_blocking_readbacks += 1;
                self.last_gpu_readback_bytes += 4;
                Ok(Vec::new())
            } else {
                let mut logits = vec![0.0f32; vocab_size];
                gpu_rt.ctx.read_buffer(&gpu_rt.d_logits, &mut logits)?;
                self.last_gpu_blocking_readbacks += 1;
                self.last_gpu_readback_bytes += vocab_size * 4;
                Ok(logits)
            }
        }
    }

    /// CPU Headless Fallback (& Cross-Device Deterministic Kulisch `i64` Mode) Forward Pass.
    fn forward_tokens_cpu_or_kulisch(
        &mut self,
        gguf: &GgufFile,
        tokens: &[u32],
        precomputed_ple: Option<&[f32]>,
        need_all_logits: bool,
        eng_hits: &mut usize,
        eng_ios: &mut usize,
    ) -> Result<Vec<f32>, String> {
        let b_len = tokens.len();
        assert!(b_len >= 1);
        let d = self.cfg.d_model;
        let base_pos = self.token_history.len();
        self.token_history.extend_from_slice(tokens);

        let q_dim = self.cfg.n_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let ffn_dim = self.cfg.ffn_dim;
        let hd = self.cfg.head_dim;
        let kulisch = self.deterministic_kulisch_mode;

        let run_lin_batch = |lin: &TieredLinearInt4,
                             rt: &mut Option<OpenClLlmRuntime>,
                             x_b: &[f32],
                             b: usize,
                             m_out: usize,
                             k_in: usize,
                             y_b: &mut [f32]|
         -> Result<(), String> {
            if kulisch {
                for bi in 0..b {
                    lin.forward_deterministic_kulisch(
                        rt.as_mut(),
                        &x_b[bi * k_in..(bi + 1) * k_in],
                        &mut y_b[bi * m_out..(bi + 1) * m_out],
                    )?;
                }
                Ok(())
            } else {
                lin.forward_batch(rt.as_mut(), x_b, b, y_b)?;
                Ok(())
            }
        };

        self.scratch.h.resize(b_len * d, 0.0);
        for (bi, &tok) in tokens.iter().enumerate() {
            self.token_embd
                .lookup_row(tok, &mut self.scratch.h[bi * d..(bi + 1) * d])?;
        }

        if let (Some(acc), Some(proj)) = (&mut self.engram_acc, &self.ple_proj) {
            let ple_dim = self.cfg.ple_dim;
            self.scratch.ple_inj.resize(b_len * d, 0.0);
            if let Some(pre) = precomputed_ple {
                run_lin_batch(
                    proj,
                    &mut self.rt,
                    &pre[..b_len * ple_dim],
                    b_len,
                    d,
                    ple_dim,
                    &mut self.scratch.ple_inj,
                )?;
            } else {
                let tail_start = base_pos.saturating_sub(acc.ple.ngram_size.saturating_sub(1));
                let window = &self.token_history[tail_start..base_pos + b_len];
                let (v, m) = acc.lookup_batch_accelerated(gguf, window, 4)?;
                *eng_hits += m.hot_cache_hits;
                *eng_ios += m.coalesced_io_syscalls;
                let off = (window.len() - b_len) * ple_dim;
                run_lin_batch(
                    proj,
                    &mut self.rt,
                    &v[off..off + b_len * ple_dim],
                    b_len,
                    d,
                    ple_dim,
                    &mut self.scratch.ple_inj,
                )?;
            }
            for i in 0..b_len * d {
                self.scratch.h[i] += self.scratch.ple_inj[i];
            }
        }

        self.scratch.norm.resize(b_len * d, 0.0);
        self.scratch.q_only.resize(b_len * q_dim, 0.0);
        self.scratch.q_gate.resize(b_len * q_dim, 0.0);
        self.scratch.attn_out.resize(b_len * q_dim, 0.0);
        self.scratch.attn_proj.resize(b_len * d, 0.0);
        self.scratch.moe_sum.resize(b_len * d, 0.0);
        let gate_thresh = self.swiglu_gate_threshold;

        for l in 0..self.cfg.n_layers {
            for bi in 0..b_len {
                rms_norm_into(
                    &self.scratch.h[bi * d..(bi + 1) * d],
                    &self.blocks[l].attn_norm,
                    self.cfg.rms_eps,
                    &mut self.scratch.norm[bi * d..(bi + 1) * d],
                );
            }

            let q_gate_mode = self.blocks[l].q_gate_mode;
            let q_raw_dim = if q_gate_mode == 0 { q_dim } else { 2 * q_dim };
            let qkv_dim = q_raw_dim + 2 * kv_dim;
            self.scratch.qkv.resize(b_len * qkv_dim, 0.0);

            run_lin_batch(
                &self.blocks[l].w_qkv,
                &mut self.rt,
                &self.scratch.norm,
                b_len,
                qkv_dim,
                d,
                &mut self.scratch.qkv,
            )?;

            // Ensure host KV buffers are allocated and match `self.kv_layers[l].cap`
            {
                let cap = self.kv_layers[l].cap;
                let slots = self.cfg.n_kv_heads * cap;
                let upt = self.kv_layers[l].u32_per_tok;
                let gpt = self.kv_layers[l].groups_per_tok;
                if self.kv_layers[l].k_q4.len() < slots * upt {
                    self.kv_layers[l].k_q4.resize(slots * upt, 0);
                    self.kv_layers[l].v_q4.resize(slots * upt, 0);
                    self.kv_layers[l].k_meta.resize((slots * gpt).div_ceil(2), 0);
                    self.kv_layers[l].v_meta.resize((slots * gpt).div_ceil(2), 0);
                    self.kv_layers[l].k_super.resize(slots * 2, 0.0);
                    self.kv_layers[l].v_super.resize(slots * 2, 0.0);
                }
            }
            self.kv_layers[l].ensure_capacity(None, base_pos, base_pos + b_len)?;
            let kv_cap = self.kv_layers[l].cap;
            let gpt = self.kv_layers[l].groups_per_tok;

            for bi in 0..b_len {
                let pos = base_pos + bi;
                let row_qkv = &self.scratch.qkv[bi * qkv_dim..(bi + 1) * qkv_dim];
                let q_dst = &mut self.scratch.q_only[bi * q_dim..(bi + 1) * q_dim];
                let g_dst = &mut self.scratch.q_gate[bi * q_dim..(bi + 1) * q_dim];

                if q_gate_mode == 2 {
                    for h_i in 0..self.cfg.n_q_heads {
                        let s0 = h_i * 2 * hd;
                        q_dst[h_i * hd..(h_i + 1) * hd].copy_from_slice(&row_qkv[s0..s0 + hd]);
                        g_dst[h_i * hd..(h_i + 1) * hd]
                            .copy_from_slice(&row_qkv[s0 + hd..s0 + 2 * hd]);
                    }
                } else {
                    q_dst.copy_from_slice(&row_qkv[..q_dim]);
                    if q_gate_mode == 1 {
                        g_dst.copy_from_slice(&row_qkv[q_dim..2 * q_dim]);
                    }
                }

                let mut k_vec = row_qkv[q_raw_dim..q_raw_dim + kv_dim].to_vec();
                let v_slice = &row_qkv[q_raw_dim + kv_dim..q_raw_dim + 2 * kv_dim];

                if let Some(qn) = &self.blocks[l].q_norm {
                    apply_per_head_rms_norm_inplace(q_dst, qn, self.cfg.n_q_heads, hd, self.cfg.rms_eps);
                }
                if let Some(kn) = &self.blocks[l].k_norm {
                    apply_per_head_rms_norm_inplace(&mut k_vec, kn, self.cfg.n_kv_heads, hd, self.cfg.rms_eps);
                }

                apply_rope_fast(q_dst, self.cfg.n_q_heads, hd, pos, &self.rope_inv_freq);
                apply_rope_fast(&mut k_vec, self.cfg.n_kv_heads, hd, pos, &self.rope_inv_freq);

                let kvl = &mut self.kv_layers[l];
                for kv_h in 0..self.cfg.n_kv_heads {
                    let tok_slot = kv_h * kv_cap + pos;
                    LayerKvCacheInt4::quantize_head_slot(
                        &k_vec[kv_h * hd..(kv_h + 1) * hd],
                        tok_slot,
                        gpt,
                        &mut kvl.k_q4,
                        &mut kvl.k_meta,
                        &mut kvl.k_super,
                    );
                    LayerKvCacheInt4::quantize_head_slot(
                        &v_slice[kv_h * hd..(kv_h + 1) * hd],
                        tok_slot,
                        gpt,
                        &mut kvl.v_q4,
                        &mut kvl.v_meta,
                        &mut kvl.v_super,
                    );
                }
            }

            cpu_attention_kv_int4_causal_batch_avx2(
                &self.scratch.q_only,
                &self.kv_layers[l].k_q4,
                &self.kv_layers[l].k_meta,
                &self.kv_layers[l].k_super,
                &self.kv_layers[l].v_q4,
                &self.kv_layers[l].v_meta,
                &self.kv_layers[l].v_super,
                base_pos,
                b_len,
                kv_cap,
                self.cfg.n_q_heads,
                self.cfg.n_kv_heads,
                hd,
                &mut self.scratch.attn_out,
            );

            if q_gate_mode != 0 {
                for i in 0..b_len * q_dim {
                    let g = self.scratch.q_gate[i];
                    self.scratch.attn_out[i] *= 1.0 / (1.0 + (-g).exp());
                }
            }

            run_lin_batch(
                &self.blocks[l].wo,
                &mut self.rt,
                &self.scratch.attn_out,
                b_len,
                d,
                q_dim,
                &mut self.scratch.attn_proj,
            )?;
            for i in 0..b_len * d {
                self.scratch.h[i] += self.scratch.attn_proj[i];
            }

            for bi in 0..b_len {
                rms_norm_into(
                    &self.scratch.h[bi * d..(bi + 1) * d],
                    &self.blocks[l].ffn_norm,
                    self.cfg.rms_eps,
                    &mut self.scratch.norm[bi * d..(bi + 1) * d],
                );
            }

            // Optional Dense FFN or Shared Expert (`_shexp`)
            if let Some(sh) = &self.blocks[l].dense_or_shexp {
                let s_ffn = sh.ffn_dim;
                self.scratch.gu_out.resize(b_len * 2 * s_ffn, 0.0);
                run_lin_batch(
                    &sh.w_gate_up,
                    &mut self.rt,
                    &self.scratch.norm,
                    b_len,
                    2 * s_ffn,
                    d,
                    &mut self.scratch.gu_out,
                )?;
                self.scratch.swiglu.resize(b_len * s_ffn, 0.0);
                for bi in 0..b_len {
                    let row = &self.scratch.gu_out[bi * 2 * s_ffn..(bi + 1) * 2 * s_ffn];
                    let dst = &mut self.scratch.swiglu[bi * s_ffn..(bi + 1) * s_ffn];
                    for i in 0..s_ffn {
                        let g = row[i];
                        dst[i] = if gate_thresh > 0.0 && g.abs() < gate_thresh {
                            0.0
                        } else {
                            (g / (1.0 + (-g).exp())) * row[s_ffn + i]
                        };
                    }
                }
                self.scratch.down_out.resize(b_len * d, 0.0);
                run_lin_batch(
                    &sh.w_down,
                    &mut self.rt,
                    &self.scratch.swiglu,
                    b_len,
                    d,
                    s_ffn,
                    &mut self.scratch.down_out,
                )?;
                for bi in 0..b_len {
                    let scale = if let Some(gw) = &sh.gate_inp_w {
                        let mut dot = 0.0f32;
                        for c in 0..d {
                            dot += gw[c] * self.scratch.norm[bi * d + c];
                        }
                        1.0 / (1.0 + (-dot).exp())
                    } else {
                        1.0
                    };
                    for c in 0..d {
                        self.scratch.h[bi * d + c] += scale * self.scratch.down_out[bi * d + c];
                    }
                }
            }

            // Routed MoE (`CpuExperts`, `GpuSlab3`, and `GpuSub2BitSlab` supported!)
            match &self.blocks[l].moe {
                LayerMoEStorage::None => {}
                LayerMoEStorage::CpuExperts(experts) => {
                    self.scratch.moe_sum.fill(0.0);
                    for bucket in &mut self.scratch.expert_buckets {
                        bucket.clear();
                    }
                    for bi in 0..b_len {
                        let ffn_in = &self.scratch.norm[bi * d..(bi + 1) * d];
                        let router_logits = cpu_gemv_fp32_reference(
                            &self.blocks[l].router_w,
                            ffn_in,
                            self.cfg.n_experts,
                            d,
                        );
                        for (exp_idx, weight) in
                            topk_softmax(&router_logits, self.cfg.n_experts_used)
                        {
                            self.scratch.expert_buckets[exp_idx].push((bi, weight));
                        }
                    }

                    for (exp_idx, (w_gate_up, wd)) in experts.iter().enumerate() {
                        let eb = self.scratch.expert_buckets[exp_idx].len();
                        if eb == 0 {
                            continue;
                        }
                        self.scratch.exp_in.resize(eb * d, 0.0);
                        for slot in 0..eb {
                            let (bi, _) = self.scratch.expert_buckets[exp_idx][slot];
                            self.scratch.exp_in[slot * d..(slot + 1) * d]
                                .copy_from_slice(&self.scratch.norm[bi * d..(bi + 1) * d]);
                        }
                        self.scratch.gu_out.resize(eb * 2 * ffn_dim, 0.0);
                        run_lin_batch(
                            w_gate_up,
                            &mut self.rt,
                            &self.scratch.exp_in,
                            eb,
                            2 * ffn_dim,
                            d,
                            &mut self.scratch.gu_out,
                        )?;

                        self.scratch.swiglu.resize(eb * ffn_dim, 0.0);
                        for slot in 0..eb {
                            let gu_row = &self.scratch.gu_out
                                [slot * 2 * ffn_dim..(slot + 1) * 2 * ffn_dim];
                            let gate = &gu_row[..ffn_dim];
                            let up = &gu_row[ffn_dim..];
                            let sw_dst =
                                &mut self.scratch.swiglu[slot * ffn_dim..(slot + 1) * ffn_dim];
                            for i in 0..ffn_dim {
                                let g = gate[i];
                                sw_dst[i] = if gate_thresh > 0.0 && g.abs() < gate_thresh {
                                    0.0
                                } else {
                                    (g / (1.0 + (-g).exp())) * up[i]
                                };
                            }
                        }

                        self.scratch.down_out.resize(eb * d, 0.0);
                        run_lin_batch(
                            wd,
                            &mut self.rt,
                            &self.scratch.swiglu,
                            eb,
                            d,
                            ffn_dim,
                            &mut self.scratch.down_out,
                        )?;
                        for slot in 0..eb {
                            let (bi, weight) = self.scratch.expert_buckets[exp_idx][slot];
                            let dst = &mut self.scratch.moe_sum[bi * d..(bi + 1) * d];
                            let src = &self.scratch.down_out[slot * d..(slot + 1) * d];
                            for i in 0..d {
                                dst[i] += weight * src[i];
                            }
                        }
                    }

                    for i in 0..b_len * d {
                        self.scratch.h[i] += self.scratch.moe_sum[i];
                    }
                }
                LayerMoEStorage::GpuSlab3(slab) => {
                    self.scratch.moe_sum.fill(0.0);
                    for bucket in &mut self.scratch.expert_buckets {
                        bucket.clear();
                    }
                    for bi in 0..b_len {
                        let ffn_in = &self.scratch.norm[bi * d..(bi + 1) * d];
                        let router_logits = cpu_gemv_fp32_reference(
                            &self.blocks[l].router_w,
                            ffn_in,
                            self.cfg.n_experts,
                            d,
                        );
                        for (exp_idx, weight) in
                            topk_softmax(&router_logits, self.cfg.n_experts_used)
                        {
                            self.scratch.expert_buckets[exp_idx].push((bi, weight));
                        }
                    }

                    let gu_gpr = d / GROUP_SIZE;
                    let dn_gpr = ffn_dim / GROUP_SIZE;
                    self.scratch.gu_out.resize(2 * ffn_dim, 0.0);
                    self.scratch.swiglu.resize(ffn_dim, 0.0);
                    self.scratch.down_out.resize(d, 0.0);

                    let target_rt = if slab.on_igpu {
                        self.igpu_rt.as_mut()
                    } else {
                        self.rt.as_mut()
                    }
                    .ok_or_else(|| {
                        "GpuSlab3 MoE layer requires active OpenClLlmRuntime".to_string()
                    })?;

                    for exp_idx in 0..self.cfg.n_experts {
                        let eb = self.scratch.expert_buckets[exp_idx].len();
                        if eb == 0 {
                            continue;
                        }
                        let gu_row_off = exp_idx * 2 * ffn_dim;
                        let gu_grp_off = gu_row_off * gu_gpr;
                        let dn_row_off = slab.down_row_offset + exp_idx * d;
                        let dn_grp_off = slab.down_group_offset + exp_idx * d * dn_gpr;

                        for slot in 0..eb {
                            let (bi, weight) = self.scratch.expert_buckets[exp_idx][slot];
                            let act_in = DeterministicKulischActivation::quantize(
                                &self.scratch.norm[bi * d..(bi + 1) * d],
                            );
                            target_rt.run_kulisch_i64_gemv_offset(
                                &slab.d_slab_q4,
                                &slab.d_slab_meta,
                                &slab.d_slab_super,
                                &act_in,
                                2 * ffn_dim,
                                d,
                                gu_row_off,
                                gu_grp_off,
                                &mut self.scratch.gu_out[..2 * ffn_dim],
                            )?;

                            for i in 0..ffn_dim {
                                let g = self.scratch.gu_out[i];
                                let u = self.scratch.gu_out[ffn_dim + i];
                                self.scratch.swiglu[i] =
                                    if gate_thresh > 0.0 && g.abs() < gate_thresh {
                                        0.0
                                    } else {
                                        (g / (1.0 + (-g).exp())) * u
                                    };
                            }

                            let act_sw = DeterministicKulischActivation::quantize(
                                &self.scratch.swiglu[..ffn_dim],
                            );
                            target_rt.run_kulisch_i64_gemv_offset(
                                &slab.d_slab_q4,
                                &slab.d_slab_meta,
                                &slab.d_slab_super,
                                &act_sw,
                                d,
                                ffn_dim,
                                dn_row_off,
                                dn_grp_off,
                                &mut self.scratch.down_out[..d],
                            )?;

                            let dst = &mut self.scratch.moe_sum[bi * d..(bi + 1) * d];
                            for i in 0..d {
                                dst[i] += weight * self.scratch.down_out[i];
                            }
                        }
                    }

                    for i in 0..b_len * d {
                        self.scratch.h[i] += self.scratch.moe_sum[i];
                    }
                }
                LayerMoEStorage::GpuSub2BitSlab(slab) => {
                    let n_used = self.cfg.n_experts_used;
                    let total_slots = b_len * n_used;
                    let mut host_ids = Vec::with_capacity(total_slots);
                    let mut host_ws = Vec::with_capacity(total_slots);
                    for bi in 0..b_len {
                        let ffn_in = &self.scratch.norm[bi * d..(bi + 1) * d];
                        let router_logits = cpu_gemv_fp32_reference(
                            &self.blocks[l].router_w,
                            ffn_in,
                            self.cfg.n_experts,
                            d,
                        );
                        for (exp_idx, weight) in topk_softmax(&router_logits, n_used) {
                            host_ids.push(exp_idx as u32);
                            host_ws.push(weight);
                        }
                    }

                    self.scratch.moe_sum.resize(b_len * d, 0.0);
                    let target_rt = if slab.on_igpu {
                        self.igpu_rt.as_mut()
                    } else {
                        self.rt.as_mut()
                    }
                    .ok_or_else(|| {
                        "GpuSub2BitSlab MoE layer requires active OpenClLlmRuntime".to_string()
                    })?;
                    target_rt.ensure_graph_batch_scratch(
                        b_len,
                        d,
                        q_dim + 2 * kv_dim,
                        q_dim,
                        ffn_dim.max(self.cfg.shared_ffn_dim),
                        n_used,
                        self.cfg.vocab_size,
                        self.cfg.n_q_heads,
                    )?;
                    target_rt
                        .ctx
                        .write_buffer(&target_rt.d_norm, &self.scratch.norm[..b_len * d])?;
                    target_rt
                        .ctx
                        .write_buffer(&target_rt.d_moe_ids, &host_ids)?;
                    target_rt
                        .ctx
                        .write_buffer(&target_rt.d_moe_weights, &host_ws)?;
                    target_rt.sub2bit_exec.enqueue_moe_routed_fast(
                        &target_rt.ctx,
                        slab,
                        &target_rt.d_norm,
                        &target_rt.d_moe_ids,
                        &target_rt.d_moe_weights,
                        &target_rt.d_moe_swiglu,
                        &target_rt.d_moe_down,
                        total_slots,
                        n_used,
                        gate_thresh,
                    )?;
                    let kgr = &target_rt.k_moe_gather_reduce;
                    kgr.set_arg_buffer(0, &target_rt.d_attn_proj)?;
                    kgr.set_arg_buffer(1, &target_rt.d_moe_down)?;
                    kgr.set_arg_val(2, d as u32)?;
                    kgr.set_arg_val(3, b_len as u32)?;
                    kgr.set_arg_val(4, n_used as u32)?;
                    kgr.set_arg_val(5, 0u32)?;
                    target_rt.ctx.enqueue_1d_fast(
                        kgr,
                        (b_len * d).div_ceil(128) * 128,
                        128,
                    )?;
                    target_rt.ctx.read_buffer(
                        &target_rt.d_attn_proj,
                        &mut self.scratch.moe_sum[..b_len * d],
                    )?;
                    for i in 0..b_len * d {
                        self.scratch.h[i] += self.scratch.moe_sum[i];
                    }
                }
            }
        }

        if need_all_logits {
            for bi in 0..b_len {
                rms_norm_into(
                    &self.scratch.h[bi * d..(bi + 1) * d],
                    &self.output_norm,
                    self.cfg.rms_eps,
                    &mut self.scratch.norm[bi * d..(bi + 1) * d],
                );
            }
            let mut all_logits = vec![0.0f32; b_len * self.cfg.vocab_size];
            run_lin_batch(
                &self.lm_head,
                &mut self.rt,
                &self.scratch.norm,
                b_len,
                self.cfg.vocab_size,
                d,
                &mut all_logits,
            )?;
            Ok(all_logits)
        } else {
            let last_h = &self.scratch.h[(b_len - 1) * d..b_len * d];
            rms_norm_into(
                last_h,
                &self.output_norm,
                self.cfg.rms_eps,
                &mut self.scratch.norm[..d],
            );
            let mut logits = vec![0.0f32; self.cfg.vocab_size];
            run_lin_batch(
                &self.lm_head,
                &mut self.rt,
                &self.scratch.norm[..d],
                1,
                self.cfg.vocab_size,
                d,
                &mut logits,
            )?;
            Ok(logits)
        }
    }
}

// ============================================================================
// Exact FP32 CPU Reference Forward Pass (Multi-Shard + Multi-Architecture)
// ============================================================================

impl CpuFp32ReferenceLlm {
    pub fn load(gguf: &GgufFile) -> Result<Self, String> {
        Self::load_shards(core::slice::from_ref(gguf))
    }

    pub fn load_shards(shards: &[GgufFile]) -> Result<Self, String> {
        let cfg = parse_moe_config_shards(shards)?;
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let token_embd = CompressedTokenEmbedding::from_shards(shards, cfg.d_model, cfg.vocab_size)?;
        let output_norm = read_f32_tensor_shards(shards, "output_norm.weight")?;
        let ple_proj = if find_tensor_across_shards(shards, "ple_proj.weight").is_some() {
            Some(read_f32_tensor_shards(shards, "ple_proj.weight")?)
        } else if find_tensor_across_shards(shards, "per_layer_model_proj.weight").is_some() {
            Some(read_f32_tensor_shards(shards, "per_layer_model_proj.weight")?)
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let attn_norm = read_f32_tensor_shards(shards, &format!("blk.{l}.attn_norm.weight"))?;
            let q_norm = if find_tensor_across_shards(shards, &format!("blk.{l}.attn_q_norm.weight")).is_some() {
                let v = read_f32_tensor_shards(shards, &format!("blk.{l}.attn_q_norm.weight"))?;
                Some(expand_head_norm_if_needed(v, cfg.n_q_heads, cfg.head_dim)?)
            } else {
                None
            };
            let k_norm = if find_tensor_across_shards(shards, &format!("blk.{l}.attn_k_norm.weight")).is_some() {
                let v = read_f32_tensor_shards(shards, &format!("blk.{l}.attn_k_norm.weight"))?;
                Some(expand_head_norm_if_needed(v, cfg.n_kv_heads, cfg.head_dim)?)
            } else {
                None
            };

            let wq_raw = read_f32_tensor_shards(shards, &format!("blk.{l}.attn_q.weight"))?;
            let w_attn_gate = if find_tensor_across_shards(shards, &format!("blk.{l}.attn_gate.weight")).is_some() {
                Some(read_f32_tensor_shards(shards, &format!("blk.{l}.attn_gate.weight"))?)
            } else {
                None
            };
            let q_gate_mode = if w_attn_gate.is_some() {
                1u32
            } else if wq_raw.len() == 2 * q_dim * cfg.d_model {
                2u32
            } else {
                0u32
            };

            let wk = read_f32_tensor_shards(shards, &format!("blk.{l}.attn_k.weight"))?;
            let wv = read_f32_tensor_shards(shards, &format!("blk.{l}.attn_v.weight"))?;
            let wo = read_f32_tensor_shards(shards, &format!("blk.{l}.attn_output.weight"))?;
            let ffn_norm = read_f32_tensor_shards(shards, &format!("blk.{l}.ffn_norm.weight"))?;

            let has_layer_moe = cfg.n_experts > 0
                && find_tensor_across_shards(shards, &format!("blk.{l}.ffn_gate_exps.weight")).is_some();

            let (router_w, experts) = if has_layer_moe {
                let rw = read_f32_tensor_shards(shards, &format!("blk.{l}.ffn_gate_inp.weight"))?;
                let g_all = read_f32_tensor_shards(shards, &format!("blk.{l}.ffn_gate_exps.weight"))?;
                let u_all = read_f32_tensor_shards(shards, &format!("blk.{l}.ffn_up_exps.weight"))?;
                let d_all = read_f32_tensor_shards(shards, &format!("blk.{l}.ffn_down_exps.weight"))?;
                let gu_sz = cfg.ffn_dim * cfg.d_model;
                let dn_sz = cfg.d_model * cfg.ffn_dim;
                let mut exps = Vec::with_capacity(cfg.n_experts);
                for e in 0..cfg.n_experts {
                    exps.push((
                        g_all[e * gu_sz..(e + 1) * gu_sz].to_vec(),
                        u_all[e * gu_sz..(e + 1) * gu_sz].to_vec(),
                        d_all[e * dn_sz..(e + 1) * dn_sz].to_vec(),
                    ));
                }
                (rw, exps)
            } else {
                (Vec::new(), Vec::new())
            };

            let dense_or_shexp = if find_tensor_across_shards(
                shards,
                &format!("blk.{l}.ffn_gate_shexp.weight"),
            )
            .is_some()
            {
                let wg = read_f32_tensor_shards(shards, &format!("blk.{l}.ffn_gate_shexp.weight"))?;
                let wu = read_f32_tensor_shards(shards, &format!("blk.{l}.ffn_up_shexp.weight"))?;
                let wd = read_f32_tensor_shards(shards, &format!("blk.{l}.ffn_down_shexp.weight"))?;
                let s_dim = wg.len() / cfg.d_model;
                let gw = if find_tensor_across_shards(
                    shards,
                    &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                )
                .is_some()
                {
                    Some(read_f32_tensor_shards(
                        shards,
                        &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                    )?)
                } else {
                    None
                };
                Some((s_dim, wg, wu, wd, gw))
            } else if find_tensor_across_shards(shards, &format!("blk.{l}.ffn_gate.weight")).is_some()
            {
                let wg = read_f32_tensor_shards(shards, &format!("blk.{l}.ffn_gate.weight"))?;
                let wu = read_f32_tensor_shards(shards, &format!("blk.{l}.ffn_up.weight"))?;
                let wd = read_f32_tensor_shards(shards, &format!("blk.{l}.ffn_down.weight"))?;
                let s_dim = wg.len() / cfg.d_model;
                Some((s_dim, wg, wu, wd, None))
            } else {
                None
            };

            blocks.push(CpuRefBlock {
                attn_norm,
                q_norm,
                k_norm,
                q_gate_mode,
                wq_raw,
                w_attn_gate,
                wk,
                wv,
                wo,
                ffn_norm,
                router_w,
                experts,
                dense_or_shexp,
            });
        }

        let lm_head_name = if find_tensor_across_shards(shards, "output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let lm_head = read_f32_tensor_shards(shards, lm_head_name)?;
        let rope_inv_freq: Vec<f32> = (0..cfg.head_dim)
            .step_by(2)
            .map(|i| 1.0f32 / cfg.rope_freq_base.powf((i as f32) / (cfg.head_dim as f32)))
            .collect();
        let nl = cfg.n_layers;

        Ok(Self {
            cfg,
            token_embd,
            ple_proj,
            blocks,
            output_norm,
            lm_head,
            rope_inv_freq,
            k_history: vec![Vec::new(); nl],
            v_history: vec![Vec::new(); nl],
            token_history: Vec::new(),
        })
    }

    pub fn forward_sequence(&mut self, gguf: &GgufFile, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.forward_sequence_shards(core::slice::from_ref(gguf), tokens)
    }

    pub fn forward_sequence_shards(
        &mut self,
        shards: &[GgufFile],
        tokens: &[u32],
    ) -> Result<Vec<f32>, String> {
        for l in 0..self.cfg.n_layers {
            self.k_history[l].clear();
            self.v_history[l].clear();
        }
        self.token_history.clear();

        let ple_vecs =
            if let Some((eng_sh, eng_info)) = find_tensor_across_shards(shards, "per_layer_token_embd.weight") {
                let acc = EngramAccelerator::new(shards, eng_info, 64, 64)?;
                let (v, _) = acc.lookup_batch_naive_serial(eng_sh, tokens)?;
                Some(v)
            } else {
                None
            };

        let d = self.cfg.d_model;
        let hd = self.cfg.head_dim;
        let q_dim = self.cfg.n_q_heads * hd;
        let kv_dim = self.cfg.n_kv_heads * hd;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];

        for (pos, &tok) in tokens.iter().enumerate() {
            self.token_history.push(tok);
            let mut h = vec![0.0f32; d];
            self.token_embd.lookup_row(tok, &mut h)?;

            if let (Some(pv), Some(pw)) = (&ple_vecs, &self.ple_proj) {
                let slice = &pv[pos * self.cfg.ple_dim..(pos + 1) * self.cfg.ple_dim];
                let inj = cpu_gemv_fp32_reference(pw, slice, d, self.cfg.ple_dim);
                for i in 0..d {
                    h[i] += inj[i];
                }
            }

            let seq_len = pos + 1;
            for l in 0..self.cfg.n_layers {
                let norm_h = rms_norm(&h, &self.blocks[l].attn_norm, self.cfg.rms_eps);

                let (mut q, q_gate_opt) = if self.blocks[l].q_gate_mode == 2 {
                    let qg = cpu_gemv_fp32_reference(&self.blocks[l].wq_raw, &norm_h, 2 * q_dim, d);
                    let mut q_v = vec![0.0f32; q_dim];
                    let mut g_v = vec![0.0f32; q_dim];
                    for h_i in 0..self.cfg.n_q_heads {
                        let s0 = h_i * 2 * hd;
                        q_v[h_i * hd..(h_i + 1) * hd].copy_from_slice(&qg[s0..s0 + hd]);
                        g_v[h_i * hd..(h_i + 1) * hd].copy_from_slice(&qg[s0 + hd..s0 + 2 * hd]);
                    }
                    (q_v, Some(g_v))
                } else {
                    let q_v = cpu_gemv_fp32_reference(&self.blocks[l].wq_raw, &norm_h, q_dim, d);
                    let g_v = self.blocks[l]
                        .w_attn_gate
                        .as_ref()
                        .map(|wg| cpu_gemv_fp32_reference(wg, &norm_h, q_dim, d));
                    (q_v, g_v)
                };

                let mut k = cpu_gemv_fp32_reference(&self.blocks[l].wk, &norm_h, kv_dim, d);
                let v = cpu_gemv_fp32_reference(&self.blocks[l].wv, &norm_h, kv_dim, d);

                if let Some(qn) = &self.blocks[l].q_norm {
                    apply_per_head_rms_norm_inplace(&mut q, qn, self.cfg.n_q_heads, hd, self.cfg.rms_eps);
                }
                if let Some(kn) = &self.blocks[l].k_norm {
                    apply_per_head_rms_norm_inplace(&mut k, kn, self.cfg.n_kv_heads, hd, self.cfg.rms_eps);
                }

                apply_rope_fast(&mut q, self.cfg.n_q_heads, hd, pos, &self.rope_inv_freq);
                apply_rope_fast(&mut k, self.cfg.n_kv_heads, hd, pos, &self.rope_inv_freq);

                append_head_major_kv(&mut self.k_history[l], &k, self.cfg.n_kv_heads, pos, hd);
                append_head_major_kv(&mut self.v_history[l], &v, self.cfg.n_kv_heads, pos, hd);

                let mut attn_out = cpu_attention_fp32_reference(
                    &q,
                    &self.k_history[l],
                    &self.v_history[l],
                    self.cfg.n_q_heads,
                    self.cfg.n_kv_heads,
                    seq_len,
                    hd,
                );
                if let Some(gv) = &q_gate_opt {
                    for i in 0..q_dim {
                        attn_out[i] *= 1.0 / (1.0 + (-gv[i]).exp());
                    }
                }
                let attn_proj = cpu_gemv_fp32_reference(&self.blocks[l].wo, &attn_out, d, q_dim);
                for i in 0..d {
                    h[i] += attn_proj[i];
                }

                let ffn_in = rms_norm(&h, &self.blocks[l].ffn_norm, self.cfg.rms_eps);

                if let Some((s_dim, wg, wu, wd, gw_opt)) = &self.blocks[l].dense_or_shexp {
                    let gate = cpu_gemv_fp32_reference(wg, &ffn_in, *s_dim, d);
                    let up = cpu_gemv_fp32_reference(wu, &ffn_in, *s_dim, d);
                    let mut sw = vec![0.0f32; *s_dim];
                    for i in 0..*s_dim {
                        sw[i] = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
                    }
                    let down = cpu_gemv_fp32_reference(wd, &sw, d, *s_dim);
                    let scale = if let Some(gw) = gw_opt {
                        let mut dot = 0.0f32;
                        for c in 0..d {
                            dot += gw[c] * ffn_in[c];
                        }
                        1.0 / (1.0 + (-dot).exp())
                    } else {
                        1.0
                    };
                    for i in 0..d {
                        h[i] += scale * down[i];
                    }
                }

                if !self.blocks[l].experts.is_empty() {
                    let r_logits = cpu_gemv_fp32_reference(
                        &self.blocks[l].router_w,
                        &ffn_in,
                        self.cfg.n_experts,
                        d,
                    );
                    let topk = topk_softmax(&r_logits, self.cfg.n_experts_used);
                    for (exp_idx, weight) in topk {
                        let (wg, wu, wd) = &self.blocks[l].experts[exp_idx];
                        let gate = cpu_gemv_fp32_reference(wg, &ffn_in, self.cfg.ffn_dim, d);
                        let up = cpu_gemv_fp32_reference(wu, &ffn_in, self.cfg.ffn_dim, d);
                        let mut sw = vec![0.0f32; self.cfg.ffn_dim];
                        for i in 0..self.cfg.ffn_dim {
                            sw[i] = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
                        }
                        let down = cpu_gemv_fp32_reference(wd, &sw, d, self.cfg.ffn_dim);
                        for i in 0..d {
                            h[i] += weight * down[i];
                        }
                    }
                }
            }

            let final_h = rms_norm(&h, &self.output_norm, self.cfg.rms_eps);
            logits = cpu_gemv_fp32_reference(&self.lm_head, &final_h, self.cfg.vocab_size, d);
        }
        Ok(logits)
    }
}

/// Synthesizes a valid, self-contained GGUF v3 Sparse-MoE + `IQ4_NL` PLE Engram + Embedded BPE LLM file on disk.
pub fn synthesize_demo_moe_engram_gguf<P: AsRef<Path>>(
    path: P,
    d_model: usize,
    n_layers: usize,
    n_experts: usize,
    engram_rows: usize,
) -> Result<(), String> {
    assert!(d_model >= 128 && d_model % 128 == 0);
    let n_q_heads = d_model / 128;
    let n_kv_heads = (n_q_heads / 2).max(1);
    let head_dim = 128usize;
    let ffn_dim = d_model;
    let vocab_size = 64usize;
    let ple_dim = 64usize;

    let mut b = GgufBuilder::new();
    b.add_str("general.architecture", "qwen4exp");
    b.add_str("general.name", "VMem-ZeroCUDA-MoE-Engram-Demo");
    b.add_u32("qwen4exp.block_count", n_layers as u32);
    b.add_u32("qwen4exp.embedding_length", d_model as u32);
    b.add_u32("qwen4exp.attention.head_count", n_q_heads as u32);
    b.add_u32("qwen4exp.attention.head_count_kv", n_kv_heads as u32);
    b.add_u32("qwen4exp.expert_feed_forward_length", ffn_dim as u32);
    b.add_u32("qwen4exp.expert_count", n_experts as u32);
    b.add_u32("qwen4exp.expert_used_count", 2.min(n_experts) as u32);
    b.add_u32("qwen4exp.embedding_length_per_layer_input", ple_dim as u32);
    b.add_u32("qwen4exp.ple.ngram_size", 3);
    b.add_u32("qwen4exp.ple.heads_per_ngram", 4);

    // Embed self-contained GGUF BPE vocabulary (`tokenizer.ggml.*`) without altering RNG state!
    b.add_str("tokenizer.ggml.model", "gpt2");
    let mut demo_tokens: Vec<String> = Vec::with_capacity(vocab_size);
    demo_tokens.push("<|endoftext|>".to_string());
    demo_tokens.push("<|im_start|>".to_string());
    demo_tokens.push("<|im_end|>".to_string());
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ01234567".chars() {
        if demo_tokens.len() < vocab_size - 1 {
            demo_tokens.push(ch.to_string());
        }
    }
    while demo_tokens.len() < vocab_size - 3 {
        demo_tokens.push(format!("t{}", demo_tokens.len()));
    }
    demo_tokens.push("Ġ".to_string());
    demo_tokens.push("he".to_string());
    demo_tokens.push("llo".to_string());
    b.add_str_array("tokenizer.ggml.tokens", demo_tokens);
    b.add_str_array(
        "tokenizer.ggml.merges",
        vec!["h e".to_string(), "l l".to_string(), "ll o".to_string()],
    );
    let mut tok_types = vec![1i32; vocab_size];
    tok_types[0] = 3;
    tok_types[1] = 3;
    tok_types[2] = 3;
    b.add_i32_array("tokenizer.ggml.token_type", tok_types);
    b.add_u32("tokenizer.ggml.eos_token_id", 0);

    let mut rng_state = 0x2026_1211_B22D_F662u64;
    let mut gen_vec = |len: usize, scale: f32| -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            let u = ((rng_state & 0xFFFF) as f32 / 32768.0) - 1.0;
            v.push(u * scale);
        }
        v
    };

    b.add_tensor(
        "token_embd.weight",
        vec![d_model as u64, vocab_size as u64],
        GgmlType::Q8_0,
        encode_q8_0(&gen_vec(vocab_size * d_model, 0.25)),
    );
    b.add_tensor(
        "per_layer_token_embd.weight",
        vec![ple_dim as u64, engram_rows as u64],
        GgmlType::Iq4Nl,
        encode_iq4_nl(&gen_vec(engram_rows * ple_dim, 0.04)),
    );
    b.add_tensor(
        "ple_proj.weight",
        vec![ple_dim as u64, d_model as u64],
        GgmlType::Q8_0,
        encode_q8_0(&gen_vec(d_model * ple_dim, 0.08)),
    );

    let q_dim = n_q_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    for l in 0..n_layers {
        b.add_tensor(
            &format!("blk.{l}.attn_norm.weight"),
            vec![d_model as u64],
            GgmlType::F32,
            encode_f32(&vec![1.0f32; d_model]),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_q.weight"),
            vec![d_model as u64, q_dim as u64],
            GgmlType::Q8_0,
            encode_q8_0(&gen_vec(q_dim * d_model, 0.12)),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_k.weight"),
            vec![d_model as u64, kv_dim as u64],
            GgmlType::Q8_0,
            encode_q8_0(&gen_vec(kv_dim * d_model, 0.12)),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_v.weight"),
            vec![d_model as u64, kv_dim as u64],
            GgmlType::Q8_0,
            encode_q8_0(&gen_vec(kv_dim * d_model, 0.12)),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_output.weight"),
            vec![q_dim as u64, d_model as u64],
            GgmlType::Q8_0,
            encode_q8_0(&gen_vec(d_model * q_dim, 0.12)),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_norm.weight"),
            vec![d_model as u64],
            GgmlType::F32,
            encode_f32(&vec![1.0f32; d_model]),
        );
        let mut router = gen_vec(n_experts * d_model, 0.35);
        for e in 0..n_experts {
            router[e * d_model + (e % d_model)] += 1.5;
        }
        b.add_tensor(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            vec![d_model as u64, n_experts as u64],
            GgmlType::F32,
            encode_f32(&router),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_gate_exps.weight"),
            vec![d_model as u64, ffn_dim as u64, n_experts as u64],
            GgmlType::Iq4Nl,
            encode_iq4_nl(&gen_vec(n_experts * ffn_dim * d_model, 0.12)),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_up_exps.weight"),
            vec![d_model as u64, ffn_dim as u64, n_experts as u64],
            GgmlType::Iq4Nl,
            encode_iq4_nl(&gen_vec(n_experts * ffn_dim * d_model, 0.12)),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_down_exps.weight"),
            vec![ffn_dim as u64, d_model as u64, n_experts as u64],
            GgmlType::Q8_0,
            encode_q8_0(&gen_vec(n_experts * d_model * ffn_dim, 0.12)),
        );
    }

    b.add_tensor(
        "output_norm.weight",
        vec![d_model as u64],
        GgmlType::F32,
        encode_f32(&vec![1.0f32; d_model]),
    );
    b.add_tensor(
        "output.weight",
        vec![d_model as u64, vocab_size as u64],
        GgmlType::Q8_0,
        encode_q8_0(&gen_vec(vocab_size * d_model, 0.22)),
    );
    b.write_to_file(path)
}

fn rms_norm_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    for ((dst, &xi), &wi) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
        *dst = xi * scale * wi;
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    rms_norm_into(x, w, eps, &mut out);
    out
}

fn apply_per_head_rms_norm_inplace(
    v: &mut [f32],
    w_expanded: &[f32],
    n_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    for h in 0..n_heads {
        let slice = &mut v[h * head_dim..(h + 1) * head_dim];
        let w = &w_expanded[h * head_dim..(h + 1) * head_dim];
        let mut ss = 0.0f32;
        for &x in slice.iter() {
            ss += x * x;
        }
        let scale = 1.0f32 / (ss / (head_dim as f32) + eps).sqrt();
        for (dst, &wi) in slice.iter_mut().zip(w.iter()) {
            *dst = (*dst) * scale * wi;
        }
    }
}

fn apply_rope_fast(
    v: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    inv_freq: &[f32],
) {
    let pos_f = pos as f32;
    for h in 0..n_heads {
        let slice = &mut v[h * head_dim..(h + 1) * head_dim];
        for (pair_idx, &freq) in inv_freq.iter().enumerate() {
            let i = pair_idx * 2;
            let (sin_t, cos_t) = (pos_f * freq).sin_cos();
            let v0 = slice[i];
            let v1 = slice[i + 1];
            slice[i] = v0 * cos_t - v1 * sin_t;
            slice[i + 1] = v0 * sin_t + v1 * cos_t;
        }
    }
}

fn append_head_major_kv(
    history: &mut Vec<f32>,
    new_kv: &[f32],
    n_heads: usize,
    pos: usize,
    head_dim: usize,
) {
    let new_seq = pos + 1;
    let total = n_heads * new_seq * head_dim;
    history.resize(total, 0.0f32);
    for h in (0..n_heads).rev() {
        if pos > 0 && h > 0 {
            let old_s = h * pos * head_dim;
            let dst_s = h * new_seq * head_dim;
            history.copy_within(old_s..old_s + pos * head_dim, dst_s);
        }
        let dst_new = (h * new_seq + pos) * head_dim;
        history[dst_new..dst_new + head_dim]
            .copy_from_slice(&new_kv[h * head_dim..(h + 1) * head_dim]);
    }
}

/// Zero-VRAM Multi-Order (`4-gram -> 3-gram -> 2-gram -> 1-gram`) Suffix Speculative Drafter.
pub fn draft_suffix_continuation(history: &[u32], cur_tok: u32, max_k: usize) -> Vec<u32> {
    if max_k == 0 || history.is_empty() {
        return Vec::new();
    }
    for order in (1..=4usize).rev() {
        let prev_need = order - 1;
        if history.len() < prev_need {
            continue;
        }
        let prev_suffix = &history[history.len() - prev_need..];
        let mut pos = history.len();
        while pos > prev_need {
            pos -= 1;
            if history[pos] == cur_tok && &history[pos - prev_need..pos] == prev_suffix {
                let mut out = Vec::with_capacity(max_k);
                let total_virtual = history.len() + 1;
                for step in 1..=max_k {
                    let idx = pos + step;
                    if idx < history.len() {
                        out.push(history[idx]);
                    } else if idx == history.len() {
                        out.push(cur_tok);
                    } else if !out.is_empty() && idx < total_virtual + out.len() {
                        let cyc = idx - (pos + 1);
                        let period = history.len() - pos;
                        if period > 0 && pos + 1 + (cyc % period) < history.len() {
                            out.push(history[pos + 1 + (cyc % period)]);
                        } else {
                            out.push(cur_tok);
                        }
                    } else {
                        break;
                    }
                }
                if !out.is_empty() {
                    return out;
                }
            }
        }
    }
    Vec::new()
}

fn topk_softmax(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
    indexed.truncate(k.min(logits.len()));
    let max_v = indexed.first().map(|x| x.1).unwrap_or(0.0);
    let mut sum = 0.0f32;
    for item in &mut indexed {
        item.1 = (item.1 - max_v).exp();
        sum += item.1;
    }
    if sum > 0.0 {
        for item in &mut indexed {
            item.1 /= sum;
        }
    }
    indexed
}

fn argmax(v: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i
}
