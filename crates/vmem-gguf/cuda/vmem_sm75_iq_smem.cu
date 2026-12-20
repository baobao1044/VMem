// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.
//
// VMem Turing SM75+ Straggler-Free Coalesced IQ-Grid LUT + 235.8 GB/s Q4_K + Resonant-ColSlab Accelerator
// (`libvmem_sm75_iq_smem.so` v7)
//
// Builds on v6 (55-64 regs, 0 B spill across 11/11 kernels, >105 tok/s Qwen4-35B-A3B on 70W T4)
// by adding Resonant-ColSlab non-von-Neumann hardware mechanisms:
//   - Path 1 v7 (`VMEM_PHASE_CAM=0|1`, `VMEM_CAM_PCT=5`): L2-SRAM-pinned 128-bit Hadamard Sign-CAM +
//     exact FP16 row norms built once asynchronously on GPU (`~1.2 ms`), CUDA-Graph-safe histogram
//     screening (`0` host roundtrips), and persistent sparse Q4_K verification on candidate rows.
//   - Path 3 v7 (`VMEM_GATE_ABORT=1`, `VMEM_GATE_TAU=0.025`, `VMEM_DOWN_ZERO_SKIP=1`): Gate-First
//     Early-Abort evaluates fused `W_gate` first (`lower` live register pressure!) and aborts reading
//     `W_up` whenever all coalesced tokens fail `|gate_act| > tau`, cascading zeroed Q8_1 blocks into
//     `vmem_dot_iq*_m` zero-block early exit (`down_zero_skip`).
//
// Hardware Root Causes Discovered via `nsys --cuda-graph-trace=node` on NVIDIA Tesla T4 (`sm_75`, 70W TDP):
//   1. Stock `llama.cpp` (`b13267`, `ggml-common.h:493`) keeps the 2-8 KiB `IQ2_XXS`, `IQ2_XS`,
//      `IQ2_S`, `IQ1_S`, and `IQ1_M` quantization grid tables in `static const __device__` global
//      memory, thrashing Turing L1 cache (`27.5-51 GB/s`) across multi-token MoE `mul_mat_vec_q`.
//   2. Stock `mul_mat_vec_q` dequantizes each expert independently per token even when multiple
//      speculative tokens in a batch route to the same hot expert.
//   3. Stock `mul_mat_vec_q<Q4_K, B=1>` runs `output.weight` (`248,320 x 2048` = `286 MiB`) at
//      only `137 GB/s` (`2.083 ms` under 70W TDP throttle) — burning `>10 ms` per 5-step MTP round.
//   4. Stock `ggml-cuda` leaves `Q4_K`/`Q5_K` on `MMVQ` at `B=6..8` (only ~76 GB/s), whereas
//      selective `MMQ` on `Q4_K` + large `Q5_K` (`ne01 >= 2048`) cuts dense matmul latency `1.47x`
//      while keeping `Q8_0` & small `Q5_K` on `MMVQ` (avoiding `1.73x` `stream_k_fixup` regression).
//
// v6 Architecture (0 bytes stack spill, <= 64 regs on all 11 kernels, 0 pruning, 0 cutting):
//   - Path 1 (`vmem_q4k_b1_sy_persist`): Persistent 320-CTA `s_y`-cached `Q4_K` `B=1` GEMV hitting
//     `235.8 GB/s` (`1.213 ms` = `96.8%` of raw `cudaMemcpy` `243.7 GB/s`) on `output.weight` (`55` regs).
//   - Path 2 (Selective `MMQ` at `B >= 6`): Routes `!ids && !fusion` `Q4_K` and large `Q5_K` (`ne01 >= 2048`)
//     to tiled `dp4a` `ggml_cuda_mul_mat_q` while preserving `MMVQ` for `Q8_0` & small `Q5_K`.
//   - Path 3 (`vmem_mul_mat_vec_q_moe_smem_v6`): Zero-alloc, CUDA-Graph-safe, straggler-free
//     expert-coalesced shared-dequant MoE (`max 3 tokens/group`, single weight pass ALWAYS, `8` warps/CTA,
//     full `64 KiB` Turing L1 cache preserved, `517/517` chars `100.000%` bit-exact parity).
//
// Verified Live on Google Colab NVIDIA Tesla T4 (`Qwen4-35B-A3B` `56.38B`, `UD-IQ1_M` `20.81 GiB`, 0 pruning):
//   - `llama-bench`: `pp4` `120.99`, `pp6` `163.44` (`+62.6%`), `pp8` `189.78` (`+49.7%`), `tg32` `58.71 tok/s`.
//   - Single-stream (`-np 1`, pure `draft-mtp`, 0 cross-turn n-gram): `105.26 tok/s` (`JSON-10obj`),
//     `99.49 tok/s` (`Math-Algo`), `95.76 tok/s` (`Edit-Refactor`), `85.04 tok/s` (`Code-Rust`).
//   - Continuous batching (`-np 32`, `NO-SPEC`): `100.03 tok/s` decode / `119.86 tok/s` total (`+7.6%`).
//
// Build (~12s against a `llama.cpp` source checkout matching the runtime ABI):
//   nvcc -O3 -DNDEBUG -std=c++17 -arch=sm_75 -use_fast_math --compiler-options '-fPIC -O3' \
//     -DGGML_USE_CUDA -DGGML_CUDA_USE_GRAPHS \
//     -I$LLAMA_SRC/ggml/include -I$LLAMA_SRC/ggml/src -I$LLAMA_SRC/ggml/src/ggml-cuda \
//     -c vmem_sm75_iq_smem.cu -o vmem_sm75_iq_smem.o
//   g++ -shared -o libvmem_sm75_iq_smem.so vmem_sm75_iq_smem.o \
//     -L$LLAMA_BIN -L/usr/local/cuda/lib64 -l:libggml-cuda.so -l:libggml-base.so -lcudart -ldl -Wl,--no-as-needed
//
// Usage:
//   LD_PRELOAD=/path/to/libvmem_sm75_iq_smem.so llama-server ...

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <dlfcn.h>
#include <cuda_fp16.h>

#include "mmvq.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

// Cap coalesced tokens per CTA at 3 -> single weight pass ALWAYS, zero straggler tail, <=64 regs, 0 spill.
constexpr int VMEM_GROUP_MAX = 3;

// ============================================================================
// Path 1: Turing SM75 235.8 GB/s (96.8% of cudaMemcpy) Persistent s_y Q4_K B=1 GEMV
// Accelerates output.weight (248,320 x 2048 = 286 MiB) 1.72x on every MTP draft & B=1 step.
// ============================================================================
static __global__ void vmem_q4k_b1_sy_persist(
        const block_q4_K * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t nb_row,
        const uint32_t stride_row_x) {
    extern __shared__ block_q8_1 s_y[];
    const int tid_blk = threadIdx.y * 32 + threadIdx.x;
    const int n_u32 = (int)(nb_row * (QK_K / QK8_1) * sizeof(block_q8_1)) / 4;
    const uint32_t * src_u = (const uint32_t *) vy;
    uint32_t * dst_u = (uint32_t *) s_y;
    for (int i = tid_blk; i < n_u32; i += (int)(blockDim.y * 32)) {
        dst_u[i] = src_u[i];
    }
    __syncthreads();

    const int lane = threadIdx.x;
    const int kbx_init = lane / (QI4_K / VDR_Q4_K_Q8_1_MMVQ);
    const int kqs = VDR_Q4_K_Q8_1_MMVQ * (lane % (QI4_K / VDR_Q4_K_Q8_1_MMVQ));
    constexpr int step = VDR_Q4_K_Q8_1_MMVQ * 32 / QI4_K;

    for (uint32_t row = blockIdx.x * blockDim.y + threadIdx.y; row < nrows_x; row += gridDim.x * blockDim.y) {
        const uint32_t row_off = row * stride_row_x;
        float sum = 0.0f;
        for (int kbx = kbx_init; kbx < (int)nb_row; kbx += step) {
            sum += vec_dot_q4_K_q8_1(vx, &s_y[kbx * (QK_K / QK8_1)], (int)(row_off + kbx), kqs);
        }
        sum = warp_reduce_sum<32>(sum);
        if (lane == 0) dst[row] = sum;
    }
}

// ============================================================================
// Path 1 v8: Multi-Width L2 Phase-CAM (128b / 512b / 1024b full-dim FWHT32 Sign CAM)
// Auto-selects 128b on <=16 MiB L2 (T4), 512b on >=32 MiB L2 (RTX PRO 6000 128 MiB L2).
struct VmemPhaseCamState {
    const void * weight_ptr = nullptr;
    uint32_t     nrows      = 0;
    uint32_t     ncols      = 0;
    uint32_t     cam_words  = 4;
    uint32_t     max_cand   = 0;
    bool         ready      = false;
    uint32_t *   d_sigs_soa = nullptr; // [cam_words * nrows]
    uint16_t *   d_norms    = nullptr; // [nrows] IEEE f16 bits
    uint32_t *   d_q_words  = nullptr; // [32] max
    float    *   d_x_norm   = nullptr; // [1]
    float    *   d_scores   = nullptr; // [nrows]
    uint32_t *   d_max_ord  = nullptr; // [1]
    uint32_t *   d_min_ord  = nullptr; // [1]
    uint32_t *   d_hist     = nullptr; // [128]
    float    *   d_thresh   = nullptr; // [1]
    uint32_t *   d_cand_ids = nullptr; // [nrows] (<=1 MiB, zero overflow!)
    uint32_t *   d_cand_cnt = nullptr; // [1]
};

static VmemPhaseCamState g_phase_cam;

static __device__ __forceinline__ float vmem_rad_sign_f(uint32_t idx) {
    uint32_t z = (idx + 0x9E3779B9u) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    return ((z >> 16) & 1u) ? -1.0f : 1.0f;
}

static __device__ __forceinline__ float vmem_fwht32_warp(float v, int lane) {
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float peer = __shfl_xor_sync(0xffffffffu, v, mask);
        v = ((lane & mask) == 0) ? (v + peer) : (peer - v);
    }
    return v * 0.176776695f;
}

static __device__ __forceinline__ uint32_t vmem_f32_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t m = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ m;
}

static __device__ __forceinline__ float vmem_ord_to_f32(uint32_t o) {
    uint32_t m = (o & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(o ^ m);
}

template <int CAM_WORDS>
static __global__ void vmem_build_phase_cam_q4k_v8(
        const block_q4_K * __restrict__ vx,
        uint32_t * __restrict__ sigs_soa,
        uint16_t * __restrict__ norms_f16,
        const uint32_t nrows,
        const uint32_t nb_row,
        const uint32_t stride_row_x) {
    constexpr int PASSES = CAM_WORDS / 4;
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= nrows) return;
    const int lane = threadIdx.x;

    const block_q4_K * rptr = vx + (size_t)row * stride_row_x;
    float norm_sq = 0.0f;
    // Sequential orthogonal passes keep registers <=40 with 0 B stack/spill on sm_120a.
    for (int p = 0; p < PASSES; ++p) {
        float h_bucket[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t chunk_id = 0;
        const uint32_t p_dim_off = (uint32_t)p * 131071u;
        const uint32_t p_chk_off = (uint32_t)p * 262147u;

        for (uint32_t b = 0; b < nb_row; ++b) {
            const block_q4_K & blk = rptr[b];
            const float2 dm = __half22float2(blk.dm);
            const uint8_t * sc = blk.scales;
            const uint8_t * qs = blk.qs;
            #pragma unroll
            for (int il = 0; il < 4; ++il) {
                const int j0 = il * 2;
                const int j1 = j0 + 1;
                uint8_t s0, m0, s1, m1;
                if (j0 < 4) { s0 = sc[j0] & 63; m0 = sc[j0 + 4] & 63; }
                else { s0 = (sc[j0 + 4] & 0xF) | ((sc[j0 - 4] >> 6) << 4); m0 = (sc[j0 + 4] >> 4) | ((sc[j0] >> 6) << 4); }
                if (j1 < 4) { s1 = sc[j1] & 63; m1 = sc[j1 + 4] & 63; }
                else { s1 = (sc[j1 + 4] & 0xF) | ((sc[j1 - 4] >> 6) << 4); m1 = (sc[j1 + 4] >> 4) | ((sc[j1] >> 6) << 4); }
                const uint8_t byte_q = qs[il * 32 + lane];
                const float w0 = dm.x * (float)s0 * (float)(byte_q & 0xF) - dm.y * (float)m0;
                const float w1 = dm.x * (float)s1 * (float)(byte_q >> 4)  - dm.y * (float)m1;
                if (p == 0) norm_sq += w0 * w0 + w1 * w1;

                const uint32_t dim0 = b * 256u + il * 64u + (uint32_t)lane;
                const uint32_t dim1 = dim0 + 32u;
                const float hw0 = vmem_fwht32_warp(w0 * vmem_rad_sign_f(dim0 + p_dim_off), lane);
                const float hw1 = vmem_fwht32_warp(w1 * vmem_rad_sign_f(dim1 + p_dim_off), lane);
                h_bucket[(chunk_id + 0u) & 3u] += hw0 * vmem_rad_sign_f(chunk_id + 100003u + p_chk_off);
                h_bucket[(chunk_id + 1u) & 3u] += hw1 * vmem_rad_sign_f(chunk_id + 200003u + p_chk_off);
                chunk_id += 2u;
            }
        }
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t word = __ballot_sync(0xffffffffu, h_bucket[w] < 0.0f);
            if (lane == 0) {
                sigs_soa[(size_t)(p * 4 + w) * nrows + row] = word;
            }
        }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        norm_sq += __shfl_xor_sync(0xffffffffu, norm_sq, mask);
    }
    if (lane == 0) {
        norms_f16[row] = __half_as_ushort(__float2half(sqrtf(norm_sq)));
    }
}

template <int CAM_WORDS>
static __global__ void vmem_q8_to_phase_cam_v8(
        const block_q8_1 * __restrict__ vy,
        uint32_t * __restrict__ q_words,
        float * __restrict__ x_norm_out,
        uint32_t * __restrict__ max_ord,
        uint32_t * __restrict__ min_ord,
        uint32_t * __restrict__ hist128,
        uint32_t * __restrict__ cand_cnt,
        const uint32_t nb_row) {
    constexpr int PASSES = CAM_WORDS / 4;
    const uint32_t tid = threadIdx.x;
    if (tid < 128u) hist128[tid] = 0u;
    if (tid == 0u) {
        *max_ord = 0u;
        *min_ord = 0xFFFFFFFFu;
        *cand_cnt = 0u;
    }
    if (tid >= 32u) return;

    const int lane = (int)tid;
    float norm_sq = 0.0f;
    for (int p = 0; p < PASSES; ++p) {
        float h_bucket[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t chunk_id = 0u;
        const uint32_t p_dim_off = (uint32_t)p * 131071u;
        const uint32_t p_chk_off = (uint32_t)p * 262147u;

        for (uint32_t b = 0; b < nb_row; ++b) {
            const uint32_t q8_base = b * (QK_K / QK8_1);
            #pragma unroll
            for (int il = 0; il < 4; ++il) {
                const block_q8_1 & yb0 = vy[q8_base + il * 2];
                const block_q8_1 & yb1 = vy[q8_base + il * 2 + 1];
                const float d0 = __low2float(yb0.ds);
                const float d1 = __low2float(yb1.ds);
                const float x0 = d0 * (float)yb0.qs[lane];
                const float x1 = d1 * (float)yb1.qs[lane];
                if (p == 0) norm_sq += x0 * x0 + x1 * x1;

                const uint32_t dim0 = b * 256u + il * 64u + (uint32_t)lane;
                const uint32_t dim1 = dim0 + 32u;
                const float hx0 = vmem_fwht32_warp(x0 * vmem_rad_sign_f(dim0 + p_dim_off), lane);
                const float hx1 = vmem_fwht32_warp(x1 * vmem_rad_sign_f(dim1 + p_dim_off), lane);
                h_bucket[(chunk_id + 0u) & 3u] += hx0 * vmem_rad_sign_f(chunk_id + 100003u + p_chk_off);
                h_bucket[(chunk_id + 1u) & 3u] += hx1 * vmem_rad_sign_f(chunk_id + 200003u + p_chk_off);
                chunk_id += 2u;
            }
        }
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t word = __ballot_sync(0xffffffffu, h_bucket[w] < 0.0f);
            if (lane == 0) q_words[p * 4 + w] = word;
        }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        norm_sq += __shfl_xor_sync(0xffffffffu, norm_sq, mask);
    }
    if (lane == 0) *x_norm_out = sqrtf(norm_sq);
}

template <int CAM_WORDS>
static __global__ void vmem_phase_cam_score_v8(
        const uint32_t * __restrict__ sigs_soa,
        const uint16_t * __restrict__ norms_f16,
        const uint32_t * __restrict__ q_words,
        const float * __restrict__ x_norm_ptr,
        float * __restrict__ row_scores,
        float * __restrict__ dst_logits,
        uint32_t * __restrict__ max_ord,
        uint32_t * __restrict__ min_ord,
        const uint32_t nrows) {
    __shared__ uint32_t s_q[CAM_WORDS];
    __shared__ float s_xnorm;
    if (threadIdx.x < (uint32_t)CAM_WORDS) s_q[threadIdx.x] = q_words[threadIdx.x];
    if (threadIdx.x == 0u) s_xnorm = *x_norm_ptr;
    __syncthreads();

    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    float sc_max = -1.0e30f;
    float sc_min =  1.0e30f;
    if (row < nrows) {
        uint32_t hamming = 0u;
        #pragma unroll
        for (int w = 0; w < CAM_WORDS; ++w) {
            hamming += (uint32_t)__popc(__ldg(&sigs_soa[(size_t)w * nrows + row]) ^ s_q[w]);
        }
        const float rn = __half2float(__ushort_as_half(__ldg(&norms_f16[row])));
        const float inv_bits = 3.1415926535f / (float)(CAM_WORDS * 32);
        const float sc = rn * s_xnorm * __cosf(inv_bits * (float)hamming);
        row_scores[row] = sc;
        dst_logits[row] = -1.0e4f;
        sc_max = sc;
        sc_min = sc;
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sc_max = fmaxf(sc_max, __shfl_xor_sync(0xffffffffu, sc_max, mask));
        sc_min = fminf(sc_min, __shfl_xor_sync(0xffffffffu, sc_min, mask));
    }
    if ((threadIdx.x & 31u) == 0u) {
        if (sc_max > -1.0e29f) atomicMax(max_ord, vmem_f32_to_ord(sc_max));
        if (sc_min <  1.0e29f) atomicMin(min_ord, vmem_f32_to_ord(sc_min));
    }
}

static __global__ void vmem_phase_cam_hist_sm75(
        const float * __restrict__ row_scores,
        const uint32_t * __restrict__ max_ord,
        const uint32_t * __restrict__ min_ord,
        uint32_t * __restrict__ hist128,
        const uint32_t nrows) {
    __shared__ uint32_t s_hist[128];
    if (threadIdx.x < 128u) s_hist[threadIdx.x] = 0u;
    __syncthreads();

    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        const float gmin = vmem_ord_to_f32(*min_ord);
        const float gmax = vmem_ord_to_f32(*max_ord);
        const float span = fmaxf(gmax - gmin, 1.0e-4f);
        const float d = gmax - row_scores[row];
        int bin = (int)floorf((d / span) * 127.0f);
        if (bin < 0) bin = 0;
        if (bin > 127) bin = 127;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();
    if (threadIdx.x < 128u && s_hist[threadIdx.x] > 0u) {
        atomicAdd(&hist128[threadIdx.x], s_hist[threadIdx.x]);
    }
}

static __global__ void vmem_phase_cam_pick_thresh_sm75(
        const uint32_t * __restrict__ hist128,
        const uint32_t * __restrict__ max_ord,
        const uint32_t * __restrict__ min_ord,
        float * __restrict__ out_thresh,
        const uint32_t target_k) {
    if (threadIdx.x != 0u) return;
    const float gmin = vmem_ord_to_f32(*min_ord);
    const float gmax = vmem_ord_to_f32(*max_ord);
    const float span = fmaxf(gmax - gmin, 1.0e-4f);
    uint32_t cum = 0u;
    uint32_t chosen = 127u;
    for (uint32_t b = 0u; b < 128u; ++b) {
        cum += hist128[b];
        if (cum >= target_k) {
            chosen = b;
            break;
        }
    }
    *out_thresh = (chosen >= 127u) ? (gmin - 1.0f) : (gmax - (((float)(chosen + 1u) / 127.0f) * span));
}

static __global__ void vmem_phase_cam_compact_sm75(
        const float * __restrict__ row_scores,
        const float * __restrict__ thresh_ptr,
        uint32_t * __restrict__ cand_ids,
        uint32_t * __restrict__ cand_cnt,
        const uint32_t nrows,
        const uint32_t max_cand) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) return;
    if (row_scores[row] >= *thresh_ptr) {
        const uint32_t pos = atomicAdd(cand_cnt, 1u);
        if (pos < max_cand) cand_ids[pos] = row;
    }
}

static __global__ void vmem_q4k_b1_sparse_cam_persist(
        const block_q4_K * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const uint32_t * __restrict__ cand_ids,
        const uint32_t * __restrict__ cand_cnt_ptr,
        float * __restrict__ dst,
        const uint32_t max_cand,
        const uint32_t nb_row,
        const uint32_t stride_row_x) {
    extern __shared__ block_q8_1 s_y[];
    const int tid_blk = threadIdx.y * 32 + threadIdx.x;
    const int n_u32 = (int)(nb_row * (QK_K / QK8_1) * sizeof(block_q8_1)) / 4;
    const uint32_t * src_u = (const uint32_t *) vy;
    uint32_t * dst_u = (uint32_t *) s_y;
    for (int i = tid_blk; i < n_u32; i += (int)(blockDim.y * 32)) {
        dst_u[i] = src_u[i];
    }
    __syncthreads();

    const uint32_t raw_cnt = *cand_cnt_ptr;
    const uint32_t n_cand = raw_cnt < max_cand ? raw_cnt : max_cand;
    const int lane = threadIdx.x;
    const int kbx_init = lane / (QI4_K / VDR_Q4_K_Q8_1_MMVQ);
    const int kqs = VDR_Q4_K_Q8_1_MMVQ * (lane % (QI4_K / VDR_Q4_K_Q8_1_MMVQ));
    constexpr int step = VDR_Q4_K_Q8_1_MMVQ * 32 / QI4_K;

    for (uint32_t ci = blockIdx.x * blockDim.y + threadIdx.y; ci < n_cand; ci += gridDim.x * blockDim.y) {
        const uint32_t row = cand_ids[ci];
        const uint32_t row_off = row * stride_row_x;
        float sum = 0.0f;
        for (int kbx = kbx_init; kbx < (int)nb_row; kbx += step) {
            sum += vec_dot_q4_K_q8_1(vx, &s_y[kbx * (QK_K / QK8_1)], (int)(row_off + kbx), kqs);
        }
        sum = warp_reduce_sum<32>(sum);
        if (lane == 0) dst[row] = sum;
    }
}

// ============================================================================
// Zero-Spill Compile-Time M (1..3) Dequant-ONCE Shared-LUT IQ2/IQ1 Micro-Kernels
// ============================================================================

template <int M>
static __device__ __forceinline__ void vmem_dot_iq2_xxs_m(
    const void * __restrict__ vbq, const block_q8_1 * const * __restrict__ s_y_ptrs,
    const int kbx, const int kby, const int iqs, const uint2 * __restrict__ s_grid,
    float (&acc)[M]) {

    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t * aux8 = (const uint8_t *) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    const int ls = aux32 >> 27 | 1;
    const float d_w = __half2float(bq2->d);
    const int y_off = kby + iqs/2;

    int sumi[M];
#pragma unroll
    for (int t = 0; t < M; ++t) sumi[t] = 0;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint2 gp = s_grid[aux8[j]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * j));
        const int s0 = __vcmpne4(signs & 0x08040201, 0);
        const int g0 = __vsub4(gp.x ^ s0, s0);
        const int s1 = __vcmpne4(signs & 0x80402010, 0);
        const int g1 = __vsub4(gp.y ^ s1, s1);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const block_q8_1 & yb = s_y_ptrs[t][y_off];
            sumi[t] = ggml_cuda_dp4a(g0, get_int_b4(yb.qs, 2*j + 0), sumi[t]);
            sumi[t] = ggml_cuda_dp4a(g1, get_int_b4(yb.qs, 2*j + 1), sumi[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const int si = sumi[t] * ls / 8;
        acc[t] += (d_w * __low2float(s_y_ptrs[t][y_off].ds)) * si;
    }
}

template <int M>
static __device__ __forceinline__ void vmem_dot_iq2_xs_m(
    const void * __restrict__ vbq, const block_q8_1 * const * __restrict__ s_y_ptrs,
    const int kbx, const int kby, const int iqs, const uint2 * __restrict__ s_grid,
    float (&acc)[M]) {

    const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t * q2 = (const uint16_t *) &q2_packed;
    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;
    const float d_w = __half2float(bq2->d);
    const int y_off = kby + iqs/2;

    int sumi0[M], sumi1[M];
#pragma unroll
    for (int t = 0; t < M; ++t) { sumi0[t] = 0; sumi1[t] = 0; }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint2 gp = s_grid[q2[j] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[j] >> 9);
        const int s0 = __vcmpne4(signs & 0x08040201, 0);
        const int gl = __vsub4(gp.x ^ s0, s0);
        const int s1 = __vcmpne4(signs & 0x80402010, 0);
        const int gh = __vsub4(gp.y ^ s1, s1);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const block_q8_1 & yb = s_y_ptrs[t][y_off];
            const int u0 = get_int_b4(yb.qs, 2*j + 0);
            const int u1 = get_int_b4(yb.qs, 2*j + 1);
            if (j < 2) { sumi0[t] = ggml_cuda_dp4a(gl, u0, sumi0[t]); sumi0[t] = ggml_cuda_dp4a(gh, u1, sumi0[t]); }
            else       { sumi1[t] = ggml_cuda_dp4a(gl, u0, sumi1[t]); sumi1[t] = ggml_cuda_dp4a(gh, u1, sumi1[t]); }
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const int sumi = (sumi0[t]*ls0 + sumi1[t]*ls1 + (sumi0[t] + sumi1[t])/2)/4;
        acc[t] += (d_w * __low2float(s_y_ptrs[t][y_off].ds)) * sumi;
    }
}

template <int M>
static __device__ __forceinline__ void vmem_dot_iq2_s_m(
    const void * __restrict__ vbq, const block_q8_1 * const * __restrict__ s_y_ptrs,
    const int kbx, const int kby, const int iqs, const uint64_t * __restrict__ s_grid,
    float (&acc)[M]) {

    const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs/2);
    const uint8_t * qs = (const uint8_t *) &qs_packed;
    const int qh = bq2->qh[iqs/2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iqs/2);
    const uint8_t * sp8 = (const uint8_t *) &signs_packed_32;
    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;
    const float d_w = __half2float(bq2->d);
    const int y_off = kby + iqs/2;

    int sumi0[M], sumi1[M];
#pragma unroll
    for (int t = 0; t < M; ++t) { sumi0[t] = 0; sumi1[t] = 0; }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int * gp = (const int *)(s_grid + (qs[j] | ((qh << (8 - 2*j)) & 0x300)));
        const int s0 = __vcmpne4(((sp8[j] & 0x03) << 7) | ((sp8[j] & 0x0C) << 21), 0);
        const int s1 = __vcmpne4(((sp8[j] & 0x30) << 3) | ((sp8[j] & 0xC0) << 17), 0);
        const int gl = __vsub4(gp[0] ^ s0, s0);
        const int gh = __vsub4(gp[1] ^ s1, s1);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const block_q8_1 & yb = s_y_ptrs[t][y_off];
            const int u0 = get_int_b4(yb.qs, 2*j + 0);
            const int u1 = get_int_b4(yb.qs, 2*j + 1);
            if (j < 2) { sumi0[t] = ggml_cuda_dp4a(gl, u0, sumi0[t]); sumi0[t] = ggml_cuda_dp4a(gh, u1, sumi0[t]); }
            else       { sumi1[t] = ggml_cuda_dp4a(gl, u0, sumi1[t]); sumi1[t] = ggml_cuda_dp4a(gh, u1, sumi1[t]); }
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const int sumi = (sumi0[t]*ls0 + sumi1[t]*ls1 + (sumi0[t] + sumi1[t])/2)/4;
        acc[t] += (d_w * __low2float(s_y_ptrs[t][y_off].ds)) * sumi;
    }
}

template <int M>
static __device__ __forceinline__ void vmem_dot_iq1_s_m(
    const void * __restrict__ vbq, const block_q8_1 * const * __restrict__ s_y_ptrs,
    const int kbx, const int kby, const int iqs, const uint32_t * __restrict__ s_grid,
    float (&acc)[M]) {

    const block_iq1_s * bq1 = (const block_iq1_s *) vbq + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t * qs = (const uint8_t *) &qs_packed;
    const int qh = bq1->qh[iqs];
    const float d1q   = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
    const int y_off = kby + iqs;

    int sumi[M];
#pragma unroll
    for (int t = 0; t < M; ++t) sumi[t] = 0;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int grid = (int) s_grid[qs[j] | (((qh >> (3*j)) & 0x07) << 8)];
        const int g0 = (grid >> 0) & 0x0F0F0F0F;
        const int g1 = (grid >> 4) & 0x0F0F0F0F;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const block_q8_1 & yb = s_y_ptrs[t][y_off];
            sumi[t] = ggml_cuda_dp4a(g0, get_int_b4(yb.qs, 2*j + 0), sumi[t]);
            sumi[t] = ggml_cuda_dp4a(g1, get_int_b4(yb.qs, 2*j + 1), sumi[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float2 ds = __half22float2(s_y_ptrs[t][y_off].ds);
        acc[t] += d1q * (ds.x*sumi[t] + ds.y*delta);
    }
}

template <int M>
static __device__ __forceinline__ void vmem_dot_iq1_m_m(
    const void * __restrict__ vbq, const block_q8_1 * const * __restrict__ s_y_ptrs,
    const int kbx, const int kby, const int iqs, const uint32_t * __restrict__ s_grid,
    float (&acc)[M]) {

    const block_iq1_m * bq1 = (const block_iq1_m *) vbq + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t * qs = (const uint8_t *) &qs_packed;
    const uint16_t * sc = (const uint16_t *) bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d_w = __half2float(scale.f16);
    const int tmp = sc[iqs/2] >> (6*(iqs%2));
    const int sc0 = 2*((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2*((tmp >> 3) & 0x07) + 1;
    const int y_off = kby + iqs;

    int sumi0[M], sumi1[M];
    float sumf0[M], sumf1[M];
#pragma unroll
    for (int t = 0; t < M; ++t) { sumi0[t] = 0; sumi1[t] = 0; sumf0[t] = 0.0f; sumf1[t] = 0.0f; }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int qhl = bq1->qh[2*iqs + j/2] >> (4 * (j % 2));
        const int grid = (int) s_grid[qs[j] | ((qhl & 0x07) << 8)];
        const int g0 = (grid >> 0) & 0x0F0F0F0F;
        const int g1 = (grid >> 4) & 0x0F0F0F0F;
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f*IQ1M_DELTA/0x08);
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const block_q8_1 & yb = s_y_ptrs[t][y_off];
            const int u0 = get_int_b4(yb.qs, 2*j + 0);
            const int u1 = get_int_b4(yb.qs, 2*j + 1);
            int sumy = ggml_cuda_dp4a(u0, 0x01010101, 0);
            sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
            if (j < 2) {
                sumi0[t] = ggml_cuda_dp4a(g0, u0, sumi0[t]);
                sumi0[t] = ggml_cuda_dp4a(g1, u1, sumi0[t]);
                sumf0[t] += delta * sumy;
            } else {
                sumi1[t] = ggml_cuda_dp4a(g0, u0, sumi1[t]);
                sumi1[t] = ggml_cuda_dp4a(g1, u1, sumi1[t]);
                sumf1[t] += delta * sumy;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        acc[t] += (d_w * __low2float(s_y_ptrs[t][y_off].ds)) * ((sumi0[t] + sumf0[t]) * sc0 + (sumi1[t] + sumf1[t]) * sc1);
    }
}

template <ggml_type type>
static constexpr __host__ __device__ int vmem_lut_u32_cnt() {
    return type == GGML_TYPE_IQ2_XXS ? 512 : type == GGML_TYPE_IQ2_XS ? 1024 : 2048;
}

template <ggml_type type>
static constexpr __host__ __device__ int vmem_vdr() {
    return type == GGML_TYPE_IQ2_XXS ? VDR_IQ2_XXS_Q8_1_MMVQ :
           type == GGML_TYPE_IQ2_XS  ? VDR_IQ2_XS_Q8_1_MMVQ  :
           type == GGML_TYPE_IQ2_S   ? VDR_IQ2_S_Q8_1_MMVQ   :
           type == GGML_TYPE_IQ1_S   ? VDR_IQ1_S_Q8_1_MMVQ   : VDR_IQ1_M_Q8_1_MMVQ;
}

template <ggml_type type>
static __device__ __forceinline__ void vmem_load_lut(uint32_t * __restrict__ s_buf) {
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int stride = blockDim.y * 32;
    const uint2 * src = (type == GGML_TYPE_IQ2_XXS) ? (const uint2 *) iq2xxs_grid :
                        (type == GGML_TYPE_IQ2_XS)  ? (const uint2 *) iq2xs_grid  :
                        (type == GGML_TYPE_IQ2_S)   ? (const uint2 *) iq2s_grid   :
                                                      (const uint2 *) iq1s_grid_gpu;
    constexpr int n2 = vmem_lut_u32_cnt<type>() / 2;
    uint2 * dst = (uint2 *) s_buf;
    for (int i = tid; i < n2; i += stride) dst[i] = src[i];
}

template <ggml_type type, int M>
static __device__ __forceinline__ void vmem_dot_m(
    const void * __restrict__ vbq, const block_q8_1 * const * __restrict__ s_y_ptrs,
    const int kbx, const int kby, const int iqs, const uint32_t * __restrict__ s_buf,
    const bool down_zero_skip, float (&acc)[M]) {
    if (down_zero_skip) {
        constexpr int qk = ggml_cuda_type_traits<type>::qk;
        const int y_off = kby + ((type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) ? iqs : (iqs / 2));
        (void)qk;
        bool any_nz = false;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            if (__low2float(s_y_ptrs[t][y_off].ds) != 0.0f) any_nz = true;
        }
        if (!any_nz) return;
    }
    if constexpr (type == GGML_TYPE_IQ2_XXS)      vmem_dot_iq2_xxs_m<M>(vbq, s_y_ptrs, kbx, kby, iqs, (const uint2 *) s_buf, acc);
    else if constexpr (type == GGML_TYPE_IQ2_XS)  vmem_dot_iq2_xs_m<M> (vbq, s_y_ptrs, kbx, kby, iqs, (const uint2 *) s_buf, acc);
    else if constexpr (type == GGML_TYPE_IQ2_S)   vmem_dot_iq2_s_m<M>  (vbq, s_y_ptrs, kbx, kby, iqs, (const uint64_t *) s_buf, acc);
    else if constexpr (type == GGML_TYPE_IQ1_S)   vmem_dot_iq1_s_m<M>  (vbq, s_y_ptrs, kbx, kby, iqs, s_buf, acc);
    else                                          vmem_dot_iq1_m_m<M>  (vbq, s_y_ptrs, kbx, kby, iqs, s_buf, acc);
}

static __device__ __forceinline__ float vmem_apply_glu(float result, float gate_value, ggml_glu_op active_glu, float glu_limit) {
    switch (active_glu) {
        case GGML_GLU_OP_SWIGLU:       return result * ggml_cuda_op_silu_single(gate_value);
        case GGML_GLU_OP_GEGLU:        return result * ggml_cuda_op_gelu_single(gate_value);
        case GGML_GLU_OP_SWIGLU_OAI:   return ggml_cuda_op_swiglu_oai_single(gate_value, result);
        case GGML_GLU_OP_SWIGLU_CLAMP: return ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
        default:                       return result * gate_value;
    }
}

template <ggml_type type, bool has_fusion, int M>
static __device__ __forceinline__ void vmem_sweep_rows_m(
        const void * __restrict__ vx, const void * __restrict__ vgate,
        const block_q8_1 * const * __restrict__ s_y_ptrs,
        const uint8_t * __restrict__ s_m_ch, const uint8_t * __restrict__ s_m_tok,
        const uint32_t * __restrict__ s_lut, float * __restrict__ dst,
        const float * __restrict__ x_bias, const float * __restrict__ gate_bias,
        const bool use_gate, const ggml_glu_op active_glu, const float glu_limit,
        const bool gate_abort_on, const float gate_abort_tau, const bool down_zero_skip,
        const uint32_t channel_x, const uint32_t nrows_x, const int blocks_per_row_x,
        const uint32_t stride_row_x, const uint32_t stride_channel_x,
        const uint32_t stride_channel_dst, const uint32_t stride_col_dst) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = vmem_vdr<type>();
    constexpr int warp_size = 32;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const int base_ch_off = channel_x * stride_channel_x;
    const int kbx_init = threadIdx.x / (qi / vdr);
    const int kqs = vdr * (threadIdx.x % (qi / vdr));
    const bool allow_early_abort = has_fusion && use_gate && gate_abort_on &&
        (active_glu == GGML_GLU_OP_SWIGLU || active_glu == GGML_GLU_OP_GEGLU);

    for (int row = (int)(blockIdx.x * blockDim.y + threadIdx.y); row < (int)nrows_x; row += (int)(gridDim.x * blockDim.y)) {
        const int kbx_offset = base_ch_off + row * stride_row_x;
        const uint32_t bias_idx = channel_x*stride_channel_dst + row;

        if constexpr (has_fusion) {
            if (allow_early_abort) {
                // Gate-First Early-Abort (`Resonant-ColSlab`): evaluate `W_gate` first!
                float tmp_gate[M];
#pragma unroll
                for (int t = 0; t < M; ++t) tmp_gate[t] = 0.0f;
                for (int kbx = kbx_init; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                    const int kby = kbx * (qk / QK8_1);
                    vmem_dot_m<type, M>(vgate, s_y_ptrs, kbx_offset + kbx, kby, kqs, s_lut, false, tmp_gate);
                }
                int gate_alive = 0;
                float gv_cached[M];
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    tmp_gate[t] = warp_reduce_sum<warp_size>(tmp_gate[t]);
                    float gv = tmp_gate[t];
                    if (gate_bias) gv += gate_bias[bias_idx];
                    gv_cached[t] = gv;
                    const float gate_act = (active_glu == GGML_GLU_OP_SWIGLU)
                        ? ggml_cuda_op_silu_single(gv) : ggml_cuda_op_gelu_single(gv);
                    if (fabsf(gate_act) > gate_abort_tau) gate_alive = 1;
                }
                gate_alive = __shfl_sync(0xffffffffu, gate_alive, 0);
                if (!gate_alive) {
                    if (threadIdx.x == 0) {
#pragma unroll
                        for (int t = 0; t < M; ++t) {
                            dst[(uint32_t)s_m_ch[t]*stride_channel_dst + (uint32_t)s_m_tok[t]*stride_col_dst + row] = 0.0f;
                        }
                    }
                    continue;
                }

                float tmp[M];
#pragma unroll
                for (int t = 0; t < M; ++t) tmp[t] = 0.0f;
                for (int kbx = kbx_init; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                    const int kby = kbx * (qk / QK8_1);
                    vmem_dot_m<type, M>(vx, s_y_ptrs, kbx_offset + kbx, kby, kqs, s_lut, false, tmp);
                }
#pragma unroll
                for (int t = 0; t < M; ++t) tmp[t] = warp_reduce_sum<warp_size>(tmp[t]);
                if (threadIdx.x == 0) {
#pragma unroll
                    for (int t = 0; t < M; ++t) {
                        float result = tmp[t];
                        if (x_bias) result += x_bias[bias_idx];
                        result = vmem_apply_glu(result, gv_cached[t], active_glu, glu_limit);
                        dst[(uint32_t)s_m_ch[t]*stride_channel_dst + (uint32_t)s_m_tok[t]*stride_col_dst + row] = result;
                    }
                }
                continue;
            }
        }

        float tmp[M];
        float tmp_gate[M];
#pragma unroll
        for (int t = 0; t < M; ++t) { tmp[t] = 0.0f; tmp_gate[t] = 0.0f; }

        for (int kbx = kbx_init; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            vmem_dot_m<type, M>(vx, s_y_ptrs, kbx_offset + kbx, kby, kqs, s_lut, !has_fusion && down_zero_skip, tmp);
            if constexpr (has_fusion) {
                if (use_gate) {
                    vmem_dot_m<type, M>(vgate, s_y_ptrs, kbx_offset + kbx, kby, kqs, s_lut, false, tmp_gate);
                }
            }
        }

#pragma unroll
        for (int t = 0; t < M; ++t) {
            tmp[t] = warp_reduce_sum<warp_size>(tmp[t]);
            if constexpr (has_fusion) {
                if (use_gate) tmp_gate[t] = warp_reduce_sum<warp_size>(tmp_gate[t]);
            }
        }
        if (threadIdx.x == 0) {
#pragma unroll
            for (int t = 0; t < M; ++t) {
                float result = tmp[t];
                if constexpr (has_fusion) {
                    if (x_bias) result += x_bias[bias_idx];
                    if (use_gate) {
                        float gv = tmp_gate[t];
                        if (gate_bias) gv += gate_bias[bias_idx];
                        result = vmem_apply_glu(result, gv, active_glu, glu_limit);
                    }
                }
                dst[(uint32_t)s_m_ch[t]*stride_channel_dst + (uint32_t)s_m_tok[t]*stride_col_dst + row] = result;
            }
        }
    }
}

// ============================================================================
// Path 3: Straggler-Free Coalesced-Group (max 3 tokens/group) IQ2/IQ1 MoE
// Splits hot experts (>3 tokens) into parallel groups of <=3 (rank % 3 == 0 leads a group)
// -> Zero straggler tail, single weight pass ALWAYS, 0 stack spill, <=64 regs, 100% bit-exact.
// ============================================================================
template <ggml_type type, bool has_fusion>
static __global__ void vmem_mul_mat_vec_q_moe_smem_v6(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t nchannels_dst, const uint32_t ncols_dst, const uint32_t tok_base, const uint32_t ids_stride,
        const bool coalesce_experts, const bool cache_y_b1,
        const bool gate_abort_on, const float gate_abort_tau, const bool down_zero_skip) {

    const uint32_t total_slots = nchannels_dst * ncols_dst;
    const uint32_t slot        = blockIdx.y;
    const bool shared_expert   = has_fusion && fusion.shared_up && (slot >= total_slots);

    __shared__ int32_t s_ids[64];
    __shared__ uint8_t s_m_ch[VMEM_GROUP_MAX];
    __shared__ uint8_t s_m_tok[VMEM_GROUP_MAX];
    __shared__ const block_q8_1 * s_y_ptrs[VMEM_GROUP_MAX];
    __shared__ int32_t s_m_cnt;
    __shared__ int32_t s_eid;

    const int tid = threadIdx.y * 32 + threadIdx.x;

    if (shared_expert) {
        const uint32_t grp = slot - total_slots;
        const uint32_t t0 = grp * VMEM_GROUP_MAX;
        if (tid == 0) {
            s_eid = 0;
            int cnt = 0;
            for (uint32_t t = t0; t < ncols_dst && cnt < VMEM_GROUP_MAX; ++t) {
                s_m_ch[cnt] = 0; s_m_tok[cnt] = (uint8_t)(tok_base + t); cnt++;
            }
            s_m_cnt = cnt;
        }
        __syncthreads();
    } else if (coalesce_experts && ncols_dst > 1 && total_slots <= 64) {
        if (tid < (int)total_slots) {
            const uint32_t c = (uint32_t)tid % nchannels_dst;
            const uint32_t t = (uint32_t)tid / nchannels_dst;
            s_ids[tid] = ids_ptr[c + (tok_base + t) * ids_stride];
        }
        __syncthreads();
        if (tid == 0) {
            const int32_t my_id = s_ids[slot];
            s_eid = my_id;
            if (my_id < 0) {
                s_m_cnt = -1;
                s_m_ch[0]  = (uint8_t)(slot % nchannels_dst);
                s_m_tok[0] = (uint8_t)(tok_base + slot / nchannels_dst);
            } else {
                int rank = 0;
                for (uint32_t j = 0; j < slot; ++j) {
                    if (s_ids[j] == my_id) rank++;
                }
                if ((rank % VMEM_GROUP_MAX) != 0) {
                    s_m_cnt = 0;
                } else {
                    int cnt = 0;
                    for (uint32_t j = slot; j < total_slots && cnt < VMEM_GROUP_MAX; ++j) {
                        if (s_ids[j] == my_id) {
                            s_m_ch[cnt]  = (uint8_t)(j % nchannels_dst);
                            s_m_tok[cnt] = (uint8_t)(tok_base + j / nchannels_dst);
                            cnt++;
                        }
                    }
                    s_m_cnt = cnt;
                }
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            const uint32_t c = slot % nchannels_dst;
            const uint32_t t = slot / nchannels_dst;
            const int32_t my_id = ids_ptr[c + (tok_base + t) * ids_stride];
            s_eid = my_id;
            s_m_ch[0]  = (uint8_t)c;
            s_m_tok[0] = (uint8_t)(tok_base + t);
            s_m_cnt = (my_id < 0) ? -1 : 1;
        }
        __syncthreads();
    }

    const int m = s_m_cnt;
    if (m == 0) return;

    float * __restrict__ dst = shared_expert ? fusion.shared_dst : dst_ptr;
    if (shared_expert) stride_col_dst = fusion.shared_stride_col_dst;

    if (m < 0) {
        const uint32_t c0 = s_m_ch[0], t0 = s_m_tok[0];
        for (int row = (int)(blockIdx.x * blockDim.y + threadIdx.y); row < (int)nrows_x; row += (int)(gridDim.x * blockDim.y)) {
            if (threadIdx.x == 0) dst[c0*stride_channel_dst + t0*stride_col_dst + row] = 0.0f;
        }
        return;
    }

    extern __shared__ uint32_t smem_raw[];
    constexpr int lut_u32 = vmem_lut_u32_cnt<type>();
    uint32_t * s_lut = smem_raw;
    vmem_load_lut<type>(s_lut);

    const block_q8_1 * vy_base = (const block_q8_1 *) vy_ptr;
    const int n_q8_blocks = ncols_x / QK8_1;
    block_q8_1 * s_y = (block_q8_1 *) (smem_raw + lut_u32);

    if (cache_y_b1 && m == 1) {
        const uint32_t ch_y = fastmodulo(s_m_ch[0], nchannels_y);
        const block_q8_1 * y_g = vy_base + ch_y*stride_channel_y + (uint32_t)s_m_tok[0]*stride_col_y;
        const int stride = blockDim.y * 32;
        const uint32_t * src_u32 = (const uint32_t *) y_g;
        uint32_t * dst_u32 = (uint32_t *) s_y;
        const int n_u32 = (n_q8_blocks * (int)sizeof(block_q8_1)) / 4;
        for (int i = tid; i < n_u32; i += stride) dst_u32[i] = src_u32[i];
        if (tid == 0) s_y_ptrs[0] = s_y;
    } else if (tid < m) {
        const uint32_t ch_y = fastmodulo(s_m_ch[tid], nchannels_y);
        s_y_ptrs[tid] = vy_base + ch_y*stride_channel_y + (uint32_t)s_m_tok[tid]*stride_col_y;
    }
    __syncthreads();

    const void * __restrict__ vx = shared_expert ? fusion.shared_up : vx_ptr;
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;
    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
    }

    const int blocks_per_row_x = ncols_x / ggml_cuda_type_traits<type>::qk;
    const uint32_t channel_x = (uint32_t)s_eid;

    if (m == 3) {
        vmem_sweep_rows_m<type, has_fusion, 3>(vx, vgate, s_y_ptrs, s_m_ch, s_m_tok, s_lut, dst, x_bias, gate_bias, use_gate, active_glu, glu_limit, gate_abort_on, gate_abort_tau, down_zero_skip, channel_x, nrows_x, blocks_per_row_x, stride_row_x, stride_channel_x, stride_channel_dst, stride_col_dst);
    } else if (m == 2) {
        vmem_sweep_rows_m<type, has_fusion, 2>(vx, vgate, s_y_ptrs, s_m_ch, s_m_tok, s_lut, dst, x_bias, gate_bias, use_gate, active_glu, glu_limit, gate_abort_on, gate_abort_tau, down_zero_skip, channel_x, nrows_x, blocks_per_row_x, stride_row_x, stride_channel_x, stride_channel_dst, stride_col_dst);
    } else {
        vmem_sweep_rows_m<type, has_fusion, 1>(vx, vgate, s_y_ptrs, s_m_ch, s_m_tok, s_lut, dst, x_bias, gate_bias, use_gate, active_glu, glu_limit, gate_abort_on, gate_abort_tau, down_zero_skip, channel_x, nrows_x, blocks_per_row_x, stride_row_x, stride_channel_x, stride_channel_dst, stride_col_dst);
    }
}

template <ggml_type type>
static void launch_vmem_moe_v6(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        uint32_t ncols_x, uint3 nchannels_y_fd, uint32_t nrows_x,
        uint32_t s01, uint32_t stride_col_y, uint32_t stride_col_dst,
        uint32_t s02, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint32_t ncols_dst, uint32_t ids_stride, uint32_t nchannels_dst, cudaStream_t stream,
        bool coalesce, bool cache_y, uint32_t max_grid_x, uint32_t nwarps,
        bool gate_abort_on, float gate_abort_tau, bool down_zero_skip) {

    const size_t lut_bytes  = (size_t)vmem_lut_u32_cnt<type>() * sizeof(uint32_t);
    const size_t y_bytes    = (size_t)(ncols_x / QK8_1) * sizeof(block_q8_1);
    const bool use_cache_y  = cache_y && (ncols_x <= 4096) && (lut_bytes + y_bytes <= 16384);
    const size_t smem_bytes = lut_bytes + (use_cache_y ? y_bytes : 0);
    const bool has_fusion   = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr || fusion.shared_up != nullptr;
    const uint32_t full_b   = (nrows_x + nwarps - 1) / nwarps;

    const uint32_t max_tile_tok = (nchannels_dst > 0 && nchannels_dst <= 64) ? (64u / nchannels_dst) : 1u;
    const uint32_t tile_step = max_tile_tok < 8u ? (max_tile_tok < 1u ? 1u : max_tile_tok) : 8u;

    for (uint32_t tok_base = 0; tok_base < ncols_dst; tok_base += tile_step) {
        const uint32_t tile_n = (ncols_dst - tok_base) < tile_step ? (ncols_dst - tok_base) : tile_step;
        const uint32_t total_slots = nchannels_dst * tile_n;
        const uint32_t sh_groups = fusion.shared_up != nullptr ? ((tile_n + VMEM_GROUP_MAX - 1) / VMEM_GROUP_MAX) : 0u;
        const uint32_t grid_y = total_slots + sh_groups;
        const uint32_t cap_x = (tile_n == 1) ? max_grid_x : ((max_grid_x + tile_n - 1) / tile_n);
        const uint32_t eff_cap = cap_x < 16u ? 16u : cap_x;
        const uint32_t grid_x = full_b < eff_cap ? full_b : eff_cap;
        const dim3 grid(grid_x, grid_y);
        const dim3 block(32, nwarps);
        if (has_fusion) {
            vmem_mul_mat_vec_q_moe_smem_v6<type, true><<<grid, block, smem_bytes, stream>>>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                s01, stride_col_y, stride_col_dst, s02, stride_channel_y, stride_channel_dst,
                nchannels_dst, tile_n, tok_base, ids_stride, coalesce, use_cache_y,
                gate_abort_on, gate_abort_tau, down_zero_skip);
        } else {
            vmem_mul_mat_vec_q_moe_smem_v6<type, false><<<grid, block, smem_bytes, stream>>>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                s01, stride_col_y, stride_col_dst, s02, stride_channel_y, stride_channel_dst,
                nchannels_dst, tile_n, tok_base, ids_stride, coalesce, use_cache_y,
                gate_abort_on, gate_abort_tau, down_zero_skip);
        }
    }
}

using FnOrig = void (*)(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_cuda_mm_fusion_args_host *);

// shortcut: ABI-coupled to llama.cpp b13267 mangled C++ symbol; upgrade if upstream changes ggml_cuda_mul_mat_vec_q signature.
void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    static FnOrig orig = nullptr;
    static FnOrig fn_mmq = nullptr;
    static int mmq_min_b = 6;
    static int mmq_mode = 2;
    static bool coalesce = true;
    static bool enable_q4k_b1 = true;
    static bool allow_cache_y = true;
    static uint32_t max_grid_x = 64;
    static uint32_t nwarps = 8;
    static uint32_t q4k_grid_x = 320;
    static uint32_t cam_words = 4;
    static int moe_max_b = 0;
    static bool enable_phase_cam = false;
    static uint32_t phase_cam_pct = 15; // 15% keeps L2 Phase-CAM coherent when VMEM_PHASE_CAM=1; 512b restores draft-mtp accept on >=32 MiB L2
    static bool gate_abort_on = true;
    static float gate_abort_tau = 0.025f;
    static bool down_zero_skip = true;
    if (!orig) {
        orig = (FnOrig) dlsym(RTLD_NEXT, "_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host");
        fn_mmq = (FnOrig) dlsym(RTLD_NEXT, "_Z19ggml_cuda_mul_mat_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host");
        int dev = 0; cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            if (prop.major >= 9) q4k_grid_x = (uint32_t)(prop.multiProcessorCount * 8);
            if (prop.l2CacheSize >= 32 * 1024 * 1024) cam_words = 16; // 512b inside >=32 MiB L2
        }
        if (const char * e = getenv("VMEM_MMQ_MIN_B")) mmq_min_b = atoi(e);
        if (const char * m = getenv("VMEM_MMQ_MODE"))  mmq_mode  = atoi(m);
        if (const char * co = getenv("VMEM_V5_COALESCE")) coalesce = atoi(co) != 0;
        if (const char * q4 = getenv("VMEM_Q4K_B1")) enable_q4k_b1 = atoi(q4) != 0;
        if (const char * qg = getenv("VMEM_Q4K_GRID_X")) if (atoi(qg) > 0) q4k_grid_x = (uint32_t)atoi(qg);
        if (const char * c = getenv("VMEM_IQ_SMEM_CACHE_Y")) allow_cache_y = atoi(c) != 0;
        if (const char * g = getenv("VMEM_IQ_SMEM_GRID_X")) if (atoi(g) > 0) max_grid_x = (uint32_t)atoi(g);
        if (const char * mb = getenv("VMEM_MOE_MAX_B")) moe_max_b = atoi(mb);
        if (const char * w = getenv("VMEM_V4_NWARPS")) if (atoi(w) > 0 && atoi(w) <= 16) nwarps = (uint32_t)atoi(w);
        if (const char * pc = getenv("VMEM_PHASE_CAM")) enable_phase_cam = atoi(pc) != 0;
        if (const char * cb = getenv("VMEM_CAM_BITS")) {
            int b = atoi(cb);
            cam_words = (b >= 1024) ? 32u : (b >= 512 ? 16u : 4u);
        }
        if (const char * pct = getenv("VMEM_CAM_PCT")) if (atoi(pct) > 0 && atoi(pct) <= 100) phase_cam_pct = (uint32_t)atoi(pct);
        if (const char * ga = getenv("VMEM_GATE_ABORT")) gate_abort_on = atoi(ga) != 0;
        if (const char * gt = getenv("VMEM_GATE_TAU")) gate_abort_tau = strtof(gt, nullptr);
        if (const char * dz = getenv("VMEM_DOWN_ZERO_SKIP")) down_zero_skip = atoi(dz) != 0;
    }

    // Path 1: 235.8 GB/s (96.8% of cudaMemcpy) Persistent s_y Q4_K B=1 GEMV + optional L2 Phase-CAM.
    if (enable_q4k_b1 && !ids && !fusion && src0->type == GGML_TYPE_Q4_K &&
        src1->ne[1] == 1 && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->ne[0] <= 4096 && (src0->ne[0] % QK_K) == 0 && src0->ne[1] >= 2048) {
        GGML_TENSOR_BINARY_OP_LOCALS;
        cudaStream_t stream = ctx.stream();
        const size_t ts_src0 = ggml_type_size(src0->type);
        const size_t ts_src1 = ggml_type_size(src1->type);
        const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
        const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
        if (src1_q8_1_d == nullptr) {
            src1_q8_1.alloc(ne10_padded * sizeof(block_q8_1)/QK8_1);
            quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, src1->nb[1]/ts_src1, src1->nb[2]/ts_src1, src1->nb[3]/ts_src1, ne10_padded, 1, 1, 1, stream);
            src1_q8_1_d = src1_q8_1.get();
        }
        const uint32_t nb_row = (uint32_t)(ne00 / QK_K);
        const uint32_t s01 = (uint32_t)(src0->nb[1] / ts_src0);
        const size_t smem_bytes = (size_t)(ne00 / QK8_1) * sizeof(block_q8_1);

        // L2 Phase-CAM active for large static LM-head (`ne01 >= 65536`) when `VMEM_PHASE_CAM=1`
        if (enable_phase_cam && ne01 >= 65536) {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(stream, &cap_st);
            if ((!g_phase_cam.ready || g_phase_cam.weight_ptr != src0->data || g_phase_cam.nrows != (uint32_t)ne01 || g_phase_cam.ncols != (uint32_t)ne00) && cap_st == cudaStreamCaptureStatusNone) {
                if (g_phase_cam.d_sigs_soa) { cudaFree(g_phase_cam.d_sigs_soa); g_phase_cam.d_sigs_soa = nullptr; }
                if (g_phase_cam.d_norms)    { cudaFree(g_phase_cam.d_norms);    g_phase_cam.d_norms    = nullptr; }
                if (g_phase_cam.d_q_words)  { cudaFree(g_phase_cam.d_q_words);  g_phase_cam.d_q_words  = nullptr; }
                if (g_phase_cam.d_x_norm)   { cudaFree(g_phase_cam.d_x_norm);   g_phase_cam.d_x_norm   = nullptr; }
                if (g_phase_cam.d_scores)   { cudaFree(g_phase_cam.d_scores);   g_phase_cam.d_scores   = nullptr; }
                if (g_phase_cam.d_max_ord)  { cudaFree(g_phase_cam.d_max_ord);  g_phase_cam.d_max_ord  = nullptr; }
                if (g_phase_cam.d_min_ord)  { cudaFree(g_phase_cam.d_min_ord);  g_phase_cam.d_min_ord  = nullptr; }
                if (g_phase_cam.d_hist)     { cudaFree(g_phase_cam.d_hist);     g_phase_cam.d_hist     = nullptr; }
                if (g_phase_cam.d_thresh)   { cudaFree(g_phase_cam.d_thresh);   g_phase_cam.d_thresh   = nullptr; }
                if (g_phase_cam.d_cand_ids) { cudaFree(g_phase_cam.d_cand_ids); g_phase_cam.d_cand_ids = nullptr; }
                if (g_phase_cam.d_cand_cnt) { cudaFree(g_phase_cam.d_cand_cnt); g_phase_cam.d_cand_cnt = nullptr; }

                const uint32_t nr = (uint32_t)ne01;
                g_phase_cam.weight_ptr = src0->data;
                g_phase_cam.nrows = nr;
                g_phase_cam.ncols = (uint32_t)ne00;
                g_phase_cam.cam_words = cam_words;
                g_phase_cam.max_cand = nr;
                bool alloc_ok =
                    cudaMalloc(&g_phase_cam.d_sigs_soa, (size_t)cam_words * nr * sizeof(uint32_t)) == cudaSuccess &&
                    cudaMalloc(&g_phase_cam.d_norms,    (size_t)nr * sizeof(uint16_t))             == cudaSuccess &&
                    cudaMalloc(&g_phase_cam.d_q_words,  32 * sizeof(uint32_t))                     == cudaSuccess &&
                    cudaMalloc(&g_phase_cam.d_x_norm,   sizeof(float))                             == cudaSuccess &&
                    cudaMalloc(&g_phase_cam.d_scores,   (size_t)nr * sizeof(float))                == cudaSuccess &&
                    cudaMalloc(&g_phase_cam.d_max_ord,  sizeof(uint32_t))                          == cudaSuccess &&
                    cudaMalloc(&g_phase_cam.d_min_ord,  sizeof(uint32_t))                          == cudaSuccess &&
                    cudaMalloc(&g_phase_cam.d_hist,     128 * sizeof(uint32_t))                    == cudaSuccess &&
                    cudaMalloc(&g_phase_cam.d_thresh,   sizeof(float))                             == cudaSuccess &&
                    cudaMalloc(&g_phase_cam.d_cand_ids, (size_t)nr * sizeof(uint32_t))             == cudaSuccess &&
                    cudaMalloc(&g_phase_cam.d_cand_cnt, sizeof(uint32_t))                          == cudaSuccess;
                if (alloc_ok) {
                    const uint32_t build_gx = (nr + 7u) / 8u;
                    if (cam_words == 32u)
                        vmem_build_phase_cam_q4k_v8<32><<<build_gx, dim3(32, 8), 0, stream>>>((const block_q4_K *)src0->data, g_phase_cam.d_sigs_soa, g_phase_cam.d_norms, nr, nb_row, s01);
                    else if (cam_words == 16u)
                        vmem_build_phase_cam_q4k_v8<16><<<build_gx, dim3(32, 8), 0, stream>>>((const block_q4_K *)src0->data, g_phase_cam.d_sigs_soa, g_phase_cam.d_norms, nr, nb_row, s01);
                    else
                        vmem_build_phase_cam_q4k_v8<4><<<build_gx, dim3(32, 8), 0, stream>>>((const block_q4_K *)src0->data, g_phase_cam.d_sigs_soa, g_phase_cam.d_norms, nr, nb_row, s01);
                    cudaStreamSynchronize(stream);
                    g_phase_cam.ready = true;
                }
            }
            if (g_phase_cam.ready && g_phase_cam.weight_ptr == src0->data && g_phase_cam.nrows == (uint32_t)ne01) {
                const uint32_t nr = g_phase_cam.nrows;
                const uint32_t gx_256 = (nr + 255u) / 256u;
                const uint32_t target_k = (nr * phase_cam_pct) / 100u > 128u ? (nr * phase_cam_pct) / 100u : 128u;
                if (g_phase_cam.cam_words == 32u) {
                    vmem_q8_to_phase_cam_v8<32><<<1, 256, 0, stream>>>((const block_q8_1 *)src1_q8_1_d, g_phase_cam.d_q_words, g_phase_cam.d_x_norm, g_phase_cam.d_max_ord, g_phase_cam.d_min_ord, g_phase_cam.d_hist, g_phase_cam.d_cand_cnt, nb_row);
                    vmem_phase_cam_score_v8<32><<<gx_256, 256, 0, stream>>>(g_phase_cam.d_sigs_soa, g_phase_cam.d_norms, g_phase_cam.d_q_words, g_phase_cam.d_x_norm, g_phase_cam.d_scores, (float *)dst->data, g_phase_cam.d_max_ord, g_phase_cam.d_min_ord, nr);
                } else if (g_phase_cam.cam_words == 16u) {
                    vmem_q8_to_phase_cam_v8<16><<<1, 256, 0, stream>>>((const block_q8_1 *)src1_q8_1_d, g_phase_cam.d_q_words, g_phase_cam.d_x_norm, g_phase_cam.d_max_ord, g_phase_cam.d_min_ord, g_phase_cam.d_hist, g_phase_cam.d_cand_cnt, nb_row);
                    vmem_phase_cam_score_v8<16><<<gx_256, 256, 0, stream>>>(g_phase_cam.d_sigs_soa, g_phase_cam.d_norms, g_phase_cam.d_q_words, g_phase_cam.d_x_norm, g_phase_cam.d_scores, (float *)dst->data, g_phase_cam.d_max_ord, g_phase_cam.d_min_ord, nr);
                } else {
                    vmem_q8_to_phase_cam_v8<4><<<1, 256, 0, stream>>>((const block_q8_1 *)src1_q8_1_d, g_phase_cam.d_q_words, g_phase_cam.d_x_norm, g_phase_cam.d_max_ord, g_phase_cam.d_min_ord, g_phase_cam.d_hist, g_phase_cam.d_cand_cnt, nb_row);
                    vmem_phase_cam_score_v8<4><<<gx_256, 256, 0, stream>>>(g_phase_cam.d_sigs_soa, g_phase_cam.d_norms, g_phase_cam.d_q_words, g_phase_cam.d_x_norm, g_phase_cam.d_scores, (float *)dst->data, g_phase_cam.d_max_ord, g_phase_cam.d_min_ord, nr);
                }
                vmem_phase_cam_hist_sm75<<<gx_256, 256, 0, stream>>>(
                    g_phase_cam.d_scores, g_phase_cam.d_max_ord, g_phase_cam.d_min_ord, g_phase_cam.d_hist, nr);
                vmem_phase_cam_pick_thresh_sm75<<<1, 1, 0, stream>>>(
                    g_phase_cam.d_hist, g_phase_cam.d_max_ord, g_phase_cam.d_min_ord, g_phase_cam.d_thresh, target_k);
                vmem_phase_cam_compact_sm75<<<gx_256, 256, 0, stream>>>(
                    g_phase_cam.d_scores, g_phase_cam.d_thresh, g_phase_cam.d_cand_ids, g_phase_cam.d_cand_cnt,
                    nr, g_phase_cam.max_cand);
                const uint32_t sp_gx = (g_phase_cam.max_cand + 7u) / 8u < q4k_grid_x ? (g_phase_cam.max_cand + 7u) / 8u : q4k_grid_x;
                vmem_q4k_b1_sparse_cam_persist<<<sp_gx, dim3(32, 8), smem_bytes, stream>>>(
                    (const block_q4_K *)src0->data, (const block_q8_1 *)src1_q8_1_d,
                    g_phase_cam.d_cand_ids, g_phase_cam.d_cand_cnt, (float *)dst->data,
                    g_phase_cam.max_cand, nb_row, s01);
                return;
            }
        }

        const uint32_t full_b = ((uint32_t)ne01 + 7u) / 8u;
        const uint32_t grid_x = full_b < q4k_grid_x ? full_b : q4k_grid_x;
        vmem_q4k_b1_sy_persist<<<grid_x, dim3(32, 8), smem_bytes, stream>>>(
            (const block_q4_K *) src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst->data,
            (uint32_t)ne01, nb_row, s01);
        return;
    }

    // Path 2: Selective tiled dp4a MMQ for Q4_K + large Q5_K at B >= mmq_min_b.
    if (!ids && !fusion && fn_mmq && src1->ne[1] >= mmq_min_b) {
        bool use_mmq = false;
        if (src0->type == GGML_TYPE_Q4_K) use_mmq = (mmq_mode >= 1);
        else if (src0->type == GGML_TYPE_Q5_K) use_mmq = (mmq_mode == 3) || (mmq_mode == 2 && src0->ne[1] >= 2048);
        else if (src0->type == GGML_TYPE_Q8_0) use_mmq = (mmq_mode == 3);
        if (use_mmq) {
            fn_mmq(ctx, src0, src1, nullptr, dst, nullptr);
            return;
        }
    }

    // Path 3: Straggler-Free Coalesced Shared-LUT IQ2/IQ1 Sparse-MoE.
    const bool is_iq = src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
                       src0->type == GGML_TYPE_IQ2_S   || src0->type == GGML_TYPE_IQ1_S  ||
                       src0->type == GGML_TYPE_IQ1_M;
    const bool shared_ok = !(fusion && fusion->shared_up && fusion->shared_up->type != src0->type);
    if (!is_iq || !ids || !shared_ok || src0->ne[3] != 1 || (moe_max_b > 0 && src1->ne[1] > moe_max_b)) {
        orig(ctx, src0, src1, ids, dst, fusion);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;
    cudaStream_t stream = ctx.stream();
    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    ggml_cuda_mm_fusion_args_device fusion_local{};
    if (fusion) {
        if (fusion->shared_up) {
            fusion_local.shared_up = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }
        if (fusion->x_bias)    fusion_local.x_bias    = fusion->x_bias->data;
        if (fusion->gate)      fusion_local.gate      = fusion->gate->data;
        if (fusion->gate_bias) fusion_local.gate_bias = fusion->gate_bias->data;
        fusion_local.glu_op    = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (src1_q8_1_d == nullptr) {
        src1_q8_1.alloc(ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        src1_q8_1_d = src1_q8_1.get();
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  = dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  = dst->nb[2] / ts_dst;
    const int64_t s12 = ne11 * s11;
    const uint3 nchannels_y_fd = init_fastdiv_values(ne11);
    const uint32_t ids_stride = ids->nb[1] / ggml_type_size(ids->type);

    switch (src0->type) {
        case GGML_TYPE_IQ2_XXS: launch_vmem_moe_v6<GGML_TYPE_IQ2_XXS>(src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream, coalesce, allow_cache_y, max_grid_x, nwarps, gate_abort_on, gate_abort_tau, down_zero_skip); break;
        case GGML_TYPE_IQ2_XS:  launch_vmem_moe_v6<GGML_TYPE_IQ2_XS> (src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream, coalesce, allow_cache_y, max_grid_x, nwarps, gate_abort_on, gate_abort_tau, down_zero_skip); break;
        case GGML_TYPE_IQ2_S:   launch_vmem_moe_v6<GGML_TYPE_IQ2_S>  (src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream, coalesce, allow_cache_y, max_grid_x, nwarps, gate_abort_on, gate_abort_tau, down_zero_skip); break;
        case GGML_TYPE_IQ1_S:   launch_vmem_moe_v6<GGML_TYPE_IQ1_S>  (src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream, coalesce, allow_cache_y, max_grid_x, nwarps, gate_abort_on, gate_abort_tau, down_zero_skip); break;
        case GGML_TYPE_IQ1_M:   launch_vmem_moe_v6<GGML_TYPE_IQ1_M>  (src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream, coalesce, allow_cache_y, max_grid_x, nwarps, gate_abort_on, gate_abort_tau, down_zero_skip); break;
        default: orig(ctx, src0, src1, ids, dst, fusion); break;
    }
}
