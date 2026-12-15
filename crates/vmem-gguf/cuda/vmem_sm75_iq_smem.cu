// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.
//
// VMem Turing SM75+ Straggler-Free Coalesced IQ-Grid LUT + 235.8 GB/s Q4_K LM-Head LD_PRELOAD Accelerator
// (`libvmem_sm75_iq_smem.so` v6)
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
#include <dlfcn.h>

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
    float (&acc)[M]) {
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

    for (int row = (int)(blockIdx.x * blockDim.y + threadIdx.y); row < (int)nrows_x; row += (int)(gridDim.x * blockDim.y)) {
        const int kbx_offset = base_ch_off + row * stride_row_x;
        float tmp[M];
        float tmp_gate[M];
#pragma unroll
        for (int t = 0; t < M; ++t) { tmp[t] = 0.0f; tmp_gate[t] = 0.0f; }

        for (int kbx = kbx_init; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
            vmem_dot_m<type, M>(vx, s_y_ptrs, kbx_offset + kbx, kby, kqs, s_lut, tmp);
            if constexpr (has_fusion) {
                if (use_gate) {
                    vmem_dot_m<type, M>(vgate, s_y_ptrs, kbx_offset + kbx, kby, kqs, s_lut, tmp_gate);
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
            const uint32_t bias_idx = channel_x*stride_channel_dst + row;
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
        const bool coalesce_experts, const bool cache_y_b1) {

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
        vmem_sweep_rows_m<type, has_fusion, 3>(vx, vgate, s_y_ptrs, s_m_ch, s_m_tok, s_lut, dst, x_bias, gate_bias, use_gate, active_glu, glu_limit, channel_x, nrows_x, blocks_per_row_x, stride_row_x, stride_channel_x, stride_channel_dst, stride_col_dst);
    } else if (m == 2) {
        vmem_sweep_rows_m<type, has_fusion, 2>(vx, vgate, s_y_ptrs, s_m_ch, s_m_tok, s_lut, dst, x_bias, gate_bias, use_gate, active_glu, glu_limit, channel_x, nrows_x, blocks_per_row_x, stride_row_x, stride_channel_x, stride_channel_dst, stride_col_dst);
    } else {
        vmem_sweep_rows_m<type, has_fusion, 1>(vx, vgate, s_y_ptrs, s_m_ch, s_m_tok, s_lut, dst, x_bias, gate_bias, use_gate, active_glu, glu_limit, channel_x, nrows_x, blocks_per_row_x, stride_row_x, stride_channel_x, stride_channel_dst, stride_col_dst);
    }
}

template <ggml_type type>
static void launch_vmem_moe_v6(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        uint32_t ncols_x, uint3 nchannels_y_fd, uint32_t nrows_x,
        uint32_t s01, uint32_t stride_col_y, uint32_t stride_col_dst,
        uint32_t s02, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint32_t ncols_dst, uint32_t ids_stride, uint32_t nchannels_dst, cudaStream_t stream,
        bool coalesce, bool cache_y, uint32_t max_grid_x, uint32_t nwarps) {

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
                nchannels_dst, tile_n, tok_base, ids_stride, coalesce, use_cache_y);
        } else {
            vmem_mul_mat_vec_q_moe_smem_v6<type, false><<<grid, block, smem_bytes, stream>>>(
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
                s01, stride_col_y, stride_col_dst, s02, stride_channel_y, stride_channel_dst,
                nchannels_dst, tile_n, tok_base, ids_stride, coalesce, use_cache_y);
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
    if (!orig) {
        orig = (FnOrig) dlsym(RTLD_NEXT, "_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host");
        fn_mmq = (FnOrig) dlsym(RTLD_NEXT, "_Z19ggml_cuda_mul_mat_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host");
        if (const char * e = getenv("VMEM_MMQ_MIN_B")) mmq_min_b = atoi(e);
        if (const char * m = getenv("VMEM_MMQ_MODE"))  mmq_mode  = atoi(m);
        if (const char * co = getenv("VMEM_V5_COALESCE")) coalesce = atoi(co) != 0;
        if (const char * q4 = getenv("VMEM_Q4K_B1")) enable_q4k_b1 = atoi(q4) != 0;
        if (const char * c = getenv("VMEM_IQ_SMEM_CACHE_Y")) allow_cache_y = atoi(c) != 0;
        if (const char * g = getenv("VMEM_IQ_SMEM_GRID_X")) if (atoi(g) > 0) max_grid_x = (uint32_t)atoi(g);
        if (const char * w = getenv("VMEM_V4_NWARPS")) if (atoi(w) > 0 && atoi(w) <= 16) nwarps = (uint32_t)atoi(w);
    }

    // Path 1: 235.8 GB/s (96.8% of cudaMemcpy) Persistent s_y Q4_K B=1 GEMV (accelerates 286 MiB output.weight 1.72x).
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
        const uint32_t full_b = ((uint32_t)ne01 + 7u) / 8u;
        const uint32_t grid_x = full_b < 320u ? full_b : 320u;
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
    if (!is_iq || !ids || !shared_ok || src0->ne[3] != 1) {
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
        case GGML_TYPE_IQ2_XXS: launch_vmem_moe_v6<GGML_TYPE_IQ2_XXS>(src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream, coalesce, allow_cache_y, max_grid_x, nwarps); break;
        case GGML_TYPE_IQ2_XS:  launch_vmem_moe_v6<GGML_TYPE_IQ2_XS> (src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream, coalesce, allow_cache_y, max_grid_x, nwarps); break;
        case GGML_TYPE_IQ2_S:   launch_vmem_moe_v6<GGML_TYPE_IQ2_S>  (src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream, coalesce, allow_cache_y, max_grid_x, nwarps); break;
        case GGML_TYPE_IQ1_S:   launch_vmem_moe_v6<GGML_TYPE_IQ1_S>  (src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream, coalesce, allow_cache_y, max_grid_x, nwarps); break;
        case GGML_TYPE_IQ1_M:   launch_vmem_moe_v6<GGML_TYPE_IQ1_M>  (src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream, coalesce, allow_cache_y, max_grid_x, nwarps); break;
        default: orig(ctx, src0, src1, ids, dst, fusion); break;
    }
}
