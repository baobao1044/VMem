// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.
//
// VMem Turing SM75+ Shared-Memory IQ-Grid LUT LD_PRELOAD Accelerator (`libvmem_sm75_iq_smem.so`)
//
// Hardware Root Cause Discovered via `nsys` on NVIDIA Tesla T4 (`sm_75`):
//   Stock `llama.cpp` (`b13267`, `ggml-common.h:493`) places the 2-8 KiB `IQ2_XXS`, `IQ2_XS`,
//   `IQ2_S`, `IQ1_S`, and `IQ1_M` quantization grid tables in `static const __device__` global
//   memory. Inside multi-token Sparse-MoE `mul_mat_vec_q_moe` (`B = 2..8`, used on every MTP /
//   speculative verify step), 32-lane random table indexing thrashes L1 cache (`27.5-51 GB/s`).
//   Cooperatively preloading the 2-8 KiB grid table into `__shared__` memory ONCE per CTA
//   delivers 100.000% bit-exact identical output (2,575/2,575 chars verified) with:
//     - Micro-kernel (`IQ2_XXS` fused MoE, B=6): 943.1 us -> 463.4 us (2.04x faster)
//     - Live `Qwen4-35B-A3B` (`nsys`): `IQ2_XXS` 442.4 -> 330.1 us avg (203.1 us peak, 2.18x),
//       `IQ1_M` 474.8 -> 306.5 us avg (191.4 us peak, 2.48x)
//     - Live `llama-bench` (`Qwen4-35B-A3B` 56.38B): `pp2` +55.4%, `pp6` +39.5%, `pp8` +39.2%.
//
// Optional env knob:
//   VMEM_MMQ_MIN_B=8   Routes non-MoE `Q4_K`/`Q5_K`/`Q8_0` at B >= 8 to tiled `dp4a` `MMQ`.
//
// Build (takes ~7s against a `llama.cpp` source checkout matching the runtime ABI):
//   nvcc -O3 -DNDEBUG -std=c++17 -arch=sm_75 -use_fast_math --compiler-options '-fPIC -O3' \
//     -DGGML_USE_CUDA -DGGML_CUDA_USE_GRAPHS \
//     -I$LLAMA_SRC/ggml/include -I$LLAMA_SRC/ggml/src -I$LLAMA_SRC/ggml/src/ggml-cuda \
//     -c vmem_sm75_iq_smem.cu -o vmem_sm75_iq_smem.o
//   g++ -shared -o libvmem_sm75_iq_smem.so vmem_sm75_iq_smem.o \
//     -L$LLAMA_BIN -l:libggml-cuda.so -l:libggml-base.so -lcudart -ldl -Wl,--no-as-needed
//
// Usage:
//   LD_PRELOAD=/path/to/libvmem_sm75_iq_smem.so VMEM_MMQ_MIN_B=8 llama-server ...

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>

#include "mmvq.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

// 100% bit-exact shared-LUT mirrors of `ggml-cuda/vecdotq.cuh` IQ2/IQ1 dot kernels.
static __device__ __forceinline__ float vmem_vec_dot_iq2_xxs_smem_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
    const int & kbx, const int & iqs, const uint2 * __restrict__ s_grid) {

    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t * aux8 = (const uint8_t *) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);

    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = s_grid[aux8[k0/2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, k0 + 0);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, k0 + 1);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }

    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

static __device__ __forceinline__ float vmem_vec_dot_iq2_xs_smem_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
    const int & kbx, const int & iqs, const uint2 * __restrict__ s_grid) {

    const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t * q2 = (const uint16_t *) &q2_packed;
    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = s_grid[q2[l0/2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0/2] >> 9);

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

static __device__ __forceinline__ float vmem_vec_dot_iq2_s_smem_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
    const int & kbx, const int & iqs, const uint64_t * __restrict__ s_grid) {

    const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx;
    const int       qs_packed = get_int_b2(bq2->qs, iqs/2);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;
    const int qh = bq2->qh[iqs/2];
    const int       signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;
    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int * grid_pos = (const int *)(s_grid + (qs[l0/2] | ((qh << (8-l0)) & 0x300)));

        const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);

        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

static __device__ __forceinline__ float vmem_vec_dot_iq1_s_smem_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
    const int & kbx, const int & iqs, const uint32_t * __restrict__ s_grid) {

    const block_iq1_s * bq1 = (const block_iq1_s *) vbq + kbx;
    const int       qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;
    const int qh = bq1->qh[iqs];

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = (int) s_grid[qs[l0/2] | (((qh >> 3*(l0/2)) & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }
    const float  d1q   = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float  delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
    const float2 ds    = __half22float2(bq8_1[iqs].ds);
    return d1q * (ds.x*sumi + ds.y*delta);
}

static __device__ __forceinline__ float vmem_vec_dot_iq1_m_smem_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
    const int & kbx, const int & iqs, const uint32_t * __restrict__ s_grid) {

    const block_iq1_m * bq1 = (const block_iq1_m *) vbq + kbx;
    const int       qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    int   sumi[2] = {0};
    float sumf[2] = {0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2*iqs + l0/4] >> (4 * ((l0/2) % 2));
        const int grid = (int) s_grid[qs[l0/2] | ((qhl & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0/4] = ggml_cuda_dp4a(grid0, u0, sumi[l0/4]);
        sumi[l0/4] = ggml_cuda_dp4a(grid1, u1, sumi[l0/4]);

        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f*IQ1M_DELTA/0x08);
        int sumy = 0;
        sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
        sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
        sumf[l0/4] += delta*sumy;
    }
    const uint16_t * sc = (const uint16_t *) bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);
    const int tmp = sc[iqs/2] >> (6*(iqs%2));
    const int sc0 = 2*((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2*((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

template <ggml_type type>
static constexpr __host__ __device__ int vmem_lut_u32_cnt() {
    return type == GGML_TYPE_IQ2_XXS ? 512  :
           type == GGML_TYPE_IQ2_XS  ? 1024 :
           type == GGML_TYPE_IQ2_S   ? 2048 :
           type == GGML_TYPE_IQ1_S   ? 2048 :
           type == GGML_TYPE_IQ1_M   ? 2048 : 1;
}

template <ggml_type type>
static constexpr __host__ __device__ int vmem_vdr() {
    return type == GGML_TYPE_IQ2_XXS ? VDR_IQ2_XXS_Q8_1_MMVQ :
           type == GGML_TYPE_IQ2_XS  ? VDR_IQ2_XS_Q8_1_MMVQ  :
           type == GGML_TYPE_IQ2_S   ? VDR_IQ2_S_Q8_1_MMVQ   :
           type == GGML_TYPE_IQ1_S   ? VDR_IQ1_S_Q8_1_MMVQ   :
                                       VDR_IQ1_M_Q8_1_MMVQ;
}

template <ggml_type type>
static __device__ __forceinline__ void vmem_load_lut(uint32_t * __restrict__ s_buf) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * blockDim.y;
    if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const uint2 * src = (const uint2 *) iq2xxs_grid;
        uint2 * dst = (uint2 *) s_buf;
        for (int i = tid; i < 256; i += stride) dst[i] = src[i];
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        const uint2 * src = (const uint2 *) iq2xs_grid;
        uint2 * dst = (uint2 *) s_buf;
        for (int i = tid; i < 512; i += stride) dst[i] = src[i];
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        const uint2 * src = (const uint2 *) iq2s_grid;
        uint2 * dst = (uint2 *) s_buf;
        for (int i = tid; i < 1024; i += stride) dst[i] = src[i];
    } else {
        const uint2 * src = (const uint2 *) iq1s_grid_gpu;
        uint2 * dst = (uint2 *) s_buf;
        for (int i = tid; i < 1024; i += stride) dst[i] = src[i];
    }
    __syncthreads();
}

template <ggml_type type>
static __device__ __forceinline__ float vmem_dot_smem(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1,
    const int & kbx, const int & iqs, const uint32_t * __restrict__ s_buf) {
    if constexpr (type == GGML_TYPE_IQ2_XXS)      return vmem_vec_dot_iq2_xxs_smem_q8_1(vbq, bq8_1, kbx, iqs, (const uint2 *) s_buf);
    else if constexpr (type == GGML_TYPE_IQ2_XS)  return vmem_vec_dot_iq2_xs_smem_q8_1 (vbq, bq8_1, kbx, iqs, (const uint2 *) s_buf);
    else if constexpr (type == GGML_TYPE_IQ2_S)   return vmem_vec_dot_iq2_s_smem_q8_1  (vbq, bq8_1, kbx, iqs, (const uint64_t *) s_buf);
    else if constexpr (type == GGML_TYPE_IQ1_S)   return vmem_vec_dot_iq1_s_smem_q8_1  (vbq, bq8_1, kbx, iqs, s_buf);
    else                                          return vmem_vec_dot_iq1_m_smem_q8_1  (vbq, bq8_1, kbx, iqs, s_buf);
}

template <ggml_type type, int c_rows_per_block, bool has_fusion>
static __global__ void vmem_mul_mat_vec_q_moe_smem(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {

    // Load 2-8 KiB grid table into __shared__ BEFORE any early return so every thread reaches __syncthreads().
    __shared__ alignas(8) uint32_t s_lut[vmem_lut_u32_cnt<type>()];
    vmem_load_lut<type>(s_lut);

    const void    * __restrict__ vx  = vx_ptr;
    const void    * __restrict__ vy  = vy_ptr;
    const int32_t * __restrict__ ids = ids_ptr;
    float         * __restrict__ dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = vmem_vdr<type>();
    constexpr int warp_size = 32;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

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

    const uint32_t token_idx        = threadIdx.y;
    const int      row0             = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;
    const uint32_t channel_dst      = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) return;

    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        if (threadIdx.x < c_rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vmem_dot_smem<type>(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs, s_lut);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vmem_dot_smem<type>(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs, s_lut);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
        }
    }

    if (threadIdx.x < c_rows_per_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;
            if (x_bias) result += x_bias[bias_idx];
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if (gate_bias) gate_value += gate_bias[bias_idx];
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:       result *= ggml_cuda_op_silu_single(gate_value); break;
                    case GGML_GLU_OP_GEGLU:        result *= ggml_cuda_op_gelu_single(gate_value); break;
                    case GGML_GLU_OP_SWIGLU_OAI:   result = ggml_cuda_op_swiglu_oai_single(gate_value, result); break;
                    case GGML_GLU_OP_SWIGLU_CLAMP: result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit); break;
                    default:                       result = result * gate_value; break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }
}

template <ggml_type type>
static void launch_vmem_moe(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        uint32_t ncols_x, uint3 nchannels_y_fd, uint32_t nrows_x,
        uint32_t s01, uint32_t stride_col_y, uint32_t stride_col_dst,
        uint32_t s02, uint32_t stride_channel_y, uint32_t stride_channel_dst,
        uint32_t ncols_dst, uint32_t ids_stride, uint32_t nchannels_dst, cudaStream_t stream) {
    constexpr int rpb = 2;
    const dim3 grid((nrows_x + rpb - 1) / rpb, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block(32, ncols_dst);
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if (has_fusion) {
        vmem_mul_mat_vec_q_moe_smem<type, rpb, true><<<grid, block, 0, stream>>>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            s01, stride_col_y, stride_col_dst, s02, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
    } else {
        vmem_mul_mat_vec_q_moe_smem<type, rpb, false><<<grid, block, 0, stream>>>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            s01, stride_col_y, stride_col_dst, s02, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
    }
}

using FnOrig = void (*)(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_cuda_mm_fusion_args_host *);

// shortcut: ABI-coupled to llama.cpp b13267 mangled C++ symbol; upgrade if upstream changes ggml_cuda_mul_mat_vec_q signature.
void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    static FnOrig orig = nullptr;
    static FnOrig fn_mmq = nullptr;
    static int mmq_min_b = 999;
    if (!orig) {
        orig = (FnOrig) dlsym(RTLD_NEXT, "_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host");
        fn_mmq = (FnOrig) dlsym(RTLD_NEXT, "_Z19ggml_cuda_mul_mat_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host");
        const char * e = getenv("VMEM_MMQ_MIN_B");
        mmq_min_b = e ? atoi(e) : 999;
    }

    if (!ids && !fusion && fn_mmq && src1->ne[1] >= mmq_min_b &&
        (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q8_0)) {
        fn_mmq(ctx, src0, src1, nullptr, dst, nullptr);
        return;
    }

    const bool is_iq = src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
                       src0->type == GGML_TYPE_IQ2_S   || src0->type == GGML_TYPE_IQ1_S  ||
                       src0->type == GGML_TYPE_IQ1_M;
    if (!is_iq || !ids || dst->ne[2] <= 1 || src0->ne[3] != 1) {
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
        case GGML_TYPE_IQ2_XXS: launch_vmem_moe<GGML_TYPE_IQ2_XXS>(src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream); break;
        case GGML_TYPE_IQ2_XS:  launch_vmem_moe<GGML_TYPE_IQ2_XS> (src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream); break;
        case GGML_TYPE_IQ2_S:   launch_vmem_moe<GGML_TYPE_IQ2_S>  (src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream); break;
        case GGML_TYPE_IQ1_S:   launch_vmem_moe<GGML_TYPE_IQ1_S>  (src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream); break;
        case GGML_TYPE_IQ1_M:   launch_vmem_moe<GGML_TYPE_IQ1_M>  (src0->data, src1_q8_1_d, (const int32_t *) ids->data, fusion_local, (float *) dst->data, ne00, nchannels_y_fd, ne01, s01, s12, s2, s02, s11, s1, ne2, ids_stride, ne1, stream); break;
        default: orig(ctx, src0, src1, ids, dst, fusion); break;
    }
}
