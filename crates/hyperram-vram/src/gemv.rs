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

/// Strict portable OpenCL C 1.2 source for FP32 GEMV, Unfused INT4->FP32 Dequant, and
/// HyperVRAM Fused In-Register INT4 GEMV (zero OpenCL 2.0+ subgroup extensions).
pub const GEMV_OPENCL_SOURCE: &str = r#"
inline float dot_u32_q4(uint u, __local const float* xp) {
    float s = 0.0f;
    s = mad((float)( u        & 0xFu), xp[0], s);
    s = mad((float)((u >>  4) & 0xFu), xp[1], s);
    s = mad((float)((u >>  8) & 0xFu), xp[2], s);
    s = mad((float)((u >> 12) & 0xFu), xp[3], s);
    s = mad((float)((u >> 16) & 0xFu), xp[4], s);
    s = mad((float)((u >> 20) & 0xFu), xp[5], s);
    s = mad((float)((u >> 24) & 0xFu), xp[6], s);
    s = mad((float)( u >> 28        ), xp[7], s);
    return s;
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

// HyperVRAM Fused INT4 In-Register GEMV:
// 128 threads/workgroup = 4 rows x 32 lanes (each lane processes one 32-weight group per tile).
// Caches 1024-element x tiles + 32 group sums in __local memory across all 4 rows,
// dequantizes & multiplies inside registers, and writes only M output f32 values.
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
    const uint row = grp * 4u + sub_row;

    __local float x_tile[1024];
    __local float x_gsum[32];
    __local float scratch[128];

    float row_smin = 0.0f;
    float row_step = 0.0f;
    float row_scale_step = 0.0f;
    if (row < m) {
        float2 sp = super_params[row];
        row_smin = sp.x;
        row_step = sp.y;
        row_scale_step = sp.y * (1.0f / 15.0f);
    }

    float acc = 0.0f;

    for (uint g_base = 0u; g_base < groups_per_row; g_base += 32u) {
        const uint rem = groups_per_row - g_base;
        const uint tile_groups = (rem < 32u) ? rem : 32u;
        const uint tile_f4 = tile_groups * 8u;

        for (uint idx4 = lid; idx4 < tile_f4; idx4 += 128u) {
            float4 xv = x4[g_base * 8u + idx4];
            uint dst = idx4 * 4u;
            x_tile[dst + 0u] = xv.x;
            x_tile[dst + 1u] = xv.y;
            x_tile[dst + 2u] = xv.z;
            x_tile[dst + 3u] = xv.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < tile_groups) {
            uint xb = lid * 32u;
            float gs = 0.0f;
            for (uint j = 0u; j < 32u; ++j) {
                gs += x_tile[xb + j];
            }
            x_gsum[lid] = gs;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (row < m && lane < tile_groups) {
            const uint g = row * groups_per_row + (g_base + lane);
            const uint4 qw = packed_q4_u4[g];
            const uint pair = packed_meta[g >> 1];
            const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
            const float g_scale = (float)(pm & 0xFFu) * row_scale_step;
            const float g_min = mad((float)(pm >> 8), row_step, row_smin);

            __local const float* xp = &x_tile[lane * 32u];
            const float sum_qx = dot_u32_q4(qw.x, xp)
                               + dot_u32_q4(qw.y, xp + 8)
                               + dot_u32_q4(qw.z, xp + 16)
                               + dot_u32_q4(qw.w, xp + 24);
            acc = mad(g_scale, sum_qx, mad(g_min, x_gsum[lane], acc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    scratch[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = 16u; s > 0u; s >>= 1u) {
        if (lane < s) {
            scratch[lid] += scratch[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0u && row < m) {
        y[row] = scratch[lid];
    }
}
"#;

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
unsafe fn cpu_gemv_int4_avx2_impl(
    w_q4: &Group32Int4Tensor,
    x: &[f32],
    m: usize,
    k: usize,
    y: &mut [f32],
) {
    use core::arch::x86_64::*;

    let groups_per_row = k / GROUP_SIZE;
    let mut x_group_sums = vec![0.0f32; groups_per_row];
    for cg in 0..groups_per_row {
        let xp = x.as_ptr().add(cg * GROUP_SIZE);
        let v0 = _mm256_loadu_ps(xp);
        let v1 = _mm256_loadu_ps(xp.add(8));
        let v2 = _mm256_loadu_ps(xp.add(16));
        let v3 = _mm256_loadu_ps(xp.add(24));
        let sum256 = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
        x_group_sums[cg] = hsum256_ps(sum256);
    }

    let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    let mask_0f = _mm256_set1_epi32(0x0F);

    let q4_ptr = w_q4.packed_q4.as_ptr();
    let meta_ptr = w_q4.packed_meta.as_ptr();
    let sp_ptr = w_q4.super_params.as_ptr();
    let x_ptr = x.as_ptr();
    let xg_ptr = x_group_sums.as_ptr();

    for row in 0..m {
        let s_min = *sp_ptr.add(row * 2);
        let step = *sp_ptr.add(row * 2 + 1);
        let scale_step = step * (1.0 / 15.0);

        let mut row_acc = 0.0f32;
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

            let wp = q4_ptr.add(g * 4);
            let xp = x_ptr.add(cg * 32);

            let u0 = _mm256_set1_epi32(*wp as i32);
            let u1 = _mm256_set1_epi32(*wp.add(1) as i32);
            let u2 = _mm256_set1_epi32(*wp.add(2) as i32);
            let u3 = _mm256_set1_epi32(*wp.add(3) as i32);

            let q0 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(u0, shifts), mask_0f));
            let q1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(u1, shifts), mask_0f));
            let q2 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(u2, shifts), mask_0f));
            let q3 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(u3, shifts), mask_0f));

            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));

            let mut acc_v = _mm256_mul_ps(q0, x0);
            acc_v = _mm256_fmadd_ps(q1, x1, acc_v);
            acc_v = _mm256_fmadd_ps(q2, x2, acc_v);
            acc_v = _mm256_fmadd_ps(q3, x3, acc_v);

            let sum_qx = hsum256_ps(acc_v);
            let sum_x = *xg_ptr.add(cg);
            row_acc = g_scale.mul_add(sum_qx, g_min.mul_add(sum_x, row_acc));
        }

        *y.get_unchecked_mut(row) = row_acc;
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

/// CPU AVX2 + FMA3 Fused INT4 GEMV (`y = dequant_reg(W_q4) * x`) with runtime feature detection.
pub fn cpu_gemv_int4_avx2(w_q4: &Group32Int4Tensor, x: &[f32], m: usize, k: usize, y: &mut [f32]) {
    assert_eq!(w_q4.num_elements, m * k);
    assert_eq!(x.len(), k);
    assert_eq!(y.len(), m);
    assert_eq!(k % GROUP_SIZE, 0);

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { cpu_gemv_int4_avx2_impl(w_q4, x, m, k, y) };
            return;
        }
    }
    cpu_gemv_int4_scalar(w_q4, x, m, k, y);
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
        let global_fused = ((m + 3) / 4) * local_128;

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
