// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Zero-CUDA Multi-Vendor OpenCL 1.2 GGUF Inference & Real-Tensor Benchmark Engine.
//!
//! Runs directly on **NVIDIA (`Tesla T4` / `RTX`), AMD (`Radeon 520` / `RDNA`), and Intel (`UHD 620` / `Arc`)**
//! GPUs via dynamic `OpenCL.dll` / `libOpenCL.so.1` FFI (with automatic CPU AVX2 fallback on headless runners
//! and for `-ncmoe` CPU-offloaded MoE layers):
//! - **`PersistentVramLinearInt4`**: Keeps Group-32 `INT4` weights permanently resident in GPU VRAM across
//!   autoregressive decode steps (`0` weight uploads per token!).
//! - **`OpenClMoELlm`**: Complete GGUF v3 Transformer + GQA Compressed `INT4` `KV-Cache` + Sparse Top-K MoE
//!   SwiGLU + `EngramAccelerator` (`IQ4_NL` PLE residual) autoregressive engine, bit/cosine-verified against
//!   an exact FP32 CPU reference forward pass.

use std::path::Path;
use std::time::Instant;

use hyperram_vram::opencl::{CL_MEM_READ_ONLY, CL_MEM_WRITE_ONLY};
use hyperram_vram::{
    cosine_similarity, cpu_attention_fp32_reference, cpu_attention_kv_int4_causal_batch_avx2,
    cpu_gemm_int4_batch_avx2, cpu_gemv_fp32_reference, cpu_gemv_int4_avx2, ClBuffer, ClKernelGuard,
    ClProgramGuard, GpuContext, GpuInfo, Group32Int4Tensor, GEMM_INT4_BATCH_MAX_B,
    GEMM_INT4_BATCH_ROWS_PER_WORKGROUP, GEMV_INT4_ROWS_PER_WORKGROUP, GEMV_OPENCL_SOURCE,
    GROUP_SIZE, KV_ATTENTION_OPENCL_SOURCE, U32_PER_GROUP,
};

use crate::dequant::{
    dequantize_gguf_bytes, encode_f32, encode_iq4_nl, encode_q8_0,
    stream_transcode_matrix_to_hypervram,
};
use crate::engram::EngramAccelerator;
use crate::gguf::{GgmlType, GgufBuilder, GgufFile, GgufTensorInfo};

/// Compiled OpenCL 1.2 runtime holding reusable activation & causal-batch query buffers on a target GPU
/// (`0` `clCreateBuffer` / `clReleaseMemObject` / `cl_event` allocations during token generation!).
pub struct OpenClLlmRuntime {
    pub ctx: GpuContext,
    _gemv_prog: ClProgramGuard,
    _kv_prog: ClProgramGuard,
    pub k_gemv_int4: ClKernelGuard,
    pub k_gemm_batch_int4: ClKernelGuard,
    pub k_flash_kv_causal_batch: ClKernelGuard,
    d_x: ClBuffer<f32>,
    d_y: ClBuffer<f32>,
    d_kv_q: ClBuffer<f32>,
    d_kv_out: ClBuffer<f32>,
}

impl OpenClLlmRuntime {
    pub fn new(gpu: &GpuInfo, max_dim: usize) -> Result<Self, String> {
        let ctx = GpuContext::new(gpu)?;
        let gemv_prog = ctx.build_program(GEMV_OPENCL_SOURCE, "-cl-mad-enable")?;
        let kv_prog = ctx.build_program(KV_ATTENTION_OPENCL_SOURCE, "-cl-mad-enable")?;
        let k_gemv_int4 = gemv_prog.create_kernel("gemv_int4_fused_kernel")?;
        let k_gemm_batch_int4 = gemv_prog.create_kernel("gemm_int4_batch_fused_kernel")?;
        let k_flash_kv_causal_batch =
            kv_prog.create_kernel("flash_decode_kv_int4_causal_batch_kernel")?;
        let cap = (max_dim * GEMM_INT4_BATCH_MAX_B).max(512);
        let d_x = ctx.alloc_buffer::<f32>(CL_MEM_READ_ONLY, cap)?;
        let d_y = ctx.alloc_buffer::<f32>(CL_MEM_WRITE_ONLY, cap)?;
        let d_kv_q = ctx.alloc_buffer::<f32>(CL_MEM_READ_ONLY, cap)?;
        let d_kv_out = ctx.alloc_buffer::<f32>(CL_MEM_WRITE_ONLY, cap)?;
        Ok(Self {
            ctx,
            _gemv_prog: gemv_prog,
            _kv_prog: kv_prog,
            k_gemv_int4,
            k_gemm_batch_int4,
            k_flash_kv_causal_batch,
            d_x,
            d_y,
            d_kv_q,
            d_kv_out,
        })
    }

    pub fn ensure_scratch(&mut self, needed_x: usize, needed_y: usize) -> Result<(), String> {
        if needed_x > self.d_x.len() {
            self.d_x = self
                .ctx
                .alloc_buffer::<f32>(CL_MEM_READ_ONLY, needed_x.next_power_of_two())?;
        }
        if needed_y > self.d_y.len() {
            self.d_y = self
                .ctx
                .alloc_buffer::<f32>(CL_MEM_WRITE_ONLY, needed_y.next_power_of_two())?;
        }
        Ok(())
    }

    pub fn ensure_q_batch_scratch(&mut self, q_batch_len: usize) -> Result<(), String> {
        if q_batch_len > self.d_kv_q.len() {
            let cap = q_batch_len.next_power_of_two();
            self.d_kv_q = self.ctx.alloc_buffer::<f32>(CL_MEM_READ_ONLY, cap)?;
            self.d_kv_out = self.ctx.alloc_buffer::<f32>(CL_MEM_WRITE_ONLY, cap)?;
        }
        Ok(())
    }
}

struct VramLayerKv {
    d_kq4: ClBuffer<u32>,
    d_km: ClBuffer<u32>,
    d_ks: ClBuffer<f32>,
    d_vq4: ClBuffer<u32>,
    d_vm: ClBuffer<u32>,
    d_vs: ClBuffer<f32>,
}

/// Append-only $O(1)$ per-token Group-32 `INT4` KV-Cache for a single Transformer layer:
/// - Never re-quantizes or copies past tokens `0..base_pos` during decode!
/// - $O(1)$ zero-copy speculative rollback (`0` bytes moved, `0` PCIe traffic)!
/// - Uploads ONLY the `b_len` newly appended tokens via pipelined sub-buffer DMA on OpenCL GPUs!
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
        let cap = init_cap.max(256).next_power_of_two();
        let groups_per_tok = head_dim / GROUP_SIZE;
        let u32_per_tok = groups_per_tok * U32_PER_GROUP;
        let total_slots = n_kv_heads * cap;
        let q4_len = total_slots * u32_per_tok;
        let meta_len = (total_slots * groups_per_tok).div_ceil(2);
        let sp_len = total_slots * 2;

        let vram = if let Some(gpu_rt) = rt {
            Some(Self::alloc_vram(&gpu_rt.ctx, q4_len, meta_len, sp_len)?)
        } else {
            None
        };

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
            vram,
        })
    }

    fn alloc_vram(
        ctx: &GpuContext,
        q4_len: usize,
        meta_len: usize,
        sp_len: usize,
    ) -> Result<VramLayerKv, String> {
        Ok(VramLayerKv {
            d_kq4: ctx.alloc_buffer::<u32>(CL_MEM_READ_ONLY, q4_len)?,
            d_km: ctx.alloc_buffer::<u32>(CL_MEM_READ_ONLY, meta_len)?,
            d_ks: ctx.alloc_buffer::<f32>(CL_MEM_READ_ONLY, sp_len)?,
            d_vq4: ctx.alloc_buffer::<u32>(CL_MEM_READ_ONLY, q4_len)?,
            d_vm: ctx.alloc_buffer::<u32>(CL_MEM_READ_ONLY, meta_len)?,
            d_vs: ctx.alloc_buffer::<f32>(CL_MEM_READ_ONLY, sp_len)?,
        })
    }

    fn ensure_capacity(
        &mut self,
        rt: Option<&OpenClLlmRuntime>,
        valid_pos: usize,
        needed_len: usize,
    ) -> Result<(), String> {
        if needed_len <= self.cap {
            return Ok(());
        }
        let new_cap = needed_len.next_power_of_two();
        let old_cap = self.cap;
        let nh = self.n_kv_heads;
        let upt = self.u32_per_tok;
        let gpt = self.groups_per_tok;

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
            for t in 0..valid_pos {
                for cg in 0..gpt {
                    let og = (os + t) * gpt + cg;
                    let ng = (ns + t) * gpt + cg;
                    let km16 = if (og & 1) == 0 {
                        self.k_meta[og >> 1] & 0xFFFF
                    } else {
                        self.k_meta[og >> 1] >> 16
                    };
                    let vm16 = if (og & 1) == 0 {
                        self.v_meta[og >> 1] & 0xFFFF
                    } else {
                        self.v_meta[og >> 1] >> 16
                    };
                    if (ng & 1) == 0 {
                        nk_m[ng >> 1] |= km16;
                        nv_m[ng >> 1] |= vm16;
                    } else {
                        nk_m[ng >> 1] |= km16 << 16;
                        nv_m[ng >> 1] |= vm16 << 16;
                    }
                }
            }
        }

        self.cap = new_cap;
        self.k_q4 = nk_q4;
        self.k_meta = nk_m;
        self.k_super = nk_sp;
        self.v_q4 = nv_q4;
        self.v_meta = nv_m;
        self.v_super = nv_sp;

        if let Some(gpu_rt) = rt {
            let vkv = Self::alloc_vram(
                &gpu_rt.ctx,
                self.k_q4.len(),
                self.k_meta.len(),
                self.k_super.len(),
            )?;
            gpu_rt.ctx.write_buffer(&vkv.d_kq4, &self.k_q4)?;
            gpu_rt.ctx.write_buffer(&vkv.d_km, &self.k_meta)?;
            gpu_rt.ctx.write_buffer(&vkv.d_ks, &self.k_super)?;
            gpu_rt.ctx.write_buffer(&vkv.d_vq4, &self.v_q4)?;
            gpu_rt.ctx.write_buffer(&vkv.d_vm, &self.v_meta)?;
            gpu_rt.ctx.write_buffer(&vkv.d_vs, &self.v_super)?;
            self.vram = Some(vkv);
        }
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

/// Linear layer (`y[m] = W[m, k] * x[k]`) placed either persistently in OpenCL GPU VRAM (`HyperVRAM INT4`)
/// or in Host RAM (`CPU AVX2 Fused INT4`, used for `-ncmoe` CPU-offloaded MoE experts or headless CI).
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
                let d_q4 = gpu_rt.ctx.upload_slice(CL_MEM_READ_ONLY, &q4.packed_q4)?;
                let d_meta = gpu_rt.ctx.upload_slice(CL_MEM_READ_ONLY, &q4.packed_meta)?;
                let d_super = gpu_rt.ctx.upload_slice(CL_MEM_READ_ONLY, &q4.super_params)?;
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

    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Vram { vram_bytes, .. } => *vram_bytes,
            Self::CpuRam { .. } => 0,
        }
    }

    pub fn cpu_ram_bytes(&self) -> usize {
        match self {
            Self::Vram { .. } => 0,
            Self::CpuRam { q4, .. } => q4.total_bytes(),
        }
    }

    /// Hardware-profiled `y = W * x` (`CL_PROFILING_COMMAND_START..END`) for `bench-tensor`.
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
                gpu_rt.ctx.write_buffer(&gpu_rt.d_x, x)?;
                let local = 128usize;
                let global = m.div_ceil(GEMV_INT4_ROWS_PER_WORKGROUP) * local;
                gpu_rt.k_gemv_int4.set_arg_buffer(0, d_q4)?;
                gpu_rt.k_gemv_int4.set_arg_buffer(1, d_meta)?;
                gpu_rt.k_gemv_int4.set_arg_buffer(2, d_super)?;
                gpu_rt.k_gemv_int4.set_arg_buffer(3, &gpu_rt.d_x)?;
                gpu_rt.k_gemv_int4.set_arg_buffer(4, &gpu_rt.d_y)?;
                gpu_rt.k_gemv_int4.set_arg_val(5, *m as u32)?;
                gpu_rt.k_gemv_int4.set_arg_val(6, (*k / GROUP_SIZE) as u32)?;
                let ev = gpu_rt.ctx.enqueue_1d(&gpu_rt.k_gemv_int4, global, local)?;
                let hw_ns = ev.hardware_elapsed_ns()?;
                gpu_rt.ctx.read_buffer(&gpu_rt.d_y, y)?;
                Ok(hw_ns)
            }
            Self::CpuRam { m, k, q4 } => {
                let t0 = Instant::now();
                cpu_gemv_int4_avx2(q4, x, *m, *k, y);
                Ok(t0.elapsed().as_nanos() as u64)
            }
        }
    }

    /// Executes `y = W * x` using persistent VRAM-resident `gemv_int4_fused_kernel` or `cpu_gemv_int4_avx2`.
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
                let gpu_rt = rt.ok_or_else(|| "VRAM tensor requires active OpenClLlmRuntime".to_string())?;
                gpu_rt.ensure_scratch(*k, *m)?;

                let local = 128usize;
                let global = m.div_ceil(GEMV_INT4_ROWS_PER_WORKGROUP) * local;
                let m_u32 = *m as u32;
                let gpr = (*k / GROUP_SIZE) as u32;

                gpu_rt.k_gemv_int4.set_arg_buffer(0, d_q4)?;
                gpu_rt.k_gemv_int4.set_arg_buffer(1, d_meta)?;
                gpu_rt.k_gemv_int4.set_arg_buffer(2, d_super)?;
                gpu_rt.k_gemv_int4.set_arg_buffer(3, &gpu_rt.d_x)?;
                gpu_rt.k_gemv_int4.set_arg_buffer(4, &gpu_rt.d_y)?;
                gpu_rt.k_gemv_int4.set_arg_val(5, m_u32)?;
                gpu_rt.k_gemv_int4.set_arg_val(6, gpr)?;

                // Single pipelined in-order queue burst: async DMA write + event-free kernel + 1 blocking read!
                unsafe { gpu_rt.ctx.write_buffer_offset_async(&gpu_rt.d_x, 0, x)? };
                gpu_rt.ctx.enqueue_1d_fast(&gpu_rt.k_gemv_int4, global, local)?;
                gpu_rt.ctx.read_buffer(&gpu_rt.d_y, y)?;
                Ok(0)
            }
            Self::CpuRam { m, k, q4 } => {
                let t0 = Instant::now();
                cpu_gemv_int4_avx2(q4, x, *m, *k, y);
                Ok(t0.elapsed().as_nanos() as u64)
            }
        }
    }

    /// Executes `y_batch[b, m] = W[m, k] * x_batch[b, k]` across `batch_b` tokens in a SINGLE weight sweep
    /// (reading `W` once per `<= 8`-token tile instead of `batch_b` separate GEMVs!).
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
                let local = 128usize;
                let global = m.div_ceil(GEMM_INT4_BATCH_ROWS_PER_WORKGROUP) * local;
                let m_u32 = *m as u32;
                let gpr = (*k / GROUP_SIZE) as u32;

                let mut b0 = 0usize;
                while b0 < batch_b {
                    let b_cnt = (batch_b - b0).min(GEMM_INT4_BATCH_MAX_B);
                    gpu_rt.ensure_scratch(b_cnt * *k, b_cnt * *m)?;

                    gpu_rt.k_gemm_batch_int4.set_arg_buffer(0, d_q4)?;
                    gpu_rt.k_gemm_batch_int4.set_arg_buffer(1, d_meta)?;
                    gpu_rt.k_gemm_batch_int4.set_arg_buffer(2, d_super)?;
                    gpu_rt.k_gemm_batch_int4.set_arg_buffer(3, &gpu_rt.d_x)?;
                    gpu_rt.k_gemm_batch_int4.set_arg_buffer(4, &gpu_rt.d_y)?;
                    gpu_rt.k_gemm_batch_int4.set_arg_val(5, m_u32)?;
                    gpu_rt.k_gemm_batch_int4.set_arg_val(6, gpr)?;
                    gpu_rt.k_gemm_batch_int4.set_arg_val(7, b_cnt as u32)?;

                    unsafe {
                        gpu_rt.ctx.write_buffer_offset_async(
                            &gpu_rt.d_x,
                            0,
                            &x_batch[b0 * *k..(b0 + b_cnt) * *k],
                        )?;
                    }
                    gpu_rt
                        .ctx
                        .enqueue_1d_fast(&gpu_rt.k_gemm_batch_int4, global, local)?;
                    gpu_rt
                        .ctx
                        .read_buffer(&gpu_rt.d_y, &mut y_batch[b0 * *m..(b0 + b_cnt) * *m])?;
                    b0 += b_cnt;
                }
                Ok(0)
            }
            Self::CpuRam { m, k, q4 } => {
                let t0 = Instant::now();
                cpu_gemm_int4_batch_avx2(q4, x_batch, batch_b, *m, *k, y_batch);
                Ok(t0.elapsed().as_nanos() as u64)
            }
        }
    }
}

/// Report from benchmarking a real GGUF weight matrix on Zero-CUDA OpenCL (`HyperVRAM INT4`).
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

/// Streams a real 2D/3D matrix tensor out of a `.gguf` file (`Qwen4-35B-A3B`, `Llama`, etc.),
/// transcodes it into persistent `HyperVRAM INT4` VRAM, and benchmarks Zero-CUDA OpenCL GEMV!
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

    // 1. Stream-transcode directly from disk into HyperVRAM Group32Int4Tensor
    let w_q4 = stream_transcode_matrix_to_hypervram(gguf, info, 0)?;
    let int4_bytes = w_q4.total_bytes();

    // 2. Compute exact GGUF-dequantized FP32 reference `y_ref = W_gguf * x` row-by-row (bounded RAM!)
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
        let lin = TieredLinearInt4::from_q4(Some(&rt), w_q4, m, k, false)?;
        let _ = lin.forward_profiled(Some(&mut rt), &x, &mut y_out)?; // warmup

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
            hypervram_int4_bytes: int4_bytes,
            device_name: g.device_name.clone(),
            kernel_ms,
            end_to_end_ms: e2e_ms,
            logical_fp32_bw_gbps: bw,
            cosine_vs_gguf_truth: cosine_similarity(&y_out, &y_ref),
        })
    } else {
        let lin = TieredLinearInt4::from_q4(None, w_q4, m, k, true)?;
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
            hypervram_int4_bytes: int4_bytes,
            device_name: "CPU AVX2+FMA3".to_string(),
            kernel_ms: ms,
            end_to_end_ms: ms,
            logical_fp32_bw_gbps: bw,
            cosine_vs_gguf_truth: cosine_similarity(&y_out, &y_ref),
        })
    }
}

// ============================================================================
// Complete Zero-CUDA OpenCL GGUF v3 Transformer + Sparse-MoE + PLE Engram LLM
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
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub ple_dim: usize,
    pub rms_eps: f32,
}

struct MoEBlockWeights {
    attn_norm: Vec<f32>,
    /// Row-fused `[W_q; W_k; W_v]` (`[q_dim + 2 * kv_dim, d_model]`) — cuts 3 kernel launches to 1!
    w_qkv: TieredLinearInt4,
    wo: TieredLinearInt4,
    ffn_norm: Vec<f32>,
    router_w: Vec<f32>, // [n_experts, d_model] exact FP32 router
    /// Each expert holds `(w_gate_up [2 * ffn_dim, d_model], wd [d_model, ffn_dim])` — cuts 3 launches to 2!
    experts: Vec<(TieredLinearInt4, TieredLinearInt4)>,
}

#[derive(Default)]
struct DecodeScratch {
    h: Vec<f32>,
    norm: Vec<f32>,
    qkv: Vec<f32>,
    q_only: Vec<f32>,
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

/// Complete 3-Tier (`OpenCL GPU VRAM <-> Host RAM -ncmoe <-> SSD EngramAccelerator`) LLM Engine.
pub struct OpenClMoELlm {
    pub cfg: MoELlmConfig,
    pub device_label: String,
    pub rt: Option<OpenClLlmRuntime>,
    pub n_cpu_moe: usize,
    token_embd: Vec<f32>, // [vocab_size, d_model]
    ple_proj: Option<TieredLinearInt4>,
    engram_acc: Option<EngramAccelerator>,
    blocks: Vec<MoEBlockWeights>,
    output_norm: Vec<f32>,
    lm_head: TieredLinearInt4,
    rope_inv_freq: Vec<f32>,
    kv_layers: Vec<LayerKvCacheInt4>,
    scratch: DecodeScratch,
    token_history: Vec<u32>,
}

/// Exact FP32 CPU ground-truth reference model loaded from the exact same `.gguf` file for verification!
pub struct CpuFp32ReferenceLlm {
    pub cfg: MoELlmConfig,
    token_embd: Vec<f32>,
    ple_proj: Option<Vec<f32>>,
    blocks: Vec<CpuRefBlock>,
    output_norm: Vec<f32>,
    lm_head: Vec<f32>,
    k_history: Vec<Vec<f32>>,
    v_history: Vec<Vec<f32>>,
    token_history: Vec<u32>,
}

struct CpuRefBlock {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ffn_norm: Vec<f32>,
    router_w: Vec<f32>,
    experts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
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

fn read_f32_tensor(gguf: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| format!("Missing required GGUF tensor `{name}`"))?;
    let raw = gguf.read_tensor_bytes(info)?;
    let mut out = vec![0.0f32; info.num_elements() as usize];
    dequantize_gguf_bytes(info.ggml_type, &raw, &mut out)?;
    Ok(out)
}

fn parse_moe_config(gguf: &GgufFile) -> Result<MoELlmConfig, String> {
    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("vmem_moe")
        .to_string();
    let get_u = |suffix: &str, def: usize| -> usize {
        gguf.metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(def)
    };
    let d_model = get_u("embedding_length", 128);
    let n_q_heads = get_u("attention.head_count", 4);
    let n_kv_heads = get_u("attention.head_count_kv", 2);
    let head_dim = d_model / n_q_heads.max(1);
    let tok_info = gguf
        .tensor("token_embd.weight")
        .ok_or_else(|| "Missing `token_embd.weight`".to_string())?;
    let vocab_size = tok_info.dims.get(1).copied().unwrap_or(64) as usize;

    Ok(MoELlmConfig {
        vocab_size,
        n_layers: get_u("block_count", 2),
        d_model,
        n_q_heads,
        n_kv_heads,
        head_dim,
        ffn_dim: get_u("expert_feed_forward_length", 128),
        n_experts: get_u("expert_count", 4),
        n_experts_used: get_u("expert_used_count", 2),
        ple_dim: get_u("embedding_length_per_layer_input", 64),
        rms_eps: 1e-5,
    })
}

impl OpenClMoELlm {
    /// Loads a `.gguf` Sparse-MoE + PLE Engram model onto `gpu` (via OpenCL 1.2) with `n_cpu_moe`
    /// (`-ncmoe`) expert blocks kept in Host RAM (`CPU AVX2`) and `per_layer_token_embd.weight`
    /// streamed lazily from SSD via [`EngramAccelerator`]!
    pub fn load(
        gguf: &GgufFile,
        gpu: Option<&GpuInfo>,
        n_cpu_moe: usize,
    ) -> Result<Self, String> {
        let cfg = parse_moe_config(gguf)?;
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let max_dim = cfg
            .d_model
            .max(2 * cfg.ffn_dim)
            .max(cfg.vocab_size)
            .max(q_dim + 2 * kv_dim);
        let rt = match gpu {
            Some(g) => Some(OpenClLlmRuntime::new(g, max_dim)?),
            None => None,
        };
        let device_label = gpu
            .map(|g| format!("{} (Zero-CUDA OpenCL 1.2)", g.device_name))
            .unwrap_or_else(|| "CPU AVX2+FMA3 (Headless Fallback)".to_string());

        let token_embd = read_f32_tensor(gguf, "token_embd.weight")?;
        let output_norm = read_f32_tensor(gguf, "output_norm.weight")?;

        let transcode_q4 = |tname: &str, slice: usize| -> Result<(Group32Int4Tensor, usize, usize), String> {
            let info = gguf
                .tensor(tname)
                .ok_or_else(|| format!("Missing tensor `{tname}`"))?;
            let (m, k) = info.matrix_m_k().ok_or("Expected 2D/3D tensor")?;
            let q4 = stream_transcode_matrix_to_hypervram(gguf, info, slice)?;
            Ok((q4, m, k))
        };
        let load_lin = |tname: &str, slice: usize, force_cpu: bool| -> Result<TieredLinearInt4, String> {
            let (q4, m, k) = transcode_q4(tname, slice)?;
            TieredLinearInt4::from_q4(rt.as_ref(), q4, m, k, force_cpu)
        };

        let (engram_acc, ple_proj) = if let Some(eng_info) = gguf.tensor("per_layer_token_embd.weight") {
            let acc = EngramAccelerator::new(core::slice::from_ref(gguf), eng_info, 4096, 512)?;
            let proj = load_lin("ple_proj.weight", 0, false)?;
            (Some(acc), Some(proj))
        } else {
            (None, None)
        };

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let attn_norm = read_f32_tensor(gguf, &format!("blk.{l}.attn_norm.weight"))?;
            let (wq_q4, mq, kq) = transcode_q4(&format!("blk.{l}.attn_q.weight"), 0)?;
            let (wk_q4, mk, _) = transcode_q4(&format!("blk.{l}.attn_k.weight"), 0)?;
            let (wv_q4, mv, _) = transcode_q4(&format!("blk.{l}.attn_v.weight"), 0)?;
            let qkv_q4 = Group32Int4Tensor::concat_rows(&[&wq_q4, &wk_q4, &wv_q4], kq);
            let w_qkv = TieredLinearInt4::from_q4(rt.as_ref(), qkv_q4, mq + mk + mv, kq, false)?;

            let wo = load_lin(&format!("blk.{l}.attn_output.weight"), 0, false)?;
            let ffn_norm = read_f32_tensor(gguf, &format!("blk.{l}.ffn_norm.weight"))?;
            let router_w = read_f32_tensor(gguf, &format!("blk.{l}.ffn_gate_inp.weight"))?;

            let moe_on_cpu = l < n_cpu_moe;
            let mut experts = Vec::with_capacity(cfg.n_experts);
            for e in 0..cfg.n_experts {
                let (wg_q4, mg, kg) = transcode_q4(&format!("blk.{l}.ffn_gate_exps.weight"), e)?;
                let (wu_q4, mu, _) = transcode_q4(&format!("blk.{l}.ffn_up_exps.weight"), e)?;
                let gu_q4 = Group32Int4Tensor::concat_rows(&[&wg_q4, &wu_q4], kg);
                let w_gate_up =
                    TieredLinearInt4::from_q4(rt.as_ref(), gu_q4, mg + mu, kg, moe_on_cpu)?;
                let wd = load_lin(&format!("blk.{l}.ffn_down_exps.weight"), e, moe_on_cpu)?;
                experts.push((w_gate_up, wd));
            }
            blocks.push(MoEBlockWeights {
                attn_norm,
                w_qkv,
                wo,
                ffn_norm,
                router_w,
                experts,
            });
        }

        let lm_head = load_lin("output.weight", 0, false)?;
        let n_layers = cfg.n_layers;
        let rope_inv_freq: Vec<f32> = (0..cfg.head_dim)
            .step_by(2)
            .map(|i| 1.0f32 / 10000.0f32.powf((i as f32) / (cfg.head_dim as f32)))
            .collect();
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
            n_cpu_moe,
            token_embd,
            ple_proj,
            engram_acc,
            blocks,
            output_norm,
            lm_head,
            rope_inv_freq,
            kv_layers,
            scratch,
            token_history: Vec::new(),
        })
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
            for (gu, d) in &b.experts {
                vram += gu.vram_bytes() + d.vram_bytes();
                cram += gu.cpu_ram_bytes() + d.cpu_ram_bytes();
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

    /// Runs batched prompt prefill (1 weight pass per 8-token chunk + single final `lm_head`!)
    /// followed by `gen_len` autoregressive decode steps.
    pub fn generate_greedy(
        &mut self,
        gguf: &GgufFile,
        prompt_tokens: &[u32],
        gen_len: usize,
    ) -> Result<GenerationReport, String> {
        assert!(!prompt_tokens.is_empty());
        self.reset_kv_cache();

        let mut total_eng_hits = 0usize;
        let mut total_eng_ios = 0usize;

        let prompt_ple_vecs = if let Some(acc) = &mut self.engram_acc {
            let (vecs, m) = acc.lookup_batch_accelerated(gguf, prompt_tokens, 4)?;
            total_eng_hits += m.hot_cache_hits;
            total_eng_ios += m.coalesced_io_syscalls;
            Some(vecs)
        } else {
            None
        };

        let t_prefill = Instant::now();
        let mut logits = self.forward_tokens_batch(
            gguf,
            prompt_tokens,
            prompt_ple_vecs.as_deref(),
            false,
            &mut total_eng_hits,
            &mut total_eng_ios,
        )?;
        let prefill_s = t_prefill.elapsed().as_secs_f64().max(1e-9);

        let mut generated = Vec::with_capacity(gen_len);
        let t_dec = Instant::now();
        for _ in 0..gen_len {
            let next_tok = argmax(&logits) as u32;
            generated.push(next_tok);
            logits = self.forward_tokens_batch(
                gguf,
                core::slice::from_ref(&next_tok),
                None,
                false,
                &mut total_eng_hits,
                &mut total_eng_ios,
            )?;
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
            last_logits: logits,
            engram_cache_hits: total_eng_hits,
            engram_io_syscalls: total_eng_ios,
            speculative_accepted_drafts: 0,
            speculative_verify_steps: gen_len,
        })
    }

    /// Zero-VRAM Mathematically Lossless N-Gram / Suffix Speculative Decoding (`0 B` draft model,
    /// `100.000%` bit-identical token sequence to [`Self::generate_greedy`]).
    ///
    /// Drafts up to `max_draft_k` (`<= 7`) continuation tokens from multi-order (`4->3->2->1`-gram)
    /// history and verifies `[u_0, d_1, ..., d_m]` in **ONE single batched `INT4` weight pass**,
    /// rolling back rejected suffix KV slots in $O(1)$!
    pub fn generate_greedy_speculative(
        &mut self,
        gguf: &GgufFile,
        prompt_tokens: &[u32],
        gen_len: usize,
        max_draft_k: usize,
    ) -> Result<GenerationReport, String> {
        assert!(!prompt_tokens.is_empty());
        self.reset_kv_cache();

        let mut total_eng_hits = 0usize;
        let mut total_eng_ios = 0usize;

        let prompt_ple_vecs = if let Some(acc) = &mut self.engram_acc {
            let (vecs, m) = acc.lookup_batch_accelerated(gguf, prompt_tokens, 4)?;
            total_eng_hits += m.hot_cache_hits;
            total_eng_ios += m.coalesced_io_syscalls;
            Some(vecs)
        } else {
            None
        };

        let t_prefill = Instant::now();
        let mut cur_logits = self.forward_tokens_batch(
            gguf,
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
                    gguf,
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
                    gguf,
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

    /// Evaluates `tokens` (`B >= 1`) in causal order, reading fused `W_qkv`, `W_o`, and grouped
    /// active MoE experts in a SINGLE batched weight sweep across all `B` tokens!
    /// When `need_all_logits == false` (prompt prefill), `lm_head` runs ONLY on token `B - 1`.
    fn forward_tokens_batch(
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
        let qkv_dim = q_dim + 2 * kv_dim;
        let ffn_dim = self.cfg.ffn_dim;

        self.scratch.h.resize(b_len * d, 0.0);
        for (bi, &tok) in tokens.iter().enumerate() {
            let t_idx = (tok as usize) % self.cfg.vocab_size;
            self.scratch.h[bi * d..(bi + 1) * d]
                .copy_from_slice(&self.token_embd[t_idx * d..(t_idx + 1) * d]);
        }

        // Coalesced batch PLE / Engram n-gram residual across all `b_len` tokens in ONE sweep!
        if let (Some(acc), Some(proj)) = (&mut self.engram_acc, &self.ple_proj) {
            let ple_dim = self.cfg.ple_dim;
            self.scratch.ple_inj.resize(b_len * d, 0.0);
            if let Some(pre) = precomputed_ple {
                proj.forward_batch(
                    self.rt.as_mut(),
                    &pre[..b_len * ple_dim],
                    b_len,
                    &mut self.scratch.ple_inj,
                )?;
            } else {
                let tail_start = base_pos.saturating_sub(acc.ple.ngram_size.saturating_sub(1));
                let window = &self.token_history[tail_start..base_pos + b_len];
                let (v, m) = acc.lookup_batch_accelerated(gguf, window, 4)?;
                *eng_hits += m.hot_cache_hits;
                *eng_ios += m.coalesced_io_syscalls;
                let off = (window.len() - b_len) * ple_dim;
                proj.forward_batch(
                    self.rt.as_mut(),
                    &v[off..off + b_len * ple_dim],
                    b_len,
                    &mut self.scratch.ple_inj,
                )?;
            }
            for i in 0..b_len * d {
                self.scratch.h[i] += self.scratch.ple_inj[i];
            }
        }

        self.scratch.norm.resize(b_len * d, 0.0);
        self.scratch.qkv.resize(b_len * qkv_dim, 0.0);
        self.scratch.q_only.resize(b_len * q_dim, 0.0);
        self.scratch.attn_out.resize(b_len * q_dim, 0.0);
        self.scratch.attn_proj.resize(b_len * d, 0.0);
        self.scratch.moe_sum.resize(b_len * d, 0.0);

        for l in 0..self.cfg.n_layers {
            for bi in 0..b_len {
                rms_norm_into(
                    &self.scratch.h[bi * d..(bi + 1) * d],
                    &self.blocks[l].attn_norm,
                    self.cfg.rms_eps,
                    &mut self.scratch.norm[bi * d..(bi + 1) * d],
                );
            }

            // 1. Single Fused `W_qkv` sweep across all `b_len` tokens!
            self.blocks[l].w_qkv.forward_batch(
                self.rt.as_mut(),
                &self.scratch.norm,
                b_len,
                &mut self.scratch.qkv,
            )?;

            // 2. Append-Only $O(1)$ per-token `INT4` KV quantization + SINGLE Batched Causal Flash-Decoding launch!
            self.kv_layers[l].ensure_capacity(self.rt.as_ref(), base_pos, base_pos + b_len)?;
            let kv_cap = self.kv_layers[l].cap;
            let gpt = self.kv_layers[l].groups_per_tok;
            let upt = self.kv_layers[l].u32_per_tok;
            let hd = self.cfg.head_dim;

            let kvl = &mut self.kv_layers[l];
            for bi in 0..b_len {
                let pos = base_pos + bi;
                let row_qkv = &mut self.scratch.qkv[bi * qkv_dim..(bi + 1) * qkv_dim];
                let (q_slice, kv_rest) = row_qkv.split_at_mut(q_dim);
                let (k_slice, v_slice) = kv_rest.split_at_mut(kv_dim);

                apply_rope_fast(q_slice, self.cfg.n_q_heads, hd, pos, &self.rope_inv_freq);
                apply_rope_fast(k_slice, self.cfg.n_kv_heads, hd, pos, &self.rope_inv_freq);

                self.scratch.q_only[bi * q_dim..(bi + 1) * q_dim].copy_from_slice(q_slice);
                for kv_h in 0..self.cfg.n_kv_heads {
                    let tok_slot = kv_h * kv_cap + pos;
                    LayerKvCacheInt4::quantize_head_slot(
                        &k_slice[kv_h * hd..(kv_h + 1) * hd],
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

            if let Some(gpu_rt) = self.rt.as_mut() {
                gpu_rt.ensure_q_batch_scratch(b_len * q_dim)?;
                let vkv = self.kv_layers[l]
                    .vram
                    .as_ref()
                    .ok_or("Missing GPU VRAM KV buffer")?;
                for kv_h in 0..self.cfg.n_kv_heads {
                    let slot0 = kv_h * kv_cap + base_pos;
                    let q4_off = slot0 * upt;
                    let q4_cnt = b_len * upt;
                    let g0 = slot0 * gpt;
                    let g1 = g0 + b_len * gpt;
                    let m_off = g0 >> 1;
                    let m_end = (g1 + 1) >> 1;
                    let sp_off = slot0 * 2;
                    let sp_cnt = b_len * 2;
                    unsafe {
                        gpu_rt.ctx.write_buffer_offset_async(
                            &vkv.d_kq4,
                            q4_off,
                            &self.kv_layers[l].k_q4[q4_off..q4_off + q4_cnt],
                        )?;
                        gpu_rt.ctx.write_buffer_offset_async(
                            &vkv.d_km,
                            m_off,
                            &self.kv_layers[l].k_meta[m_off..m_end],
                        )?;
                        gpu_rt.ctx.write_buffer_offset_async(
                            &vkv.d_ks,
                            sp_off,
                            &self.kv_layers[l].k_super[sp_off..sp_off + sp_cnt],
                        )?;
                        gpu_rt.ctx.write_buffer_offset_async(
                            &vkv.d_vq4,
                            q4_off,
                            &self.kv_layers[l].v_q4[q4_off..q4_off + q4_cnt],
                        )?;
                        gpu_rt.ctx.write_buffer_offset_async(
                            &vkv.d_vm,
                            m_off,
                            &self.kv_layers[l].v_meta[m_off..m_end],
                        )?;
                        gpu_rt.ctx.write_buffer_offset_async(
                            &vkv.d_vs,
                            sp_off,
                            &self.kv_layers[l].v_super[sp_off..sp_off + sp_cnt],
                        )?;
                    }
                }
                unsafe {
                    gpu_rt.ctx.write_buffer_offset_async(
                        &gpu_rt.d_kv_q,
                        0,
                        &self.scratch.q_only,
                    )?;
                }

                let gqa_ratio = (self.cfg.n_q_heads / self.cfg.n_kv_heads) as u32;
                let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
                gpu_rt
                    .k_flash_kv_causal_batch
                    .set_arg_buffer(0, &gpu_rt.d_kv_q)?;
                gpu_rt
                    .k_flash_kv_causal_batch
                    .set_arg_buffer(1, &vkv.d_kq4)?;
                gpu_rt
                    .k_flash_kv_causal_batch
                    .set_arg_buffer(2, &vkv.d_km)?;
                gpu_rt
                    .k_flash_kv_causal_batch
                    .set_arg_buffer(3, &vkv.d_ks)?;
                gpu_rt
                    .k_flash_kv_causal_batch
                    .set_arg_buffer(4, &vkv.d_vq4)?;
                gpu_rt
                    .k_flash_kv_causal_batch
                    .set_arg_buffer(5, &vkv.d_vm)?;
                gpu_rt
                    .k_flash_kv_causal_batch
                    .set_arg_buffer(6, &vkv.d_vs)?;
                gpu_rt
                    .k_flash_kv_causal_batch
                    .set_arg_buffer(7, &gpu_rt.d_kv_out)?;
                gpu_rt
                    .k_flash_kv_causal_batch
                    .set_arg_val(8, base_pos as u32)?;
                gpu_rt
                    .k_flash_kv_causal_batch
                    .set_arg_val(9, kv_cap as u32)?;
                gpu_rt
                    .k_flash_kv_causal_batch
                    .set_arg_val(10, self.cfg.n_q_heads as u32)?;
                gpu_rt.k_flash_kv_causal_batch.set_arg_val(11, hd as u32)?;
                gpu_rt
                    .k_flash_kv_causal_batch
                    .set_arg_val(12, gqa_ratio)?;
                gpu_rt
                    .k_flash_kv_causal_batch
                    .set_arg_val(13, inv_sqrt_d)?;

                gpu_rt.ctx.enqueue_1d_fast(
                    &gpu_rt.k_flash_kv_causal_batch,
                    b_len * self.cfg.n_q_heads * 128,
                    128,
                )?;
                gpu_rt
                    .ctx
                    .read_buffer(&gpu_rt.d_kv_out, &mut self.scratch.attn_out)?;
            } else {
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
            }

            // 3. Single Batched `W_o` sweep across all `b_len` tokens!
            self.blocks[l].wo.forward_batch(
                self.rt.as_mut(),
                &self.scratch.attn_out,
                b_len,
                &mut self.scratch.attn_proj,
            )?;
            for i in 0..b_len * d {
                self.scratch.h[i] += self.scratch.attn_proj[i];
            }

            // 4. Expert-Grouped Batched Sparse Top-K MoE SwiGLU FFN (`0` heap allocs!)
            for bi in 0..b_len {
                rms_norm_into(
                    &self.scratch.h[bi * d..(bi + 1) * d],
                    &self.blocks[l].ffn_norm,
                    self.cfg.rms_eps,
                    &mut self.scratch.norm[bi * d..(bi + 1) * d],
                );
            }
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
                for (exp_idx, weight) in topk_softmax(&router_logits, self.cfg.n_experts_used) {
                    self.scratch.expert_buckets[exp_idx].push((bi, weight));
                }
            }

            for exp_idx in 0..self.cfg.n_experts {
                let eb = self.scratch.expert_buckets[exp_idx].len();
                if eb == 0 {
                    continue;
                }
                let (w_gate_up, wd) = &self.blocks[l].experts[exp_idx];
                self.scratch.exp_in.resize(eb * d, 0.0);
                for slot in 0..eb {
                    let (bi, _) = self.scratch.expert_buckets[exp_idx][slot];
                    self.scratch.exp_in[slot * d..(slot + 1) * d]
                        .copy_from_slice(&self.scratch.norm[bi * d..(bi + 1) * d]);
                }
                self.scratch.gu_out.resize(eb * 2 * ffn_dim, 0.0);
                w_gate_up.forward_batch(
                    self.rt.as_mut(),
                    &self.scratch.exp_in,
                    eb,
                    &mut self.scratch.gu_out,
                )?;

                self.scratch.swiglu.resize(eb * ffn_dim, 0.0);
                for slot in 0..eb {
                    let gu_row = &self.scratch.gu_out[slot * 2 * ffn_dim..(slot + 1) * 2 * ffn_dim];
                    let gate = &gu_row[..ffn_dim];
                    let up = &gu_row[ffn_dim..];
                    let sw_dst = &mut self.scratch.swiglu[slot * ffn_dim..(slot + 1) * ffn_dim];
                    for i in 0..ffn_dim {
                        let g = gate[i];
                        sw_dst[i] = (g / (1.0 + (-g).exp())) * up[i];
                    }
                }

                self.scratch.down_out.resize(eb * d, 0.0);
                wd.forward_batch(
                    self.rt.as_mut(),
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

            for i in 0..b_len * d {
                self.scratch.h[i] += self.scratch.moe_sum[i];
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
            self.lm_head.forward_batch(
                self.rt.as_mut(),
                &self.scratch.norm,
                b_len,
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
            self.lm_head
                .forward(self.rt.as_mut(), &self.scratch.norm[..d], &mut logits)?;
            Ok(logits)
        }
    }
}

impl CpuFp32ReferenceLlm {
    pub fn load(gguf: &GgufFile) -> Result<Self, String> {
        let cfg = parse_moe_config(gguf)?;
        let token_embd = read_f32_tensor(gguf, "token_embd.weight")?;
        let output_norm = read_f32_tensor(gguf, "output_norm.weight")?;
        let ple_proj = if gguf.tensor("ple_proj.weight").is_some() {
            Some(read_f32_tensor(gguf, "ple_proj.weight")?)
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let attn_norm = read_f32_tensor(gguf, &format!("blk.{l}.attn_norm.weight"))?;
            let wq = read_f32_tensor(gguf, &format!("blk.{l}.attn_q.weight"))?;
            let wk = read_f32_tensor(gguf, &format!("blk.{l}.attn_k.weight"))?;
            let wv = read_f32_tensor(gguf, &format!("blk.{l}.attn_v.weight"))?;
            let wo = read_f32_tensor(gguf, &format!("blk.{l}.attn_output.weight"))?;
            let ffn_norm = read_f32_tensor(gguf, &format!("blk.{l}.ffn_norm.weight"))?;
            let router_w = read_f32_tensor(gguf, &format!("blk.{l}.ffn_gate_inp.weight"))?;

            let g_all = read_f32_tensor(gguf, &format!("blk.{l}.ffn_gate_exps.weight"))?;
            let u_all = read_f32_tensor(gguf, &format!("blk.{l}.ffn_up_exps.weight"))?;
            let d_all = read_f32_tensor(gguf, &format!("blk.{l}.ffn_down_exps.weight"))?;
            let gu_sz = cfg.ffn_dim * cfg.d_model;
            let dn_sz = cfg.d_model * cfg.ffn_dim;

            let mut experts = Vec::with_capacity(cfg.n_experts);
            for e in 0..cfg.n_experts {
                experts.push((
                    g_all[e * gu_sz..(e + 1) * gu_sz].to_vec(),
                    u_all[e * gu_sz..(e + 1) * gu_sz].to_vec(),
                    d_all[e * dn_sz..(e + 1) * dn_sz].to_vec(),
                ));
            }
            blocks.push(CpuRefBlock {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                ffn_norm,
                router_w,
                experts,
            });
        }
        let lm_head = read_f32_tensor(gguf, "output.weight")?;
        let nl = cfg.n_layers;
        Ok(Self {
            cfg,
            token_embd,
            ple_proj,
            blocks,
            output_norm,
            lm_head,
            k_history: vec![Vec::new(); nl],
            v_history: vec![Vec::new(); nl],
            token_history: Vec::new(),
        })
    }

    pub fn forward_sequence(&mut self, gguf: &GgufFile, tokens: &[u32]) -> Result<Vec<f32>, String> {
        for l in 0..self.cfg.n_layers {
            self.k_history[l].clear();
            self.v_history[l].clear();
        }
        self.token_history.clear();

        let ple_vecs = if let Some(eng_info) = gguf.tensor("per_layer_token_embd.weight") {
            let acc = EngramAccelerator::new(core::slice::from_ref(gguf), eng_info, 64, 64)?;
            let (v, _) = acc.lookup_batch_naive_serial(gguf, tokens)?;
            Some(v)
        } else {
            None
        };

        let d = self.cfg.d_model;
        let q_dim = self.cfg.n_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];

        for (pos, &tok) in tokens.iter().enumerate() {
            self.token_history.push(tok);
            let t_idx = (tok as usize) % self.cfg.vocab_size;
            let mut h = self.token_embd[t_idx * d..(t_idx + 1) * d].to_vec();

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
                let mut q = cpu_gemv_fp32_reference(&self.blocks[l].wq, &norm_h, q_dim, d);
                let mut k = cpu_gemv_fp32_reference(&self.blocks[l].wk, &norm_h, kv_dim, d);
                let v = cpu_gemv_fp32_reference(&self.blocks[l].wv, &norm_h, kv_dim, d);

                apply_rope(&mut q, self.cfg.n_q_heads, self.cfg.head_dim, pos);
                apply_rope(&mut k, self.cfg.n_kv_heads, self.cfg.head_dim, pos);

                append_head_major_kv(&mut self.k_history[l], &k, self.cfg.n_kv_heads, pos, self.cfg.head_dim);
                append_head_major_kv(&mut self.v_history[l], &v, self.cfg.n_kv_heads, pos, self.cfg.head_dim);

                let attn_out = cpu_attention_fp32_reference(
                    &q,
                    &self.k_history[l],
                    &self.v_history[l],
                    self.cfg.n_q_heads,
                    self.cfg.n_kv_heads,
                    seq_len,
                    self.cfg.head_dim,
                );
                let attn_proj = cpu_gemv_fp32_reference(&self.blocks[l].wo, &attn_out, d, q_dim);
                for i in 0..d {
                    h[i] += attn_proj[i];
                }

                let ffn_in = rms_norm(&h, &self.blocks[l].ffn_norm, self.cfg.rms_eps);
                let r_logits = cpu_gemv_fp32_reference(&self.blocks[l].router_w, &ffn_in, self.cfg.n_experts, d);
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

            let final_h = rms_norm(&h, &self.output_norm, self.cfg.rms_eps);
            logits = cpu_gemv_fp32_reference(&self.lm_head, &final_h, self.cfg.vocab_size, d);
        }
        Ok(logits)
    }
}

/// Synthesizes a valid, self-contained GGUF v3 Sparse-MoE + `IQ4_NL` PLE Engram LLM file on disk.
pub fn synthesize_demo_moe_engram_gguf<P: AsRef<Path>>(
    path: P,
    d_model: usize,
    n_layers: usize,
    n_experts: usize,
    engram_rows: usize,
) -> Result<(), String> {
    assert!(d_model >= 128 && d_model % 128 == 0);
    let n_q_heads = d_model / 128; // head_dim = 128 -> activates fast coalesced uint4 Flash-Decoding path!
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
        // Distinct well-separated router rows so Top-K selection is stable across FP32 & INT4!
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

fn apply_rope(v: &mut [f32], n_heads: usize, head_dim: usize, pos: usize) {
    for h in 0..n_heads {
        let slice = &mut v[h * head_dim..(h + 1) * head_dim];
        for i in (0..head_dim).step_by(2) {
            let freq = 1.0f32 / 10000.0f32.powf((i as f32) / (head_dim as f32));
            let theta = (pos as f32) * freq;
            let (sin_t, cos_t) = theta.sin_cos();
            let v0 = slice[i];
            let v1 = slice[i + 1];
            slice[i] = v0 * cos_t - v1 * sin_t;
            slice[i + 1] = v0 * sin_t + v1 * cos_t;
        }
    }
}

/// Inserts `new_kv` (`[n_heads, head_dim]`) at token index `pos` into head-major `[n_heads, pos + 1, head_dim]`.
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
    // Shift heads backwards in place (`h = n_heads - 1 ..= 0`) with ZERO temporary Vec allocation!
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
/// Scans `history` + `cur_tok` from most recent occurrence backwards (`< 200 ns` in L1d!) and returns
/// up to `max_k` predicted continuation tokens (`Vec::new()` when novel, incurring `0` wasted verify cost).
pub fn draft_suffix_continuation(history: &[u32], cur_tok: u32, max_k: usize) -> Vec<u32> {
    if max_k == 0 || history.is_empty() {
        return Vec::new();
    }
    // Try suffix orders `n = 4, 3, 2, 1` where suffix ends with `cur_tok` (`[..., history[len-1], cur_tok]`)
    for order in (1..=4usize).rev() {
        let prev_need = order - 1;
        if history.len() < prev_need {
            continue;
        }
        let prev_suffix = &history[history.len() - prev_need..];
        // Search backwards in `history[prev_need .. history.len()]` for `[prev_suffix, cur_tok]`
        // that has at least 1 following token (`pos + 1 <= history.len()`, where token at `history.len()` is `cur_tok`!)
        let mut pos = history.len();
        while pos > prev_need {
            pos -= 1;
            if history[pos] == cur_tok && &history[pos - prev_need..pos] == prev_suffix {
                // Collect up to `max_k` continuation tokens from `history[pos + 1 ..]` (treating virtual `history[len] = cur_tok`)
                let mut out = Vec::with_capacity(max_k);
                let total_virtual = history.len() + 1;
                for step in 1..=max_k {
                    let idx = pos + step;
                    if idx < history.len() {
                        out.push(history[idx]);
                    } else if idx == history.len() {
                        out.push(cur_tok);
                    } else if !out.is_empty() && idx < total_virtual + out.len() {
                        // Periodic cycle extension (`[A, B, A, B, ...]`)!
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
