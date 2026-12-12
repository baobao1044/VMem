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
    cosine_similarity, cpu_attention_fp32_reference, cpu_attention_kv_int4_avx2,
    cpu_gemv_fp32_reference, cpu_gemv_int4_avx2, ClBuffer, ClKernelGuard, ClProgramGuard,
    GpuContext, GpuInfo, Group32Int4Tensor, GEMV_INT4_ROWS_PER_WORKGROUP, GEMV_OPENCL_SOURCE,
    GROUP_SIZE, KV_ATTENTION_OPENCL_SOURCE, KV_PAGE_SHIFT, KV_PAGE_TOKENS,
};

use crate::dequant::{
    dequantize_gguf_bytes, encode_f32, encode_iq4_nl, encode_q8_0,
    stream_transcode_matrix_to_hypervram,
};
use crate::engram::EngramAccelerator;
use crate::gguf::{GgmlType, GgufBuilder, GgufFile, GgufTensorInfo};

/// Compiled OpenCL 1.2 runtime holding reusable activation buffers and kernels on a target GPU.
pub struct OpenClLlmRuntime {
    pub ctx: GpuContext,
    _gemv_prog: ClProgramGuard,
    _kv_prog: ClProgramGuard,
    pub k_gemv_int4: ClKernelGuard,
    pub k_flash_kv_int4: ClKernelGuard,
    d_x: ClBuffer<f32>,
    d_y: ClBuffer<f32>,
}

impl OpenClLlmRuntime {
    pub fn new(gpu: &GpuInfo, max_dim: usize) -> Result<Self, String> {
        let ctx = GpuContext::new(gpu)?;
        let gemv_prog = ctx.build_program(GEMV_OPENCL_SOURCE, "-cl-mad-enable")?;
        let kv_prog = ctx.build_program(KV_ATTENTION_OPENCL_SOURCE, "-cl-mad-enable")?;
        let k_gemv_int4 = gemv_prog.create_kernel("gemv_int4_fused_kernel")?;
        let k_flash_kv_int4 = kv_prog.create_kernel("flash_decode_kv_int4_kernel")?;
        let cap = max_dim.max(256);
        let d_x = ctx.alloc_buffer::<f32>(CL_MEM_READ_ONLY, cap)?;
        let d_y = ctx.alloc_buffer::<f32>(CL_MEM_WRITE_ONLY, cap)?;
        Ok(Self {
            ctx,
            _gemv_prog: gemv_prog,
            _kv_prog: kv_prog,
            k_gemv_int4,
            k_flash_kv_int4,
            d_x,
            d_y,
        })
    }

    pub fn ensure_scratch(&mut self, needed_x: usize, needed_y: usize) -> Result<(), String> {
        if needed_x > self.d_x.len() {
            self.d_x = self.ctx.alloc_buffer::<f32>(CL_MEM_READ_ONLY, needed_x)?;
        }
        if needed_y > self.d_y.len() {
            self.d_y = self.ctx.alloc_buffer::<f32>(CL_MEM_WRITE_ONLY, needed_y)?;
        }
        Ok(())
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
                gpu_rt.ctx.write_buffer(&gpu_rt.d_x, x)?;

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
        let _ = lin.forward(Some(&mut rt), &x, &mut y_out)?; // warmup

        let mut total_ns = 0u64;
        let t0 = Instant::now();
        for _ in 0..iterations {
            total_ns += lin.forward(Some(&mut rt), &x, &mut y_out)?;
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
    wq: TieredLinearInt4,
    wk: TieredLinearInt4,
    wv: TieredLinearInt4,
    wo: TieredLinearInt4,
    ffn_norm: Vec<f32>,
    router_w: Vec<f32>, // [n_experts, d_model] exact FP32 router
    experts: Vec<(TieredLinearInt4, TieredLinearInt4, TieredLinearInt4)>, // (gate, up, down)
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
    // Rolling KV-cache `[n_layers][n_kv_heads, seq, head_dim]` quantized on-the-fly into Group-32 INT4!
    k_history: Vec<Vec<f32>>,
    v_history: Vec<Vec<f32>>,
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
        let max_dim = cfg
            .d_model
            .max(cfg.ffn_dim)
            .max(cfg.vocab_size)
            .max(cfg.n_q_heads * cfg.head_dim);
        let rt = match gpu {
            Some(g) => Some(OpenClLlmRuntime::new(g, max_dim)?),
            None => None,
        };
        let device_label = gpu
            .map(|g| format!("{} (Zero-CUDA OpenCL 1.2)", g.device_name))
            .unwrap_or_else(|| "CPU AVX2+FMA3 (Headless Fallback)".to_string());

        let token_embd = read_f32_tensor(gguf, "token_embd.weight")?;
        let output_norm = read_f32_tensor(gguf, "output_norm.weight")?;

        let load_lin = |tname: &str, slice: usize, force_cpu: bool| -> Result<TieredLinearInt4, String> {
            let info = gguf
                .tensor(tname)
                .ok_or_else(|| format!("Missing tensor `{tname}`"))?;
            let (m, k) = info.matrix_m_k().ok_or("Expected 2D/3D tensor")?;
            let q4 = stream_transcode_matrix_to_hypervram(gguf, info, slice)?;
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
            let wq = load_lin(&format!("blk.{l}.attn_q.weight"), 0, false)?;
            let wk = load_lin(&format!("blk.{l}.attn_k.weight"), 0, false)?;
            let wv = load_lin(&format!("blk.{l}.attn_v.weight"), 0, false)?;
            let wo = load_lin(&format!("blk.{l}.attn_output.weight"), 0, false)?;
            let ffn_norm = read_f32_tensor(gguf, &format!("blk.{l}.ffn_norm.weight"))?;
            let router_w = read_f32_tensor(gguf, &format!("blk.{l}.ffn_gate_inp.weight"))?;

            let moe_on_cpu = l < n_cpu_moe;
            let mut experts = Vec::with_capacity(cfg.n_experts);
            for e in 0..cfg.n_experts {
                let wg = load_lin(&format!("blk.{l}.ffn_gate_exps.weight"), e, moe_on_cpu)?;
                let wu = load_lin(&format!("blk.{l}.ffn_up_exps.weight"), e, moe_on_cpu)?;
                let wd = load_lin(&format!("blk.{l}.ffn_down_exps.weight"), e, moe_on_cpu)?;
                experts.push((wg, wu, wd));
            }
            blocks.push(MoEBlockWeights {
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

        let lm_head = load_lin("output.weight", 0, false)?;
        let n_layers = cfg.n_layers;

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
            k_history: vec![Vec::new(); n_layers],
            v_history: vec![Vec::new(); n_layers],
            token_history: Vec::new(),
        })
    }

    pub fn reset_kv_cache(&mut self) {
        for l in 0..self.cfg.n_layers {
            self.k_history[l].clear();
            self.v_history[l].clear();
        }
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
            for lin in [&b.wq, &b.wk, &b.wv, &b.wo] {
                vram += lin.vram_bytes();
                cram += lin.cpu_ram_bytes();
            }
            for (g, u, d) in &b.experts {
                vram += g.vram_bytes() + u.vram_bytes() + d.vram_bytes();
                cram += g.cpu_ram_bytes() + u.cpu_ram_bytes() + d.cpu_ram_bytes();
            }
        }
        (vram, cram)
    }

    /// Runs prompt prefill (with batch `EngramAccelerator` lookahead!) + `gen_len` autoregressive decode steps.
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

        // Pre-fetch all prompt PLE Engram vectors in ONE coalesced batch via EngramAccelerator!
        let prompt_ple_vecs = if let Some(acc) = &mut self.engram_acc {
            let (vecs, m) = acc.lookup_batch_accelerated(gguf, prompt_tokens, 4)?;
            total_eng_hits += m.hot_cache_hits;
            total_eng_ios += m.coalesced_io_syscalls;
            Some(vecs)
        } else {
            None
        };

        let t_prefill = Instant::now();
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        for (idx, &tok) in prompt_tokens.iter().enumerate() {
            let ple_slice = prompt_ple_vecs
                .as_ref()
                .map(|v| &v[idx * self.cfg.ple_dim..(idx + 1) * self.cfg.ple_dim]);
            logits = self.forward_one_token(gguf, tok, ple_slice, &mut total_eng_hits, &mut total_eng_ios)?;
        }
        let prefill_s = t_prefill.elapsed().as_secs_f64().max(1e-9);

        let mut generated = Vec::with_capacity(gen_len);
        let t_dec = Instant::now();
        for _ in 0..gen_len {
            let next_tok = argmax(&logits) as u32;
            generated.push(next_tok);
            logits = self.forward_one_token(gguf, next_tok, None, &mut total_eng_hits, &mut total_eng_ios)?;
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
        })
    }

    fn forward_one_token(
        &mut self,
        gguf: &GgufFile,
        tok: u32,
        precomputed_ple: Option<&[f32]>,
        eng_hits: &mut usize,
        eng_ios: &mut usize,
    ) -> Result<Vec<f32>, String> {
        let d = self.cfg.d_model;
        let pos = self.token_history.len();
        self.token_history.push(tok);

        let t_idx = (tok as usize) % self.cfg.vocab_size;
        let mut h = self.token_embd[t_idx * d..(t_idx + 1) * d].to_vec();

        // Inject PLE / Engram n-gram residual
        if let (Some(acc), Some(proj)) = (&mut self.engram_acc, &self.ple_proj) {
            let ple_vec = if let Some(pre) = precomputed_ple {
                pre.to_vec()
            } else {
                let tail_start = self.token_history.len().saturating_sub(acc.ple.ngram_size);
                let window = &self.token_history[tail_start..];
                let (v, m) = acc.lookup_batch_accelerated(gguf, window, 2)?;
                *eng_hits += m.hot_cache_hits;
                *eng_ios += m.coalesced_io_syscalls;
                v[(window.len() - 1) * self.cfg.ple_dim..window.len() * self.cfg.ple_dim].to_vec()
            };
            let mut ple_inj = vec![0.0f32; d];
            proj.forward(self.rt.as_mut(), &ple_vec, &mut ple_inj)?;
            for i in 0..d {
                h[i] += ple_inj[i];
            }
        }

        let q_dim = self.cfg.n_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let seq_len = pos + 1;

        for l in 0..self.cfg.n_layers {
            let norm_h = rms_norm(&h, &self.blocks[l].attn_norm, self.cfg.rms_eps);
            let mut q = vec![0.0f32; q_dim];
            let mut k = vec![0.0f32; kv_dim];
            let mut v = vec![0.0f32; kv_dim];

            self.blocks[l].wq.forward(self.rt.as_mut(), &norm_h, &mut q)?;
            self.blocks[l].wk.forward(self.rt.as_mut(), &norm_h, &mut k)?;
            self.blocks[l].wv.forward(self.rt.as_mut(), &norm_h, &mut v)?;

            apply_rope(&mut q, self.cfg.n_q_heads, self.cfg.head_dim, pos);
            apply_rope(&mut k, self.cfg.n_kv_heads, self.cfg.head_dim, pos);

            // Append into head-major `[n_kv_heads, seq_len, head_dim]` history and run INT4 KV Flash-Decoding!
            append_head_major_kv(
                &mut self.k_history[l],
                &k,
                self.cfg.n_kv_heads,
                pos,
                self.cfg.head_dim,
            );
            append_head_major_kv(
                &mut self.v_history[l],
                &v,
                self.cfg.n_kv_heads,
                pos,
                self.cfg.head_dim,
            );

            let (k_q4, pages_per_head) = Group32Int4Tensor::quantize_kv_heads(
                &self.k_history[l],
                self.cfg.n_kv_heads,
                seq_len,
                self.cfg.head_dim,
                KV_PAGE_TOKENS,
            );
            let (v_q4, _) = Group32Int4Tensor::quantize_kv_heads(
                &self.v_history[l],
                self.cfg.n_kv_heads,
                seq_len,
                self.cfg.head_dim,
                KV_PAGE_TOKENS,
            );

            let mut attn_out = vec![0.0f32; q_dim];
            if let Some(gpu_rt) = self.rt.as_mut() {
                let d_q = gpu_rt.ctx.upload_slice(CL_MEM_READ_ONLY, &q)?;
                let d_kq4 = gpu_rt.ctx.upload_slice(CL_MEM_READ_ONLY, &k_q4.packed_q4)?;
                let d_km = gpu_rt.ctx.upload_slice(CL_MEM_READ_ONLY, &k_q4.packed_meta)?;
                let d_ks = gpu_rt.ctx.upload_slice(CL_MEM_READ_ONLY, &k_q4.super_params)?;
                let d_vq4 = gpu_rt.ctx.upload_slice(CL_MEM_READ_ONLY, &v_q4.packed_q4)?;
                let d_vm = gpu_rt.ctx.upload_slice(CL_MEM_READ_ONLY, &v_q4.packed_meta)?;
                let d_vs = gpu_rt.ctx.upload_slice(CL_MEM_READ_ONLY, &v_q4.super_params)?;
                let d_out = gpu_rt.ctx.alloc_buffer::<f32>(CL_MEM_WRITE_ONLY, q_dim)?;

                let gqa_ratio = (self.cfg.n_q_heads / self.cfg.n_kv_heads) as u32;
                let inv_sqrt_d = 1.0f32 / (self.cfg.head_dim as f32).sqrt();

                gpu_rt.k_flash_kv_int4.set_arg_buffer(0, &d_q)?;
                gpu_rt.k_flash_kv_int4.set_arg_buffer(1, &d_kq4)?;
                gpu_rt.k_flash_kv_int4.set_arg_buffer(2, &d_km)?;
                gpu_rt.k_flash_kv_int4.set_arg_buffer(3, &d_ks)?;
                gpu_rt.k_flash_kv_int4.set_arg_buffer(4, &d_vq4)?;
                gpu_rt.k_flash_kv_int4.set_arg_buffer(5, &d_vm)?;
                gpu_rt.k_flash_kv_int4.set_arg_buffer(6, &d_vs)?;
                gpu_rt.k_flash_kv_int4.set_arg_buffer(7, &d_out)?;
                gpu_rt.k_flash_kv_int4.set_arg_val(8, seq_len as u32)?;
                gpu_rt.k_flash_kv_int4.set_arg_val(9, self.cfg.head_dim as u32)?;
                gpu_rt.k_flash_kv_int4.set_arg_val(10, gqa_ratio)?;
                gpu_rt.k_flash_kv_int4.set_arg_val(11, pages_per_head as u32)?;
                gpu_rt.k_flash_kv_int4.set_arg_val(12, KV_PAGE_SHIFT)?;
                gpu_rt.k_flash_kv_int4.set_arg_val(13, inv_sqrt_d)?;

                let ev = gpu_rt.ctx.enqueue_1d(
                    &gpu_rt.k_flash_kv_int4,
                    self.cfg.n_q_heads * 128,
                    128,
                )?;
                ev.wait()?;
                gpu_rt.ctx.read_buffer(&d_out, &mut attn_out)?;
            } else {
                cpu_attention_kv_int4_avx2(
                    &q,
                    &k_q4,
                    &v_q4,
                    pages_per_head,
                    self.cfg.n_q_heads,
                    self.cfg.n_kv_heads,
                    seq_len,
                    self.cfg.head_dim,
                    &mut attn_out,
                );
            }

            let mut attn_proj = vec![0.0f32; d];
            self.blocks[l]
                .wo
                .forward(self.rt.as_mut(), &attn_out, &mut attn_proj)?;
            for i in 0..d {
                h[i] += attn_proj[i];
            }

            // Sparse Top-K MoE SwiGLU FFN (VRAM experts run on OpenCL GPU, -ncmoe experts run on CPU AVX2!)
            let ffn_in = rms_norm(&h, &self.blocks[l].ffn_norm, self.cfg.rms_eps);
            let router_logits =
                cpu_gemv_fp32_reference(&self.blocks[l].router_w, &ffn_in, self.cfg.n_experts, d);
            let topk = topk_softmax(&router_logits, self.cfg.n_experts_used);

            let mut moe_sum = vec![0.0f32; d];
            let mut gate_buf = vec![0.0f32; self.cfg.ffn_dim];
            let mut up_buf = vec![0.0f32; self.cfg.ffn_dim];
            let mut swiglu = vec![0.0f32; self.cfg.ffn_dim];
            let mut down_buf = vec![0.0f32; d];

            for (exp_idx, weight) in topk {
                let (wg, wu, wd) = &self.blocks[l].experts[exp_idx];
                wg.forward(self.rt.as_mut(), &ffn_in, &mut gate_buf)?;
                wu.forward(self.rt.as_mut(), &ffn_in, &mut up_buf)?;
                for i in 0..self.cfg.ffn_dim {
                    let g = gate_buf[i];
                    let silu = g / (1.0 + (-g).exp());
                    swiglu[i] = silu * up_buf[i];
                }
                wd.forward(self.rt.as_mut(), &swiglu, &mut down_buf)?;
                for i in 0..d {
                    moe_sum[i] += weight * down_buf[i];
                }
            }
            for i in 0..d {
                h[i] += moe_sum[i];
            }
        }

        let final_h = rms_norm(&h, &self.output_norm, self.cfg.rms_eps);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.lm_head
            .forward(self.rt.as_mut(), &final_h, &mut logits)?;
        Ok(logits)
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

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    x.iter().zip(w.iter()).map(|(&xi, &wi)| xi * scale * wi).collect()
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
    let mut updated = vec![0.0f32; n_heads * new_seq * head_dim];
    for h in 0..n_heads {
        if pos > 0 {
            let old_s = h * pos * head_dim;
            let dst_s = h * new_seq * head_dim;
            updated[dst_s..dst_s + pos * head_dim]
                .copy_from_slice(&history[old_s..old_s + pos * head_dim]);
        }
        let dst_new = (h * new_seq + pos) * head_dim;
        updated[dst_new..dst_new + head_dim]
            .copy_from_slice(&new_kv[h * head_dim..(h + 1) * head_dim]);
    }
    *history = updated;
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
