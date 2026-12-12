// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `hyperram_vram` — Checkbox 7: HyperVRAM Prototype (Real Dual-GPU OpenCL 1.2 + CPU AVX2
//! Fused `INT4` GEMV & Compressed LLM `KV-Cache` Multi-Head Flash-Decoding Attention).
//!
//! Pure `std` Rust (`edition = "2021"`, zero crates.io dependencies, zero `.lib` link files):
//! - [`opencl`]: Dynamic runtime `OpenCL.dll` / `libOpenCL.so.1` loader (`LoadLibraryA` +
//!   `GetProcAddress` on Windows, `dlopen` + `dlsym` on Linux/Unix) with
//!   deterministic RAII `Drop` wrappers and `CL_PROFILING_COMMAND_START..END` hardware nanosecond
//!   kernel timers.
//! - [`quant`]: Group-32 Asymmetric `INT4` quantizer (`8` nibbles per `u32` + compact scale/min,
//!   `~0.5625 B/elem` vs `4.0 B/elem` FP32 = `7.11x` VRAM savings).
//! - [`gemv`]: Kernel Suite 1 (`GPU FP32 GEMV`, `GPU Unfused Dequant + FP32 GEMV`,
//!   `HyperVRAM Fused INT4 In-Register OpenCL GEMV`, and `CPU AVX2 Fused INT4 GEMV`).
//! - [`kv_cache`]: Kernel Suite 2 (Two-pass online Flash-Decoding Multi-Head / Grouped-Query
//!   Attention over Group-32 `INT4` KV-Cache in GPU registers with zero decompressed `K`/`V`
//!   buffer materialized in VRAM).

pub mod gemv;
pub mod kv_cache;
pub mod opencl;
pub mod quant;

pub use gemv::{
    cpu_gemm_int4_batch_avx2, cpu_gemm_int4_batch_scalar, cpu_gemv_fp32_reference,
    cpu_gemv_int4_avx2, cpu_gemv_int4_scalar, run_gemv_suite, run_gpu_gemv_comparison,
    GemvModeMetrics, GemvSuiteReport, GpuGemvReport, GEMM_INT4_BATCH_MAX_B,
    GEMM_INT4_BATCH_ROWS_PER_WORKGROUP, GEMV_INT4_ROWS_PER_WORKGROUP, GEMV_OPENCL_SOURCE,
};
pub use kv_cache::{
    cpu_attention_fp32_reference, cpu_attention_kv_int4_avx2,
    cpu_attention_kv_int4_causal_batch_avx2, cpu_attention_kv_int4_scalar,
    run_gpu_kv_attention_comparison, run_kv_attention_suite, GpuKvAttentionReport,
    KvAttentionModeMetrics, KvAttentionSuiteReport, KvContextCapacity,
    KV_ATTENTION_OPENCL_SOURCE, KV_PAGE_SHIFT, KV_PAGE_TOKENS,
};
pub use opencl::{
    list_opencl_gpus, opencl_api, ClBuffer, ClEventGuard, ClKernelGuard, ClProgramGuard,
    GpuContext, GpuInfo,
};
pub use quant::{
    cosine_similarity, generate_llm_tensor, max_abs_error, Group32Int4Tensor, GROUP_SIZE,
    U32_PER_GROUP,
};

/// Formats a [`GemvSuiteReport`] into a human-readable Markdown table.
pub fn format_gemv_report(rep: &GemvSuiteReport) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "=== HyperVRAM Suite 1: Group-32 INT4 GEMV ({} x {}, {} iters) ===\n",
        rep.m, rep.k, rep.iterations
    ));
    s.push_str(&format!(
        "Weights: FP32 = {:.2} MiB | HyperVRAM INT4 = {:.3} MiB ({:.4} B/elem, {:.2}x compression)\n",
        rep.weight_fp32_bytes as f64 / (1024.0 * 1024.0),
        rep.weight_int4_bytes as f64 / (1024.0 * 1024.0),
        (rep.weight_int4_bytes as f64) / ((rep.m * rep.k) as f64),
        rep.weight_compression_ratio
    ));
    s.push_str("| Device | Mode | Kernel (ms) | E2E (ms) | VRAM (MiB) | Phys BW (GB/s) | Logical FP32 BW (GB/s) | Cosine Sim |\n");
    s.push_str("|---|---|---:|---:|---:|---:|---:|---:|\n");

    let push_row = |out: &mut String, m: &GemvModeMetrics| {
        out.push_str(&format!(
            "| {} | {} | {:.4} | {:.4} | {:.3} | {:.2} | {:.2} | {:.6} |\n",
            m.device_name,
            m.mode_name,
            m.kernel_ms,
            m.end_to_end_ms,
            m.vram_footprint_bytes as f64 / (1024.0 * 1024.0),
            m.physical_bw_gbps,
            m.effective_logical_fp32_bw_gbps,
            m.cosine_sim_vs_fp32
        ));
    };

    for g in &rep.gpu_reports {
        push_row(&mut s, &g.gpu_fp32);
        push_row(&mut s, &g.gpu_unfused_dequant_fp32);
        push_row(&mut s, &g.gpu_hypervram_fused_int4);
    }
    push_row(&mut s, &rep.cpu_avx2_fused_int4);
    s
}

/// Formats a [`KvAttentionSuiteReport`] into a human-readable Markdown table.
pub fn format_kv_attention_report(rep: &KvAttentionSuiteReport) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "=== HyperVRAM Suite 2: Compressed KV-Cache Flash-Decoding (Q_heads={}, KV_heads={}, seq_len={}, head_dim={}, {} iters) ===\n",
        rep.num_q_heads, rep.num_kv_heads, rep.seq_len, rep.head_dim, rep.iterations
    ));
    s.push_str(&format!(
        "KV-Cache: FP32 = {:.2} MiB | HyperVRAM INT4 = {:.3} MiB ({:.4} B/elem, {:.2}x VRAM savings)\n",
        rep.kv_fp32_bytes as f64 / (1024.0 * 1024.0),
        rep.kv_int4_bytes as f64 / (1024.0 * 1024.0),
        rep.kv_bytes_per_elem,
        rep.kv_compression_ratio
    ));
    let cap = &rep.radeon_520_2gib_capacity;
    let cap_gpu_name = rep
        .gpu_reports
        .iter()
        .find(|r| r.gpu.is_discrete)
        .or_else(|| rep.gpu_reports.first())
        .map(|r| r.gpu.device_name.as_str())
        .unwrap_or("Discrete GPU");
    s.push_str(&format!(
        "{} ({:.2} GiB VRAM) Max Context: 1-Layer FP32 = {} tok vs INT4 = {} tok | {}-Layer LLM FP32 = {} tok vs INT4 = {} tok ({:.2}x)\n",
        cap_gpu_name,
        cap.vram_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        cap.max_context_single_layer_fp32,
        cap.max_context_single_layer_int4,
        cap.num_layers_llm,
        cap.max_context_llm_layers_fp32,
        cap.max_context_llm_layers_int4,
        cap.compression_ratio
    ));
    s.push_str("| Device | Mode | Kernel (ms) | E2E (ms) | KV VRAM (MiB) | Phys BW (GB/s) | Logical FP32 BW (GB/s) | Cosine Sim |\n");
    s.push_str("|---|---|---:|---:|---:|---:|---:|---:|\n");

    let push_row = |out: &mut String, m: &KvAttentionModeMetrics| {
        out.push_str(&format!(
            "| {} | {} | {:.4} | {:.4} | {:.3} | {:.2} | {:.2} | {:.6} |\n",
            m.device_name,
            m.mode_name,
            m.kernel_ms,
            m.end_to_end_ms,
            m.kv_vram_bytes as f64 / (1024.0 * 1024.0),
            m.physical_bw_gbps,
            m.effective_logical_fp32_bw_gbps,
            m.cosine_sim_vs_fp32
        ));
    };

    for g in &rep.gpu_reports {
        push_row(&mut s, &g.gpu_fp32_kv);
        push_row(&mut s, &g.gpu_hypervram_int4_kv);
    }
    push_row(&mut s, &rep.cpu_avx2_int4_kv);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_01_opencl_dual_gpu_discovery() {
        let gpus = list_opencl_gpus();
        if gpus.is_empty() {
            println!(
                "[CI Notice] No OpenCL GPU detected on runner; running CPU AVX2 verification only"
            );
            return;
        }
        println!("\n=== Discovered OpenCL GPUs ({}) ===", gpus.len());
        for (idx, g) in gpus.iter().enumerate() {
            println!(
                "[GPU #{idx}] Platform: `{}` | Device: `{}` | VRAM: {:.2} GiB | LocalMem: {} KiB | CUs: {} | MaxWG: {} | Discrete: {} | OpenCL C: `{}`",
                g.platform_name,
                g.device_name,
                g.global_mem_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                g.local_mem_bytes / 1024,
                g.compute_units,
                g.max_work_group_size,
                g.is_discrete,
                g.opencl_c_version
            );
        }
        #[cfg(windows)]
        {
            assert!(
                gpus.len() >= 2,
                "Expected both AMD Radeon 520 and Intel UHD 620 OpenCL GPUs, found {}",
                gpus.len()
            );
            assert!(
                gpus.iter().any(|g| {
                    let lower = g.device_name.to_ascii_lowercase();
                    g.is_discrete && (lower.contains("radeon") || lower.contains("hainan"))
                }),
                "Expected discrete AMD Radeon (TM) 520 / Hainan GPU"
            );
            assert!(
                gpus.iter()
                    .any(|g| !g.is_discrete && g.device_name.to_ascii_lowercase().contains("uhd")),
                "Expected integrated Intel(R) UHD Graphics 620 GPU"
            );
        }
        #[cfg(unix)]
        {
            assert!(
                !gpus.is_empty(),
                "Expected at least one OpenCL GPU when list_opencl_gpus() is non-empty"
            );
            for g in &gpus {
                assert!(
                    g.global_mem_bytes > 0 && g.compute_units > 0,
                    "Expected positive global_mem_bytes and compute_units on `{}`",
                    g.device_name
                );
            }
        }
    }

    #[test]
    fn test_02_group32_int4_quant_and_avx2_scalar_parity() {
        // Peak RAM < 1 MiB (64 x 2048 = 512 KiB FP32)
        let m = 64;
        let k = 2048;
        let w = generate_llm_tensor(m * k, 0x1234_5678, 0.6);
        let x = generate_llm_tensor(k, 0x8765_4321, 0.9);
        let w_q4 = Group32Int4Tensor::quantize(&w, k);
        let deq = w_q4.dequantize_to_vec();
        let cos_deq = cosine_similarity(&w, &deq);
        println!(
            "Group-32 INT4 raw weight cosine={:.6}, ratio={:.3}x ({:.4} B/elem)",
            cos_deq,
            w_q4.compression_ratio(),
            w_q4.bytes_per_element()
        );
        assert!(cos_deq > 0.996, "Expected raw weight cosine > 0.996, got {cos_deq}");
        assert!(w_q4.compression_ratio() > 6.90);

        let y_ref = cpu_gemv_fp32_reference(&w, &x, m, k);
        let mut y_scalar = vec![0.0f32; m];
        let mut y_avx2 = vec![0.0f32; m];
        cpu_gemv_int4_scalar(&w_q4, &x, m, k, &mut y_scalar);
        cpu_gemv_int4_avx2(&w_q4, &x, m, k, &mut y_avx2);

        let parity_err = max_abs_error(&y_scalar, &y_avx2);
        let cos_avx2 = cosine_similarity(&y_avx2, &y_ref);
        assert!(
            parity_err < 1.0e-3,
            "AVX2 vs scalar GEMV mismatch: max_abs_err = {parity_err}"
        );
        assert!(cos_avx2 > 0.999, "AVX2 GEMV cosine vs FP32 = {cos_avx2}");

        // Verify KV-cache AVX2 vs scalar parity on unaligned seq_len = 300
        let n_qh = 8;
        let n_kvh = 4;
        let seq = 300;
        let dim = 128;
        let q = generate_llm_tensor(n_qh * dim, 0x1111, 0.5);
        let kf = generate_llm_tensor(n_kvh * seq * dim, 0x2222, 0.5);
        let vf = generate_llm_tensor(n_kvh * seq * dim, 0x3333, 0.5);
        let (kq4, pages) =
            Group32Int4Tensor::quantize_kv_heads(&kf, n_kvh, seq, dim, KV_PAGE_TOKENS);
        let (vq4, _) =
            Group32Int4Tensor::quantize_kv_heads(&vf, n_kvh, seq, dim, KV_PAGE_TOKENS);
        let out_ref = cpu_attention_fp32_reference(&q, &kf, &vf, n_qh, n_kvh, seq, dim);

        let mut out_sc = vec![0.0f32; n_qh * dim];
        let mut out_av = vec![0.0f32; n_qh * dim];
        cpu_attention_kv_int4_scalar(&q, &kq4, &vq4, pages, n_qh, n_kvh, seq, dim, &mut out_sc);
        cpu_attention_kv_int4_avx2(&q, &kq4, &vq4, pages, n_qh, n_kvh, seq, dim, &mut out_av);

        let kv_parity_err = max_abs_error(&out_sc, &out_av);
        let kv_cos = cosine_similarity(&out_av, &out_ref);
        assert!(
            kv_parity_err < 1.0e-4,
            "AVX2 vs scalar KV attention mismatch: {kv_parity_err}"
        );
        assert!(kv_cos > 0.998, "AVX2 KV attention cosine = {kv_cos}");
    }

    #[test]
    fn test_03_live_dual_gpu_gemv_suite_1024x2048() {
        // Host RAM budget: 1024 * 2048 * 4 B = 8.0 MiB FP32 + 1.13 MiB INT4 (~9.2 MiB << 32 MiB)
        let gpus = list_opencl_gpus();
        if gpus.is_empty() {
            println!(
                "[CI Notice] No OpenCL GPU detected on runner; running CPU AVX2 verification only"
            );
            let report = run_gemv_suite(&gpus, 1024, 2048, 10)
                .expect("CPU AVX2 GEMV suite must execute cleanly");
            println!("\n{}", format_gemv_report(&report));
            assert!(report.weight_compression_ratio > 7.0);
            assert!(report.cpu_avx2_fused_int4.cosine_sim_vs_fp32 > 0.999);
            return;
        }
        #[cfg(windows)]
        assert!(gpus.len() >= 2, "Requires both live OpenCL GPUs");

        let report = run_gemv_suite(&gpus, 1024, 2048, 10)
            .expect("Dual-GPU GEMV suite must compile and execute cleanly on OpenCL 1.2");
        println!("\n{}", format_gemv_report(&report));

        assert!(
            report.weight_compression_ratio > 7.0,
            "Expected ~7.1x weight compression, got {:.3}x",
            report.weight_compression_ratio
        );
        assert!(
            report.cpu_avx2_fused_int4.cosine_sim_vs_fp32 > 0.999,
            "CPU AVX2 GEMV cosine {:.6} <= 0.999",
            report.cpu_avx2_fused_int4.cosine_sim_vs_fp32
        );

        for g in &report.gpu_reports {
            assert!(
                g.gpu_fp32.cosine_sim_vs_fp32 > 0.99999,
                "{}: GPU FP32 GEMV cosine {:.6}",
                g.gpu.device_name,
                g.gpu_fp32.cosine_sim_vs_fp32
            );
            assert!(
                g.gpu_unfused_dequant_fp32.cosine_sim_vs_fp32 > 0.999,
                "{}: GPU Unfused GEMV cosine {:.6}",
                g.gpu.device_name,
                g.gpu_unfused_dequant_fp32.cosine_sim_vs_fp32
            );
            assert!(
                g.gpu_hypervram_fused_int4.cosine_sim_vs_fp32 > 0.999,
                "{}: HyperVRAM Fused INT4 GEMV cosine {:.6}",
                g.gpu.device_name,
                g.gpu_hypervram_fused_int4.cosine_sim_vs_fp32
            );
            assert!(
                g.gpu_hypervram_fused_int4.kernel_ms > 0.0,
                "{}: Expected non-zero hardware profiling time",
                g.gpu.device_name
            );
            // Prove unfused decompression bloats VRAM footprint beyond raw FP32,
            // while HyperVRAM Fused INT4 slashes VRAM footprint ~7.1x!
            assert!(
                g.gpu_unfused_dequant_fp32.vram_footprint_bytes
                    > g.gpu_fp32.vram_footprint_bytes
            );
            assert!(
                g.gpu_hypervram_fused_int4.vram_footprint_bytes * 6
                    < g.gpu_fp32.vram_footprint_bytes
            );
        }
    }

    #[test]
    fn test_04_live_dual_gpu_compressed_kv_attention_mha_and_gqa_4096() {
        let gpus = list_opencl_gpus();
        if gpus.is_empty() {
            println!(
                "[CI Notice] No OpenCL GPU detected on runner; running CPU AVX2 verification only"
            );
            let mha_rep = run_kv_attention_suite(&gpus, 16, 16, 1024, 128, 10)
                .expect("CPU AVX2 MHA 16x1024x128 Flash-Decoding must succeed");
            println!("\n{}", format_kv_attention_report(&mha_rep));
            assert!(mha_rep.kv_compression_ratio > 7.09);
            assert!(mha_rep.cpu_avx2_int4_kv.cosine_sim_vs_fp32 > 0.998);
            let gqa_rep = run_kv_attention_suite(&gpus, 16, 4, 4096, 128, 10)
                .expect("CPU AVX2 GQA 16/4x4096x128 Flash-Decoding must succeed");
            assert!(gqa_rep.kv_compression_ratio > 7.10);
            assert!(gqa_rep.cpu_avx2_int4_kv.cosine_sim_vs_fp32 > 0.998);
            return;
        }
        #[cfg(windows)]
        assert!(gpus.len() >= 2, "Requires both live OpenCL GPUs");

        // Scope A: Standard MHA (16 heads, seq_len = 1024, head_dim = 128) -> ~18.3 MiB host RAM (<= 32 MiB)
        {
            let mha_rep = run_kv_attention_suite(&gpus, 16, 16, 1024, 128, 10)
                .expect("Dual-GPU MHA 16x1024x128 Flash-Decoding must succeed");
            println!("\n{}", format_kv_attention_report(&mha_rep));

            assert!(
                mha_rep.kv_compression_ratio > 7.09,
                "Expected ~7.11x KV compression, got {:.3}x",
                mha_rep.kv_compression_ratio
            );
            assert!(
                mha_rep.cpu_avx2_int4_kv.cosine_sim_vs_fp32 > 0.998,
                "CPU AVX2 MHA cosine {:.6} <= 0.998",
                mha_rep.cpu_avx2_int4_kv.cosine_sim_vs_fp32
            );
            for g in &mha_rep.gpu_reports {
                assert!(
                    g.gpu_fp32_kv.cosine_sim_vs_fp32 > 0.99999,
                    "{}: GPU FP32 KV cosine {:.6}",
                    g.gpu.device_name,
                    g.gpu_fp32_kv.cosine_sim_vs_fp32
                );
                assert!(
                    g.gpu_hypervram_int4_kv.cosine_sim_vs_fp32 > 0.998,
                    "{}: HyperVRAM INT4 KV cosine {:.6} <= 0.998",
                    g.gpu.device_name,
                    g.gpu_hypervram_int4_kv.cosine_sim_vs_fp32
                );
                assert!(g.gpu_hypervram_int4_kv.kernel_ms > 0.0);
            }
        }

        // Scope B: Long-Context 4096-token GQA (16 Q heads, 4 KV heads, seq_len = 4096, head_dim = 128)
        // Exercises 4 full 1024-token Online Softmax tiles across BOTH GPUs while using only ~18.3 MiB host RAM!
        {
            let gqa_rep = run_kv_attention_suite(&gpus, 16, 4, 4096, 128, 10)
                .expect("Dual-GPU GQA 16/4x4096x128 Flash-Decoding must succeed");
            println!("\n{}", format_kv_attention_report(&gqa_rep));

            assert!(gqa_rep.kv_compression_ratio > 7.10);
            assert!(gqa_rep.cpu_avx2_int4_kv.cosine_sim_vs_fp32 > 0.998);
            for g in &gqa_rep.gpu_reports {
                assert!(
                    g.gpu_fp32_kv.cosine_sim_vs_fp32 > 0.99999,
                    "{}: GQA-4096 FP32 KV cosine {:.6}",
                    g.gpu.device_name,
                    g.gpu_fp32_kv.cosine_sim_vs_fp32
                );
                assert!(
                    g.gpu_hypervram_int4_kv.cosine_sim_vs_fp32 > 0.998,
                    "{}: GQA-4096 HyperVRAM INT4 KV cosine {:.6} <= 0.998",
                    g.gpu.device_name,
                    g.gpu_hypervram_int4_kv.cosine_sim_vs_fp32
                );
            }
        }

        // Scope C: Non-128 head_dim = 64 and partial tile boundary seq_len = 1500 (< 4 MiB host RAM)
        {
            let edge_rep = run_kv_attention_suite(&gpus, 8, 8, 1500, 64, 4)
                .expect("Dual-GPU MHA 8x1500x64 edge-tile Flash-Decoding must succeed");
            for g in &edge_rep.gpu_reports {
                assert!(g.gpu_fp32_kv.cosine_sim_vs_fp32 > 0.99999);
                assert!(g.gpu_hypervram_int4_kv.cosine_sim_vs_fp32 > 0.998);
            }
        }
    }

    #[test]
    fn test_05_batched_int4_gemm_and_concat_rows_parity() {
        let m = 256usize;
        let k = 512usize;
        let w = generate_llm_tensor(m * k, 0x2026_B47C_0001, 0.25);
        let q_top = Group32Int4Tensor::quantize(&w[..128 * k], k);
        let q_bot = Group32Int4Tensor::quantize(&w[128 * k..], k);
        let q_cat = Group32Int4Tensor::concat_rows(&[&q_top, &q_bot], k);

        for b_sz in [1usize, 3, 8] {
            let x_batch = generate_llm_tensor(b_sz * k, 0x2026_B47C_0010 + b_sz as u64, 0.5);
            let mut ref_out = vec![0.0f32; b_sz * m];
            for bi in 0..b_sz {
                let x = &x_batch[bi * k..(bi + 1) * k];
                cpu_gemv_int4_avx2(&q_top, x, 128, k, &mut ref_out[bi * m..bi * m + 128]);
                cpu_gemv_int4_avx2(&q_bot, x, 128, k, &mut ref_out[bi * m + 128..(bi + 1) * m]);
            }

            let mut avx_batch = vec![0.0f32; b_sz * m];
            cpu_gemm_int4_batch_avx2(&q_cat, &x_batch, b_sz, m, k, &mut avx_batch);
            assert!(
                max_abs_error(&ref_out, &avx_batch) < 1e-4,
                "AVX2 batched GEMM mismatch at B={b_sz}"
            );

            let mut sc_batch = vec![0.0f32; b_sz * m];
            cpu_gemm_int4_batch_scalar(&q_cat, &x_batch, b_sz, m, k, &mut sc_batch);
            assert!(
                max_abs_error(&ref_out, &sc_batch) < 1e-4,
                "Scalar batched GEMM mismatch at B={b_sz}"
            );

            for gpu in &list_opencl_gpus() {
                let ctx = GpuContext::new(gpu).unwrap();
                let prog = ctx.build_program(GEMV_OPENCL_SOURCE, "-cl-mad-enable").unwrap();
                let kern = prog.create_kernel("gemm_int4_batch_fused_kernel").unwrap();
                let d_q4 = ctx
                    .upload_slice(opencl::CL_MEM_READ_ONLY, &q_cat.packed_q4)
                    .unwrap();
                let d_m = ctx
                    .upload_slice(opencl::CL_MEM_READ_ONLY, &q_cat.packed_meta)
                    .unwrap();
                let d_s = ctx
                    .upload_slice(opencl::CL_MEM_READ_ONLY, &q_cat.super_params)
                    .unwrap();
                let d_x = ctx
                    .upload_slice(opencl::CL_MEM_READ_ONLY, &x_batch)
                    .unwrap();
                let d_y = ctx
                    .alloc_buffer::<f32>(opencl::CL_MEM_WRITE_ONLY, b_sz * m)
                    .unwrap();
                let groups_per_row = (k / GROUP_SIZE) as u32;
                let m_u32 = m as u32;
                let b_u32 = b_sz as u32;
                kern.set_arg_buffer(0, &d_q4).unwrap();
                kern.set_arg_buffer(1, &d_m).unwrap();
                kern.set_arg_buffer(2, &d_s).unwrap();
                kern.set_arg_buffer(3, &d_x).unwrap();
                kern.set_arg_buffer(4, &d_y).unwrap();
                kern.set_arg_val(5, m_u32).unwrap();
                kern.set_arg_val(6, groups_per_row).unwrap();
                kern.set_arg_val(7, b_u32).unwrap();
                let local_ws = 128usize;
                let rows_per_wg = GEMM_INT4_BATCH_ROWS_PER_WORKGROUP;
                let global_ws = m.div_ceil(rows_per_wg) * local_ws;
                let ev = ctx.enqueue_1d(&kern, global_ws, local_ws).unwrap();
                ev.wait().unwrap();
                let mut gpu_out = vec![0.0f32; b_sz * m];
                ctx.read_buffer(&d_y, &mut gpu_out).unwrap();
                let err = max_abs_error(&ref_out, &gpu_out);
                assert!(
                    err < 1e-3,
                    "GPU `{}` batched INT4 GEMM mismatch at B={b_sz}: {err}",
                    gpu.device_name
                );
            }
        }
    }
}
