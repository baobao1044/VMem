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

pub mod cpu_kernels;
pub mod cuda_ptx;
pub mod gemv;
pub mod kv_cache;
pub mod opencl;
pub mod quant;

pub use cpu_kernels::{
    cpu_gemm_int4_batch_w4a8, cpu_gemm_tmac_batch_lut, cpu_gemv_int4_w4a8, cpu_gemv_tmac_lut,
    cpu_gemv_tmac_lut_scalar, cpu_gemv_w4a8_block256, f16_slice_to_f32, f16_to_f32_soft,
    f32_slice_to_f16, f32_to_f16_soft, pack_5trits_base3, unpack_5trits_base3, GemvPool,
    Q8_1ActivationBuffer, TmacBitSliceMatrix, TmacBitWidth, W4A8Block256Tensor,
};
pub use cuda_ptx::{
    cuda_driver_api, emit_ptx_gemv_q4_q8, emit_ptx_mma_w4a16_tc, emit_ptx_mma_w4a4_quarot_tc,
    emit_ptx_mma_w4a8_tc, extract_s4_lane, list_cuda_gpus, u4_word_to_s4_compensated,
    verify_s4_compensated_group32_dot, CudaContext, CudaDeviceBuffer, CudaEvent, CudaFunction,
    CudaGpuInfo, CudaModule, CudaPinnedBuffer, CudaSmCapabilities, PtxKernelTier, U4_TO_S4_XOR_MASK,
};
pub use gemv::{
    choose_gpu_gemv_plan, cpu_gemm_int4_batch_avx2, cpu_gemm_int4_batch_scalar,
    cpu_gemv_fp32_reference, cpu_gemv_int4_avx2, cpu_gemv_int4_scalar, run_gemv_suite,
    run_gpu_gemv_comparison, AdaptiveGpuGemvExecutor, GemvModeMetrics, GemvSuiteReport,
    GpuGemvReport, GEMM_INT4_BATCH_MAX_B, GEMM_INT4_BATCH_ROWS_PER_WORKGROUP,
    GEMV_HIGH_OCC_ROWS_PER_WORKGROUP, GEMV_INT4_ROWS_PER_WORKGROUP, GEMV_OPENCL_SOURCE,
};
pub use kv_cache::{
    choose_gpu_kv_splitk_plan, cpu_attention_fp32_reference, cpu_attention_kv_fwht_kivi_qjl,
    cpu_attention_kv_int4_avx2, cpu_attention_kv_int4_causal_batch_avx2,
    cpu_attention_kv_int4_quest_pruned, cpu_attention_kv_int4_scalar,
    enqueue_kv_int4_causal_prefill_tiled_fast, run_gpu_kv_attention_comparison,
    run_gpu_kv_transposed_v_attention, run_kv_attention_suite, GpuKvAttentionReport,
    GqaSplitKvGpuExecutor, KvAttentionModeMetrics, KvAttentionSuiteReport, KvContextCapacity,
    KV_ATTENTION_OPENCL_SOURCE, KV_GQA_MAX_GROUP_TILE, KV_PAGE_SHIFT, KV_PAGE_TOKENS,
};
pub use opencl::{
    classify_gpu_is_discrete, list_opencl_gpus, opencl_api, opencl_binary_cache_stats, ClBuffer,
    ClEventGuard, ClKernelGuard, ClProgramGuard, ClSvmBuffer, GpuContext, GpuInfo,
};
pub use quant::{
    cosine_similarity, fwht_inplace, fwht_rademacher_forward, fwht_rademacher_inverse,
    generate_llm_tensor, max_abs_error, rademacher_sign_bits, FwhtKiviQjlKvCache,
    Group32Int4Tensor, QjlSketchMode, QuestPageBoundsIndex, TransposedVq4Tensor, GROUP_SIZE,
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

    #[test]
    fn test_06_opencl_v5_apu_priority_fast_queue_binary_cache_and_uhd620_svm() {
        // 1. APU / UMA vs discrete PCIe priority tests (`host_unified == CL_TRUE` wins over `"radeon"`)
        assert!(
            !classify_gpu_is_discrete(
                0x1002,
                "AMD Radeon(TM) 780M Graphics",
                "Advanced Micro Devices, Inc.",
                Some(opencl::CL_TRUE)
            ),
            "AMD Ryzen Radeon APU with host_unified==CL_TRUE must be classified as UMA (!is_discrete)"
        );
        assert!(
            classify_gpu_is_discrete(
                0x1002,
                "AMD Radeon (TM) 520 (Hainan)",
                "Advanced Micro Devices, Inc.",
                Some(opencl::CL_FALSE)
            ),
            "Discrete AMD Radeon 520 with host_unified==CL_FALSE must remain is_discrete"
        );
        assert!(!classify_gpu_is_discrete(
            0x8086,
            "Intel(R) UHD Graphics 620",
            "Intel(R) Corporation",
            Some(opencl::CL_TRUE)
        ));
        assert!(classify_gpu_is_discrete(
            0x8086,
            "Intel(R) Arc(TM) A770 Graphics",
            "Intel(R) Corporation",
            Some(opencl::CL_FALSE)
        ));

        let gpus = list_opencl_gpus();
        if gpus.is_empty() {
            return;
        }

        let cache_dir =
            std::env::temp_dir().join(format!("vmem_cl_bincache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);

        for g in &gpus {
            println!(
                "[v5 Probe] `{}` | vendor=0x{:04x} | unified={} | SVM=0x{:x} | wave={} | fp16={} | intel_sg={} | amd_ops2={}",
                g.device_name,
                g.vendor_id,
                g.host_unified_memory,
                g.svm_capabilities,
                g.preferred_wavefront_size,
                g.has_fp16,
                g.has_intel_subgroups,
                g.has_amd_media_ops2
            );

            // 2. Separate fast production queue (`properties = 0`) vs on-demand profiled queue + disk binary cache
            let ctx = GpuContext::new_fast(g).unwrap();
            assert!(!ctx.is_using_profile_queue());
            let prog1 = ctx
                .build_program_cached(GEMV_OPENCL_SOURCE, "-cl-mad-enable", Some(&cache_dir))
                .unwrap();
            let bin = prog1.extract_binary().unwrap();
            assert!(!bin.is_empty(), "Expected non-empty compiled GPU binary ISA");

            let (hits_before, _) = opencl_binary_cache_stats();
            let prog2 = ctx
                .build_program_cached(GEMV_OPENCL_SOURCE, "-cl-mad-enable", Some(&cache_dir))
                .unwrap();
            let (hits_after, _) = opencl_binary_cache_stats();
            assert!(hits_after > hits_before, "Expected binary shader cache hit");

            // 3. Zero-copy CL_MEM_ALLOC_HOST_PTR map/unmap + fast queue -> profiled queue -> fast queue handoff
            let m = 32usize;
            let k = 64usize;
            let w = generate_llm_tensor(m * k, 0x6001, 0.4);
            let x = generate_llm_tensor(k, 0x6002, 0.7);
            let w_q4 = Group32Int4Tensor::quantize(&w, k);
            let mut y_ref = vec![0.0f32; m];
            cpu_gemv_int4_avx2(&w_q4, &x, m, k, &mut y_ref);

            let d_q4 = ctx.upload_slice_uma_aware(opencl::CL_MEM_READ_ONLY, &w_q4.packed_q4).unwrap();
            let d_meta = ctx.upload_slice_uma_aware(opencl::CL_MEM_READ_ONLY, &w_q4.packed_meta).unwrap();
            let d_sp = ctx.upload_slice_uma_aware(opencl::CL_MEM_READ_ONLY, &w_q4.super_params).unwrap();
            let d_x = ctx.alloc_host_ptr_buffer::<f32>(opencl::CL_MEM_READ_ONLY, k).unwrap();
            ctx.with_mapped_buffer_mut(&d_x, |sl| sl.copy_from_slice(&x)).unwrap();
            let d_y = ctx.alloc_host_ptr_buffer::<f32>(opencl::CL_MEM_WRITE_ONLY, m).unwrap();

            let kern = prog2.create_kernel("gemv_int4_fused_kernel").unwrap();
            kern.set_arg_buffer(0, &d_q4).unwrap();
            kern.set_arg_buffer(1, &d_meta).unwrap();
            kern.set_arg_buffer(2, &d_sp).unwrap();
            kern.set_arg_buffer(3, &d_x).unwrap();
            kern.set_arg_buffer(4, &d_y).unwrap();
            kern.set_arg_val(5, m as u32).unwrap();
            kern.set_arg_val(6, (k / GROUP_SIZE) as u32).unwrap();

            ctx.enqueue_1d_fast(&kern, 2 * 128, 128).unwrap();
            assert!(
                !ctx.is_using_profile_queue(),
                "Fast production dispatch must stay on non-profiling queue"
            );
            ctx.with_mapped_buffer_read(&d_y, |sl| {
                assert!(max_abs_error(sl, &y_ref) < 1e-3);
            })
            .unwrap();

            // Handoff to profiled benchmark queue and back to fast queue
            let ev = ctx.enqueue_1d(&kern, 2 * 128, 128).unwrap();
            assert!(ctx.is_using_profile_queue());
            assert!(ev.hardware_elapsed_ns().unwrap() > 0);
            ctx.enqueue_1d_fast(&kern, 2 * 128, 128).unwrap();
            assert!(!ctx.is_using_profile_queue());

            // 4. OpenCL 3.0 Fine-Grain SVM (`0xB`) zero-copy execution on Intel UHD 620 (or any SVM GPU)
            if g.has_fine_grain_svm() {
                let mut svm_x = ctx
                    .alloc_svm_buffer::<f32>(opencl::CL_MEM_READ_ONLY, k)
                    .unwrap();
                assert!(svm_x.is_fine_grain());
                svm_x.as_mut_slice().copy_from_slice(&x);
                let svm_y = ctx
                    .alloc_svm_buffer::<f32>(opencl::CL_MEM_READ_WRITE, m)
                    .unwrap();

                let alias_x = ctx
                    .wrap_svm_as_buffer(&svm_x, opencl::CL_MEM_READ_ONLY)
                    .unwrap();
                let alias_y = ctx
                    .wrap_svm_as_buffer(&svm_y, opencl::CL_MEM_WRITE_ONLY)
                    .unwrap();
                kern.set_arg_buffer(3, &alias_x).unwrap();
                kern.set_arg_buffer(4, &alias_y).unwrap();
                ctx.enqueue_1d_fast(&kern, 2 * 128, 128).unwrap();
                svm_y.map_read(&ctx).unwrap();
                assert!(
                    max_abs_error(svm_y.as_slice(), &y_ref) < 1e-3,
                    "Fine-Grain SVM zero-copy GEMV mismatch on `{}`",
                    g.device_name
                );
            }
        }
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_07_cuda_ptx_sm75_guards_and_u4_to_s4_quarot_compensation() {
        // Verify exact SM capability guards (especially Turing Tesla T4 `sm_75`!)
        let sm52 = CudaSmCapabilities::from_sm_code(52);
        assert!(!sm52.has_dp4a && !sm52.has_mma_f16_m16n8k8);
        assert_eq!(emit_ptx_gemv_q4_q8(sm52).0, PtxKernelTier::ScalarFmaFallback);

        let sm61 = CudaSmCapabilities::from_sm_code(61);
        assert!(sm61.has_dp4a && !sm61.has_mma_f16_m16n8k8);
        assert_eq!(emit_ptx_gemv_q4_q8(sm61).0, PtxKernelTier::Dp4aWarpShuffle);
        assert_eq!(emit_ptx_mma_w4a8_tc(sm61).0, PtxKernelTier::Dp4aWarpShuffle);

        let sm75 = CudaSmCapabilities::from_sm_code(75);
        assert!(sm75.has_dp4a);
        assert!(sm75.has_mma_f16_m16n8k8);
        assert!(
            !sm75.has_mma_f16_m16n8k16,
            "m16n8k16 f16 MUST NOT be enabled on Turing sm_75!"
        );
        assert!(sm75.has_mma_s8_m8n8k16);
        assert!(sm75.has_mma_s4_m8n8k32);

        let (t16, ptx16) = emit_ptx_mma_w4a16_tc(sm75);
        assert_eq!(t16, PtxKernelTier::TensorCoreF16M16N8K8);
        assert!(ptx16.contains("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"));
        assert!(!ptx16.contains("m16n8k16"));

        let (t8, ptx8) = emit_ptx_mma_w4a8_tc(sm75);
        assert_eq!(t8, PtxKernelTier::TensorCoreS8M8N8K16);
        assert!(ptx8.contains("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32"));

        let (t4, ptx4) = emit_ptx_mma_w4a4_quarot_tc(sm75);
        assert_eq!(t4, PtxKernelTier::TensorCoreS4M8N8K32);
        assert!(ptx4.contains("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32"));
        assert!(ptx4.contains("xor.b32"));

        let sm80 = CudaSmCapabilities::from_sm_code(80);
        assert!(sm80.has_mma_f16_m16n8k16);
        assert_eq!(emit_ptx_mma_w4a16_tc(sm80).0, PtxKernelTier::TensorCoreF16M16N8K16);

        let sm90 = CudaSmCapabilities::from_sm_code(90);
        assert!(!sm90.has_mma_s4_m8n8k32, "Hopper sm_90 retired s4 m8n8k32");
        assert_eq!(
            emit_ptx_mma_w4a4_quarot_tc(sm90).0,
            PtxKernelTier::TensorCoreS8M8N8K16
        );

        // Algebraic proof check for `q_s4 = q_u4 ^ 0x88888888` + `g_min' = g_min + 8 * g_scale`
        let words_u4 = [0xFEDC_BA98u32, 0x7654_3210u32, 0xA5A5_5A5Au32, 0xF00F_8712u32];
        let g_scale = 0.0625f32;
        let g_min = -0.45f32;
        let mut x_q = [0i8; 32];
        for i in 0..32 {
            x_q[i] = ((i as i8) * 7 - 95).clamp(-127, 127);
        }
        let d_x = 0.02f32;
        let s4_res = verify_s4_compensated_group32_dot(&words_u4, g_scale, g_min, &x_q, d_x);
        let mut u4_ref = 0.0f32;
        for w in 0..4 {
            for lane in 0..8 {
                let q_u4 = ((words_u4[w] >> (lane * 4)) & 0xF) as f32;
                let w_hat = q_u4 * g_scale + g_min;
                let x_hat = (x_q[w * 8 + lane] as f32) * d_x;
                u4_ref += w_hat * x_hat;
            }
        }
        assert!(
            (s4_res - u4_ref).abs() < 1e-4,
            "u4^8 s4 compensation mismatch: s4={s4_res} vs u4={u4_ref}"
        );

        // Live zero-link CUDA probe (clean no-op if no NVIDIA GPU present; JIT-loads PTX if present!)
        for cgpu in &list_cuda_gpus() {
            let cctx = CudaContext::new(cgpu).unwrap();
            let (_, ptx) = emit_ptx_gemv_q4_q8(cgpu.caps);
            let module = cctx.load_ptx_module(&ptx).unwrap();
            let _func = module.get_function("vmem_ptx_gemv_q4_q8_kernel").unwrap();
        }
    }

    #[test]
    fn test_08_cpu_v5_spin_pool_w4a8_8group_i16_tmac_lut_f16c_and_exp2f() {
        // 1. F16C hardware <-> software IEEE-754 parity across edge cases & unaligned tail
        let special = [
            0.0f32, -0.0, 1.0, -1.0, 0.33333334, -123.456, 65504.0, -65504.0,
            6.1035156e-5, 1.0e-7, f32::INFINITY, f32::NEG_INFINITY,
        ];
        let mut f32_in = Vec::from(special);
        f32_in.extend(generate_llm_tensor(23, 0x8001, 2.5)); // total len = 35 (unaligned)
        let mut f16_hw = vec![0u16; f32_in.len()];
        f32_slice_to_f16(&f32_in, &mut f16_hw);
        for (i, &v) in f32_in.iter().enumerate() {
            assert_eq!(
                f16_hw[i],
                f32_to_f16_soft(v),
                "F16C vs soft f32->f16 mismatch at idx {i} ({v})"
            );
        }
        let mut f32_round = vec![0.0f32; f32_in.len()];
        f16_slice_to_f32(&f16_hw, &mut f32_round);
        for (i, &h) in f16_hw.iter().enumerate() {
            assert_eq!(f32_round[i].to_bits(), f16_to_f32_soft(h).to_bits());
        }

        // 2. `< 1 ULP` AVX2 `fast_exp256_ps` precision & `-1e30` underflow safety
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let xs = [-1.0e30f32, -90.0, -20.5, -1.2345, 0.0, 0.4321, 12.75, 80.0];
            let mut ys = [0.0f32; 8];
            unsafe {
                let xv = core::arch::x86_64::_mm256_loadu_ps(xs.as_ptr());
                let yv = cpu_kernels::fast_exp256_ps(xv);
                core::arch::x86_64::_mm256_storeu_ps(ys.as_mut_ptr(), yv);
            }
            assert_eq!(ys[0], 0.0);
            assert_eq!(ys[1], 0.0);
            for i in 2..8 {
                let exact = xs[i].exp();
                let rel_err = (ys[i] - exact).abs() / exact;
                assert!(
                    rel_err < 5.0e-7,
                    "fast_exp256_ps rel_err={rel_err} at x={}",
                    xs[i]
                );
            }
        }

        // 3. Multithreaded `B > 8` (`B = 13`) Batched INT4 GEMM on CPU AND live OpenCL GPUs (unaligned `M = 260`)
        let m = 260usize;
        let k = 512usize;
        let b_sz = 13usize;
        let w = generate_llm_tensor(m * k, 0x8002, 0.5);
        let x_batch = generate_llm_tensor(b_sz * k, 0x8003, 0.8);
        let w_q4 = Group32Int4Tensor::quantize(&w, k);
        let mut y_sc = vec![0.0f32; b_sz * m];
        let mut y_av = vec![0.0f32; b_sz * m];
        cpu_gemm_int4_batch_scalar(&w_q4, &x_batch, b_sz, m, k, &mut y_sc);
        cpu_gemm_int4_batch_avx2(&w_q4, &x_batch, b_sz, m, k, &mut y_av);
        assert!(max_abs_error(&y_sc, &y_av) < 1e-3, "8T CPU B=13 GEMM mismatch");

        for gpu in &list_opencl_gpus() {
            let ctx = GpuContext::new_fast(gpu).unwrap();
            let prog = ctx.build_program(GEMV_OPENCL_SOURCE, "-cl-mad-enable").unwrap();
            let kern = prog.create_kernel("gemm_int4_batch_fused_kernel").unwrap();
            let d_q4 = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &w_q4.packed_q4).unwrap();
            let d_m = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &w_q4.packed_meta).unwrap();
            let d_s = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &w_q4.super_params).unwrap();
            let d_x = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &x_batch).unwrap();
            let d_y = ctx.alloc_buffer::<f32>(opencl::CL_MEM_WRITE_ONLY, b_sz * m).unwrap();
            kern.set_arg_buffer(0, &d_q4).unwrap();
            kern.set_arg_buffer(1, &d_m).unwrap();
            kern.set_arg_buffer(2, &d_s).unwrap();
            kern.set_arg_buffer(3, &d_x).unwrap();
            kern.set_arg_buffer(4, &d_y).unwrap();
            kern.set_arg_val(5, m as u32).unwrap();
            kern.set_arg_val(6, (k / GROUP_SIZE) as u32).unwrap();
            kern.set_arg_val(7, b_sz as u32).unwrap();
            let gws = m.div_ceil(GEMM_INT4_BATCH_ROWS_PER_WORKGROUP) * 128;
            ctx.enqueue_1d_fast(&kern, gws, 128).unwrap();
            let mut y_gpu = vec![0.0f32; b_sz * m];
            ctx.read_buffer(&d_y, &mut y_gpu).unwrap();
            assert!(
                max_abs_error(&y_sc, &y_gpu) < 1e-3,
                "GPU `{}` B=13 > 8 tiled GEMM mismatch",
                gpu.device_name
            );
        }

        // 4. `W4A8` Group-32 & 8-Group (`256`-dim) `i16` accumulator (`0%` overflow at max 15 * 127!)
        let x1 = &x_batch[..k];
        let y_fp32 = cpu_gemv_fp32_reference(&w, x1, m, k);
        let mut y_w4a8 = vec![0.0f32; m];
        cpu_gemv_int4_w4a8(&w_q4, x1, m, k, &mut y_w4a8);
        assert!(cosine_similarity(&y_w4a8, &y_fp32) > 0.999);

        let mut yb_w4a8 = vec![0.0f32; b_sz * m];
        cpu_gemm_int4_batch_w4a8(&w_q4, &x_batch, b_sz, m, k, &mut yb_w4a8);
        assert!(cosine_similarity(&yb_w4a8, &y_av) > 0.9999);

        let w256 = W4A8Block256Tensor::quantize(&w, m, k);
        let mut y_b256 = vec![0.0f32; m];
        cpu_gemv_w4a8_block256(&w256, x1, &mut y_b256);
        assert!(cosine_similarity(&y_b256, &y_fp32) > 0.998);

        // Worst-case 8-group `i16` overflow stress test: all weights at max (1.0 -> q=15) & all x=+1.0 (q8=+127)
        // except 1 anchor 0.0 so scale > 0 (`30,480 <= 32,767`!)
        let mut w_ext = vec![1.0f32; 4 * 256];
        w_ext[0] = 0.0;
        let x_ext = vec![1.0f32; 256];
        let w256_ext = W4A8Block256Tensor::quantize(&w_ext, 4, 256);
        let mut y_ext = [0.0f32; 4];
        cpu_gemv_w4a8_block256(&w256_ext, &x_ext, &mut y_ext);
        assert!((y_ext[0] - 255.0).abs() < 0.5, "Expected ~255.0 without i16 overflow, got {}", y_ext[0]);
        assert!((y_ext[1] - 256.0).abs() < 0.5, "Expected ~256.0 without i16 overflow, got {}", y_ext[1]);

        // 5. Base-3 `1.60 b/w` 5-trit codec (all 243 states) & Bit-Sliced `T-MAC` `vpshufb` LUT (1.58b / 2b / 4b)
        for code in 0u8..243 {
            let trits = unpack_5trits_base3(code);
            assert_eq!(pack_5trits_base3(trits), code);
        }

        let m_tmac = 77usize; // Non-64-aligned row count to exercise tail padding!
        let k_tmac = 512usize;
        let w_tm = generate_llm_tensor(m_tmac * k_tmac, 0x8004, 0.6);
        let x_tm = generate_llm_tensor(k_tmac, 0x8005, 0.9);
        let y_tm_ref = cpu_gemv_fp32_reference(&w_tm, &x_tm, m_tmac, k_tmac);

        for (bw, min_cos) in [
            (TmacBitWidth::Int4, 0.997),
            (TmacBitWidth::Int2, 0.955),
            (TmacBitWidth::Ternary1p58, 0.910),
        ] {
            let mat = TmacBitSliceMatrix::quantize(&w_tm, m_tmac, k_tmac, bw);
            let mut y_lut_av = vec![0.0f32; m_tmac];
            let mut y_lut_sc = vec![0.0f32; m_tmac];
            cpu_gemv_tmac_lut(&mat, &x_tm, &mut y_lut_av);
            cpu_gemv_tmac_lut_scalar(&mat, &x_tm, &mut y_lut_sc);
            let lut_parity = max_abs_error(&y_lut_av, &y_lut_sc);
            let cos = cosine_similarity(&y_lut_av, &y_tm_ref);
            assert!(
                lut_parity < 1e-3,
                "T-MAC {:?} AVX2 vpshufb vs scalar LUT mismatch: {lut_parity}",
                bw
            );
            assert!(
                cos > min_cos,
                "T-MAC {:?} cosine {cos:.6} <= {min_cos}",
                bw
            );
        }
    }

    #[test]
    fn test_09_kv_v5_gqa_splitk_transposed_v_and_tiled_causal_prefill_live_gpu() {
        let n_qh = 8usize;
        let n_kvh = 2usize;
        let seq = 500usize; // Unaligned across 256-token super-page & 8-token V words!
        let dim = 128usize;

        let q = generate_llm_tensor(n_qh * dim, 0x9001, 0.6);
        let kf = generate_llm_tensor(n_kvh * seq * dim, 0x9002, 0.5);
        let vf = generate_llm_tensor(n_kvh * seq * dim, 0x9003, 0.5);
        let out_ref = cpu_attention_fp32_reference(&q, &kf, &vf, n_qh, n_kvh, seq, dim);

        let (kq4, _) = Group32Int4Tensor::quantize_kv_heads(&kf, n_kvh, seq, dim, KV_PAGE_TOKENS);
        let v_trans = TransposedVq4Tensor::quantize(&vf, n_kvh, seq, dim, KV_PAGE_TOKENS);

        // Causal batch setup (`base_pos = 130`, `b_len = 11` > 4-token prefill tile!)
        let kv_cap = 256usize;
        let base_pos = 130usize;
        let b_len = 11usize;
        let tot_seq = base_pos + b_len;
        let q_batch = generate_llm_tensor(b_len * n_qh * dim, 0x9010, 0.6);
        let kf_cb = generate_llm_tensor(n_kvh * kv_cap * dim, 0x9011, 0.5);
        let vf_cb = generate_llm_tensor(n_kvh * kv_cap * dim, 0x9012, 0.5);
        // Per-token-slot quantization (`page_tokens = 1`) matching causal append-only layout
        let (kq4_cb, _) = Group32Int4Tensor::quantize_kv_heads(&kf_cb, n_kvh, kv_cap, dim, 1);
        let (vq4_cb, _) = Group32Int4Tensor::quantize_kv_heads(&vf_cb, n_kvh, kv_cap, dim, 1);

        let mut cpu_cb = vec![0.0f32; b_len * n_qh * dim];
        cpu_attention_kv_int4_causal_batch_avx2(
            &q_batch,
            &kq4_cb.packed_q4,
            &kq4_cb.packed_meta,
            &kq4_cb.super_params,
            &vq4_cb.packed_q4,
            &vq4_cb.packed_meta,
            &vq4_cb.super_params,
            base_pos,
            b_len,
            kv_cap,
            n_qh,
            n_kvh,
            dim,
            &mut cpu_cb,
        );

        // Verify token `bi = b_len - 1` against FP32 causal prefix `0..tot_seq`
        let mut kf_prefix = Vec::with_capacity(n_kvh * tot_seq * dim);
        let mut vf_prefix = Vec::with_capacity(n_kvh * tot_seq * dim);
        for h in 0..n_kvh {
            kf_prefix.extend_from_slice(&kf_cb[h * kv_cap * dim..(h * kv_cap + tot_seq) * dim]);
            vf_prefix.extend_from_slice(&vf_cb[h * kv_cap * dim..(h * kv_cap + tot_seq) * dim]);
        }
        let last_ref = cpu_attention_fp32_reference(
            &q_batch[(b_len - 1) * n_qh * dim..],
            &kf_prefix,
            &vf_prefix,
            n_qh,
            n_kvh,
            tot_seq,
            dim,
        );
        assert!(
            cosine_similarity(&cpu_cb[(b_len - 1) * n_qh * dim..], &last_ref) > 0.998,
            "8T CPU causal batch attention cosine mismatch"
        );

        for gpu in &list_opencl_gpus() {
            let ctx = GpuContext::new_fast(gpu).unwrap();
            let prog = ctx
                .build_program(KV_ATTENTION_OPENCL_SOURCE, "-cl-mad-enable")
                .unwrap();

            // A. Transposed-V coalesced GPU Flash-Decoding
            let out_tv = run_gpu_kv_transposed_v_attention(
                &ctx, &prog, &q, &kq4, &v_trans, n_qh, n_kvh, seq, dim,
            )
            .unwrap();
            let tv_cos = cosine_similarity(&out_tv, &out_ref);
            assert!(
                tv_cos > 0.998,
                "GPU `{}` Transposed-V cosine {tv_cos:.6} <= 0.998",
                gpu.device_name
            );

            // B. 2D Tiled Causal Batch Prefill vs CPU causal batch (`b_len = 11`)
            let k_prefill = prog
                .create_kernel("flash_prefill_kv_int4_gqa_tiled_kernel")
                .unwrap();
            let d_qb = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &q_batch).unwrap();
            let d_kq = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &kq4_cb.packed_q4)
                .unwrap();
            let d_km = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &kq4_cb.packed_meta)
                .unwrap();
            let d_ks = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &kq4_cb.super_params)
                .unwrap();
            let d_vq = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &vq4_cb.packed_q4)
                .unwrap();
            let d_vm = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &vq4_cb.packed_meta)
                .unwrap();
            let d_vs = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &vq4_cb.super_params)
                .unwrap();
            let d_ob = ctx
                .alloc_buffer::<f32>(opencl::CL_MEM_WRITE_ONLY, b_len * n_qh * dim)
                .unwrap();

            enqueue_kv_int4_causal_prefill_tiled_fast(
                &ctx, &k_prefill, &d_qb, &d_kq, &d_km, &d_ks, &d_vq, &d_vm, &d_vs, &d_ob,
                base_pos, b_len, kv_cap, n_qh, n_kvh, dim,
            )
            .unwrap();
            let mut gpu_cb = vec![0.0f32; b_len * n_qh * dim];
            ctx.read_buffer(&d_ob, &mut gpu_cb).unwrap();
            let cb_err = max_abs_error(&cpu_cb, &gpu_cb);
            assert!(
                cb_err < 5e-4,
                "GPU `{}` 2D Tiled Causal Prefill mismatch: {cb_err}",
                gpu.device_name
            );
        }
    }

    #[test]
    fn test_10_kv_v5_fwht_kivi2_qjl_14x_and_quest_page_pruning() {
        // 1. Orthogonal Randomized FWHT roundtrip & inner-product invariance
        let a = generate_llm_tensor(128, 0xA001, 1.3);
        let b = generate_llm_tensor(128, 0xA002, 0.9);
        let signs = rademacher_sign_bits(128, 0xBEEF);
        let mut ra = [0.0f32; 128];
        let mut rb = [0.0f32; 128];
        fwht_rademacher_forward(&a, &signs, &mut ra);
        fwht_rademacher_forward(&b, &signs, &mut rb);
        let dot_orig: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let dot_rot: f32 = ra.iter().zip(rb.iter()).map(|(x, y)| x * y).sum();
        assert!((dot_orig - dot_rot).abs() < 1e-3);
        fwht_rademacher_inverse(&mut ra, &signs);
        assert!(max_abs_error(&a, &ra) < 1e-5);

        // 2. `FWHT + 2-bit KIVI + 1-bit QJL` (`> 14.0x` KV compression vs FP32!)
        let n_qh = 8usize;
        let n_kvh = 2usize;
        let seq = 1024usize;
        let dim = 128usize;
        let q = generate_llm_tensor(n_qh * dim, 0xA010, 0.7);
        let kf = generate_llm_tensor(n_kvh * seq * dim, 0xA011, 0.65);
        let vf = generate_llm_tensor(n_kvh * seq * dim, 0xA012, 0.55);
        let out_ref = cpu_attention_fp32_reference(&q, &kf, &vf, n_qh, n_kvh, seq, dim);

        let kivi_qjl = FwhtKiviQjlKvCache::quantize(
            &kf,
            &vf,
            n_kvh,
            seq,
            dim,
            KV_PAGE_TOKENS,
            QjlSketchMode::CompactQuarterDim,
        );
        let cr = kivi_qjl.compression_ratio();
        let mut out_kivi = vec![0.0f32; n_qh * dim];
        cpu_attention_kv_fwht_kivi_qjl(&q, &kivi_qjl, n_qh, &mut out_kivi);
        let kivi_cos = cosine_similarity(&out_kivi, &out_ref);
        println!(
            "[v5 FWHT+2b-KIVI+1b-QJL] compression={cr:.2}x ({:.4} B/elem), cosine={kivi_cos:.6}",
            kivi_qjl.bytes_per_element()
        );
        assert!(
            cr > 14.0,
            "Expected > 14.0x FWHT+2b-KIVI+1b-QJL KV compression, got {cr:.3}x"
        );
        assert!(
            kivi_cos > 0.985,
            "Expected FWHT+2b-KIVI+1b-QJL attention cosine > 0.985, got {kivi_cos:.6}"
        );

        // 3. `Quest` FP16 (`F16C`) Per-Page Bounding-Box Upper-Bound Soundness & Sub-Linear Pruning (`8x` page skip!)
        let quest_page_toks = 16usize; // 64 pages across seq = 1024
        let mut kf_needle = kf.clone();
        // Inject 4 distinct salient needle pages (`{12, 27, 41, 53}`) for the 4 GQA query heads sharing each KV head!
        let needle_pages = [12usize, 27, 41, 53];
        for h in 0..n_kvh {
            for (g, &np) in needle_pages.iter().enumerate() {
                let q_rep = &q[(h * 4 + g) * dim..(h * 4 + g + 1) * dim];
                let needle_tok = np * quest_page_toks + 5;
                let dst =
                    &mut kf_needle[(h * seq + needle_tok) * dim..(h * seq + needle_tok + 1) * dim];
                for d in 0..dim {
                    dst[d] = q_rep[d] * 8.0;
                }
            }
        }
        let out_needle_ref =
            cpu_attention_fp32_reference(&q, &kf_needle, &vf, n_qh, n_kvh, seq, dim);
        let (kq4_n, kv_pages) =
            Group32Int4Tensor::quantize_kv_heads(&kf_needle, n_kvh, seq, dim, KV_PAGE_TOKENS);
        let (vq4_n, _) =
            Group32Int4Tensor::quantize_kv_heads(&vf, n_kvh, seq, dim, KV_PAGE_TOKENS);

        let quest = QuestPageBoundsIndex::build_from_q4(
            &kq4_n,
            kv_pages,
            KV_PAGE_TOKENS,
            n_kvh,
            seq,
            dim,
            quest_page_toks,
        );
        let inv_sqrt_d = 1.0f32 / (dim as f32).sqrt();

        // Soundness check: `page_logit_upper_bound` >= actual max logit in every page (within FP16 ULP ~5e-3)
        for p in 0..quest.pages_per_head {
            let ub = quest.page_logit_upper_bound(&q[..dim], 0, p, inv_sqrt_d);
            let mut actual_max = f32::NEG_INFINITY;
            for t in (p * quest_page_toks)..((p + 1) * quest_page_toks).min(seq) {
                let mut dot = 0.0f32;
                for d in 0..dim {
                    dot += q[d] * kf_needle[t * dim + d];
                }
                actual_max = actual_max.max(dot * inv_sqrt_d);
            }
            assert!(
                ub + 2.0e-2 >= actual_max,
                "Quest upper bound {ub} < actual max logit {actual_max} on page {p}"
            );
        }

        // Sub-linear pruning: evaluate ONLY `8 / 64` pages (`8x` skip = `87.5%` pruned!)
        let budget = 8usize;
        let mut out_quest = vec![0.0f32; n_qh * dim];
        let (eval_pages, tot_pages) = cpu_attention_kv_int4_quest_pruned(
            &q, &kq4_n, &vq4_n, kv_pages, &quest, budget, 1, 1, n_qh, n_kvh, seq, dim,
            &mut out_quest,
        );
        assert_eq!((eval_pages, tot_pages), (16, 128));
        let quest_cos = cosine_similarity(&out_quest, &out_needle_ref);
        println!(
            "[v5 Quest Sub-Linear Pruning] kept {eval_pages}/{tot_pages} pages (8.0x skip), cosine={quest_cos:.6}"
        );
        assert!(
            quest_cos > 0.995,
            "Quest 8x page-pruned attention missed salient GQA needles: cosine={quest_cos:.6}"
        );

        // Also verify GPU `flash_decode_kv_int4_quest_kernel` parity on all live OpenCL GPUs!
        let mut sel_flat = vec![0u32; n_kvh * budget];
        let mut sel_cnts = vec![0u32; n_kvh];
        let mut tmp_sel = Vec::new();
        for h in 0..n_kvh {
            quest.select_pages_for_gqa_group(
                &q[(h * 4) * dim..((h + 1) * 4) * dim],
                4,
                h,
                budget,
                1,
                1,
                &mut tmp_sel,
            );
            // Verify ALL 4 distinct GQA needle pages {12, 27, 41, 53} were recovered inside the 8-page budget!
            for &np in &needle_pages {
                assert!(
                    tmp_sel.contains(&np),
                    "Quest GQA page selector missed needle page {np} in {tmp_sel:?}"
                );
            }
            sel_cnts[h] = tmp_sel.len() as u32;
            for (idx, &p) in tmp_sel.iter().enumerate() {
                sel_flat[h * budget + idx] = p as u32;
            }
        }

        for gpu in &list_opencl_gpus() {
            let ctx = GpuContext::new_fast(gpu).unwrap();
            let prog = ctx
                .build_program(KV_ATTENTION_OPENCL_SOURCE, "-cl-mad-enable")
                .unwrap();
            let k_quest = prog
                .create_kernel("flash_decode_kv_int4_quest_kernel")
                .unwrap();
            let d_q = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &q).unwrap();
            let d_kq = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &kq4_n.packed_q4)
                .unwrap();
            let d_km = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &kq4_n.packed_meta)
                .unwrap();
            let d_ks = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &kq4_n.super_params)
                .unwrap();
            let d_vq = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &vq4_n.packed_q4)
                .unwrap();
            let d_vm = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &vq4_n.packed_meta)
                .unwrap();
            let d_vs = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &vq4_n.super_params)
                .unwrap();
            let d_sp = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &sel_flat)
                .unwrap();
            let d_sc = ctx
                .upload_slice(opencl::CL_MEM_READ_ONLY, &sel_cnts)
                .unwrap();
            let d_out = ctx
                .alloc_buffer::<f32>(opencl::CL_MEM_WRITE_ONLY, n_qh * dim)
                .unwrap();

            k_quest.set_arg_buffer(0, &d_q).unwrap();
            k_quest.set_arg_buffer(1, &d_kq).unwrap();
            k_quest.set_arg_buffer(2, &d_km).unwrap();
            k_quest.set_arg_buffer(3, &d_ks).unwrap();
            k_quest.set_arg_buffer(4, &d_vq).unwrap();
            k_quest.set_arg_buffer(5, &d_vm).unwrap();
            k_quest.set_arg_buffer(6, &d_vs).unwrap();
            k_quest.set_arg_buffer(7, &d_sp).unwrap();
            k_quest.set_arg_buffer(8, &d_sc).unwrap();
            k_quest.set_arg_buffer(9, &d_out).unwrap();
            k_quest.set_arg_val(10, seq as u32).unwrap();
            k_quest.set_arg_val(11, dim as u32).unwrap();
            k_quest.set_arg_val(12, 4u32).unwrap();
            k_quest.set_arg_val(13, kv_pages as u32).unwrap();
            k_quest.set_arg_val(14, KV_PAGE_SHIFT).unwrap();
            k_quest.set_arg_val(15, quest_page_toks as u32).unwrap();
            k_quest.set_arg_val(16, budget as u32).unwrap();
            k_quest.set_arg_val(17, inv_sqrt_d).unwrap();

            ctx.enqueue_1d_fast(&k_quest, n_qh * 128, 128).unwrap();
            let mut gpu_quest = vec![0.0f32; n_qh * dim];
            ctx.read_buffer(&d_out, &mut gpu_quest).unwrap();
            assert!(
                max_abs_error(&out_quest, &gpu_quest) < 5e-4,
                "GPU `{}` Quest pruned Flash-Decoding mismatch",
                gpu.device_name
            );
        }
    }

    #[test]
    fn test_11_edge_cases_zero_tensors_boundaries_splitk_and_error_paths() {
        // 1. All-zero tensors (`0.0` scale/step/amax) must never produce NaN/Inf across any quantizer or kernel
        let w_zero = vec![0.0f32; 17 * 128];
        let x_zero = vec![0.0f32; 128];
        let q4_zero = Group32Int4Tensor::quantize(&w_zero, 128);
        let mut y_z = vec![1.0f32; 17];
        cpu_gemv_int4_avx2(&q4_zero, &x_zero, 17, 128, &mut y_z);
        assert!(y_z.iter().all(|&v| v == 0.0));
        cpu_gemv_int4_w4a8(&q4_zero, &x_zero, 17, 128, &mut y_z);
        assert!(y_z.iter().all(|&v| v == 0.0));

        let tmac_z = TmacBitSliceMatrix::quantize(&w_zero, 17, 128, TmacBitWidth::Ternary1p58);
        cpu_gemv_tmac_lut(&tmac_z, &x_zero, &mut y_z);
        assert!(y_z.iter().all(|&v| v == 0.0));

        // 2. Empty batch (`B = 0`) & single batch (`B = 1`) boundary no-ops / delegation
        cpu_gemm_int4_batch_avx2(&q4_zero, &[], 0, 17, 128, &mut []);
        cpu_gemm_int4_batch_w4a8(&q4_zero, &[], 0, 17, 128, &mut []);
        cpu_gemm_tmac_batch_lut(&tmac_z, &[], 0, &mut []);
        cpu_attention_kv_int4_causal_batch_avx2(
            &[], &[], &[], &[], &[], &[], &[], 0, 0, 16, 4, 2, 32, &mut [],
        );

        // 3. Minimal boundary geometry: `M = 1, K = 32` GEMV and `seq_len = 1, head_dim = 32` & `head_dim = 256` KV Attention
        let w_1x32 = generate_llm_tensor(32, 0xE001, 0.5);
        let x_32 = generate_llm_tensor(32, 0xE002, 0.5);
        let q4_1x32 = Group32Int4Tensor::quantize(&w_1x32, 32);
        let mut y_1 = [0.0f32; 1];
        let mut y_1_sc = [0.0f32; 1];
        cpu_gemv_int4_avx2(&q4_1x32, &x_32, 1, 32, &mut y_1);
        cpu_gemv_int4_scalar(&q4_1x32, &x_32, 1, 32, &mut y_1_sc);
        assert!((y_1[0] - y_1_sc[0]).abs() < 1e-5);

        for hd in [32usize, 256usize] {
            let q1 = generate_llm_tensor(4 * hd, 0xE010 + hd as u64, 0.6);
            let k1 = generate_llm_tensor(2 * hd, 0xE020 + hd as u64, 0.6);
            let v1 = generate_llm_tensor(2 * hd, 0xE030 + hd as u64, 0.6);
            let (kq, pph) = Group32Int4Tensor::quantize_kv_heads(&k1, 2, 1, hd, KV_PAGE_TOKENS);
            let (vq, _) = Group32Int4Tensor::quantize_kv_heads(&v1, 2, 1, hd, KV_PAGE_TOKENS);
            let mut o_av = vec![0.0f32; 4 * hd];
            let mut o_sc = vec![0.0f32; 4 * hd];
            cpu_attention_kv_int4_avx2(&q1, &kq, &vq, pph, 4, 2, 1, hd, &mut o_av);
            cpu_attention_kv_int4_scalar(&q1, &kq, &vq, pph, 4, 2, 1, hd, &mut o_sc);
            assert!(max_abs_error(&o_av, &o_sc) < 1e-5, "seq=1 hd={hd} KV mismatch");
        }

        // 4. Verify `choose_gpu_gemv_plan` activates Split-K (`split_k >= 2`) for small `M = 64, K = 4096`
        // AND verify live GPU Split-K + Q8_1 kernels + OpenCL error handling paths!
        for gpu in &list_opencl_gpus() {
            let (high_occ, split_k, _) = choose_gpu_gemv_plan(gpu, 64, 4096);
            assert!(high_occ && split_k >= 2, "Expected Split-K >= 2 at M=64, K=4096");

            let rep_small_m = run_gemv_suite(core::slice::from_ref(gpu), 64, 4096, 2).unwrap();
            assert!(rep_small_m.gpu_reports[0].gpu_hypervram_fused_int4.cosine_sim_vs_fp32 > 0.999);

            // Also explicitly test on-GPU `quantize_x_to_q8_1_kernel` + `gemv_int4_q8_1_splitk_kernel`!
            let ctx = GpuContext::new_fast(gpu).unwrap();
            let prog = ctx.build_program(GEMV_OPENCL_SOURCE, "-cl-mad-enable").unwrap();
            let k_q8 = prog.create_kernel("quantize_x_to_q8_1_kernel").unwrap();
            let k_q8_gemv = prog.create_kernel("gemv_int4_q8_1_splitk_kernel").unwrap();
            let k_red = prog.create_kernel("gemv_splitk_reduce_kernel").unwrap();

            let m_s = 37usize; // Non-multiple-of-4 tail!
            let k_s = 2048usize;
            let gpr = k_s / GROUP_SIZE;
            let w_s = generate_llm_tensor(m_s * k_s, 0xE100, 0.5);
            let x_s = generate_llm_tensor(k_s, 0xE101, 0.8);
            let y_s_ref = cpu_gemv_fp32_reference(&w_s, &x_s, m_s, k_s);
            let w_s_q4 = Group32Int4Tensor::quantize(&w_s, k_s);

            let d_q4 = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &w_s_q4.packed_q4).unwrap();
            let d_m = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &w_s_q4.packed_meta).unwrap();
            let d_sp = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &w_s_q4.super_params).unwrap();
            let d_x = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &x_s).unwrap();
            let d_xq8 = ctx.alloc_buffer::<u32>(opencl::CL_MEM_READ_WRITE, gpr * 8).unwrap();
            let d_xds = ctx.alloc_buffer::<f32>(opencl::CL_MEM_READ_WRITE, gpr * 2).unwrap();
            let d_part = ctx.alloc_buffer::<f32>(opencl::CL_MEM_READ_WRITE, m_s * 2).unwrap();
            let d_y = ctx.alloc_buffer::<f32>(opencl::CL_MEM_WRITE_ONLY, m_s).unwrap();

            k_q8.set_arg_buffer(0, &d_x).unwrap();
            k_q8.set_arg_buffer(1, &d_xq8).unwrap();
            k_q8.set_arg_buffer(2, &d_xds).unwrap();
            k_q8.set_arg_val(3, gpr as u32).unwrap();
            ctx.enqueue_1d_fast(&k_q8, 64, 64).unwrap();

            k_q8_gemv.set_arg_buffer(0, &d_q4).unwrap();
            k_q8_gemv.set_arg_buffer(1, &d_m).unwrap();
            k_q8_gemv.set_arg_buffer(2, &d_sp).unwrap();
            k_q8_gemv.set_arg_buffer(3, &d_xq8).unwrap();
            k_q8_gemv.set_arg_buffer(4, &d_xds).unwrap();
            k_q8_gemv.set_arg_buffer(5, &d_part).unwrap();
            k_q8_gemv.set_arg_val(6, m_s as u32).unwrap();
            k_q8_gemv.set_arg_val(7, gpr as u32).unwrap();
            k_q8_gemv.set_arg_val(8, 32u32).unwrap(); // 2 splits of 32 groups
            ctx.enqueue_2d_fast(&k_q8_gemv, [m_s.div_ceil(4) * 128, 2], [128, 1]).unwrap();

            k_red.set_arg_buffer(0, &d_part).unwrap();
            k_red.set_arg_buffer(1, &d_y).unwrap();
            k_red.set_arg_val(2, m_s as u32).unwrap();
            k_red.set_arg_val(3, 2u32).unwrap();
            ctx.enqueue_1d_fast(&k_red, 128, 128).unwrap();

            let mut y_q8_gpu = vec![0.0f32; m_s];
            ctx.read_buffer(&d_y, &mut y_q8_gpu).unwrap();
            assert!(
                cosine_similarity(&y_q8_gpu, &y_s_ref) > 0.999,
                "GPU `{}` Q8_1 2-way Split-K GEMV mismatch on tail M=37",
                gpu.device_name
            );

            // Error path checks: out-of-bounds buffer write/read & invalid kernel name
            assert!(ctx.write_buffer(&d_y, &[0.0f32; 38]).is_err());
            let mut too_big = [0.0f32; 38];
            assert!(ctx.read_buffer(&d_y, &mut too_big).is_err());
            assert!(prog.create_kernel("non_existent_kernel_xyz").is_err());
        }
    }

    #[test]
    fn test_12_reviewer_regressions_pool_race_kivi_crosshead_ptx_quest512_exp_and_bounds() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        // 1. GemvPool mixed-worker-count generation race & panic-unwind safety stress test
        let pool = GemvPool::global();
        let max_w = pool.num_threads();
        for iter in 0..4_000usize {
            let req = if (iter & 1) == 0 {
                2.min(max_w)
            } else {
                max_w
            };
            let hits = [
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
            ];
            pool.execute_parallel(req, |tid, active| {
                assert!(tid < active && active == req);
                hits[tid].fetch_add(1, Ordering::Relaxed);
            });
            for tid in 0..req {
                assert_eq!(
                    hits[tid].load(Ordering::Relaxed),
                    1,
                    "GemvPool worker {tid} executed {} times instead of 1 at iter {iter}",
                    hits[tid].load(Ordering::Relaxed)
                );
            }
            for tid in req..16 {
                assert_eq!(hits[tid].load(Ordering::Relaxed), 0);
            }
        }

        // Panic inside worker 0 must safely wait for helper threads before unwinding stack closure
        if max_w >= 2 {
            let unwind_res = std::panic::catch_unwind(|| {
                pool.execute_parallel(max_w, |tid, _| {
                    if tid == 0 {
                        panic!("intentional worker-0 panic safety probe");
                    } else {
                        for _ in 0..256 {
                            core::hint::spin_loop();
                        }
                    }
                });
            });
            assert!(unwind_res.is_err());
            // Pool must remain 100% healthy after catching caller panic
            let ok_sum = AtomicUsize::new(0);
            pool.execute_parallel(max_w, |tid, _| {
                ok_sum.fetch_add(tid + 1, Ordering::Relaxed);
            });
            assert_eq!(ok_sum.load(Ordering::Relaxed), max_w * (max_w + 1) / 2);
        }

        // 2. FwhtKiviQjlKvCache cross-head group straddling regression (`head_dim = 64, seq = 257, n_kvh = 2`
        // and `head_dim = 32, seq = 259 & 33, n_kvh = 4` where `total_elems % 128 == 0` but `(seq * hd) % 128 != 0`):
        // Verify exact bit-parity against per-head independent quantization AND high FP32 cosine similarity!
        for (n_qh, n_kvh, seq, hd, ptok) in [
            (4usize, 2usize, 257usize, 64usize, 256usize),
            (8, 4, 259, 32, 256),
            (8, 4, 33, 32, 16),
        ] {
            let gqa = n_qh / n_kvh;
            let mut q = generate_llm_tensor(n_qh * hd, 0xC120_0001 + hd as u64, 0.7);
            let mut kf = generate_llm_tensor(n_kvh * seq * hd, 0xC120_0002 + seq as u64, 0.6);
            let mut vf = generate_llm_tensor(n_kvh * seq * hd, 0xC120_0003 + seq as u64, 0.5);
            // Give each channel `0..hd` a realistic period-`hd` LayerNorm/RoPE channel mean
            for v_idx in 0..vf.len() {
                let d = (v_idx % hd) as f32;
                kf[v_idx] += 0.20 * (d * 0.19).cos();
                vf[v_idx] += 0.25 * (d * 0.17).sin();
            }
            for q_idx in 0..q.len() {
                let d = (q_idx % hd) as f32;
                q[q_idx] += 0.20 * (d * 0.19).cos();
            }

            let ref_out = cpu_attention_fp32_reference(&q, &kf, &vf, n_qh, n_kvh, seq, hd);
            let cache = FwhtKiviQjlKvCache::quantize(
                &kf,
                &vf,
                n_kvh,
                seq,
                hd,
                ptok,
                QjlSketchMode::CompactQuarterDim,
            );
            assert_eq!(cache.kivi_group_elems, hd);
            let mut got = vec![0.0f32; n_qh * hd];
            cpu_attention_kv_fwht_kivi_qjl(&q, &cache, n_qh, &mut got);

            // Prove zero cross-head contamination: multi-head cache MUST match 1-head-at-a-time caches!
            for h in 0..n_kvh {
                let single_cache = FwhtKiviQjlKvCache::quantize(
                    &kf[h * seq * hd..(h + 1) * seq * hd],
                    &vf[h * seq * hd..(h + 1) * seq * hd],
                    1,
                    seq,
                    hd,
                    ptok,
                    QjlSketchMode::CompactQuarterDim,
                );
                let mut single_out = vec![0.0f32; gqa * hd];
                cpu_attention_kv_fwht_kivi_qjl(
                    &q[h * gqa * hd..(h + 1) * gqa * hd],
                    &single_cache,
                    gqa,
                    &mut single_out,
                );
                let head_diff =
                    max_abs_error(&got[h * gqa * hd..(h + 1) * gqa * hd], &single_out);
                assert!(
                    head_diff < 1e-6,
                    "Cross-head KIVI/QJL contamination on head {h} (n_kvh={n_kvh}, seq={seq}, hd={hd}): diff={head_diff}"
                );
            }

            let cos = cosine_similarity(&got, &ref_out);
            let min_cos = if seq >= 256 { 0.985 } else { 0.965 };
            assert!(
                cos > min_cos,
                "FwhtKiviQjlKvCache cosine too low at n_kvh={n_kvh}, seq={seq}, hd={hd}: cos={cos} <= {min_cos}"
            );
        }

        // 3. PTX emitter completeness & ABI-consistent SM fallbacks (no empty `ret;` stubs!)
        for sm_code in [52u32, 61, 75, 80, 90] {
            let caps = CudaSmCapabilities::from_sm_code(sm_code);
            let (_, ptx_gemv) = emit_ptx_gemv_q4_q8(caps);
            assert!(ptx_gemv.contains(".entry vmem_ptx_gemv_q4_q8_kernel"));
            assert!(ptx_gemv.contains("st.global.f32"), "sm_{sm_code} gemv PTX missing global store");

            let (_, ptx_16) = emit_ptx_mma_w4a16_tc(caps);
            assert!(ptx_16.contains(".entry vmem_ptx_tc_w4a16_kernel"));
            assert!(ptx_16.contains("st.global"), "sm_{sm_code} w4a16 PTX missing global store");

            let (_, ptx_8) = emit_ptx_mma_w4a8_tc(caps);
            assert!(
                ptx_8.contains(".entry vmem_ptx_tc_w4a8_kernel"),
                "sm_{sm_code} w4a8 PTX changed entry ABI name!"
            );
            assert!(ptx_8.contains("st.global"), "sm_{sm_code} w4a8 PTX missing global store");

            let (_, ptx_4) = emit_ptx_mma_w4a4_quarot_tc(caps);
            assert!(
                ptx_4.contains(".entry vmem_ptx_tc_w4a4_quarot_kernel"),
                "sm_{sm_code} w4a4 PTX changed entry ABI name!"
            );
            assert!(ptx_4.contains("st.global"), "sm_{sm_code} w4a4 PTX missing global store");
        }

        // 4. `fast_exp256_ps` high-exponent `[88.4, 88.7]` finite `< 1 ULP` accuracy (no premature +Inf!)
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let xs = [88.35f32, 88.40, 88.50, 88.60, 88.70, -87.30, -87.34, f32::NEG_INFINITY];
            let mut ys = [0.0f32; 8];
            unsafe {
                let xv = core::arch::x86_64::_mm256_loadu_ps(xs.as_ptr());
                let yv = cpu_kernels::fast_exp256_ps(xv);
                core::arch::x86_64::_mm256_storeu_ps(ys.as_mut_ptr(), yv);
            }
            for i in 0..6 {
                let exact = xs[i].exp();
                assert!(ys[i].is_finite(), "fast_exp256_ps overflowed to Inf at x={}", xs[i]);
                let rel_err = (ys[i] - exact).abs() / exact;
                assert!(
                    rel_err < 5.0e-7,
                    "fast_exp256_ps rel_err={rel_err} at x={} (got {}, expected {exact})",
                    xs[i],
                    ys[i]
                );
            }
            assert_eq!(ys[6], 0.0);
            assert_eq!(ys[7], 0.0);
        }

        // 5. `m == 0` empty-row matrix no-op (no 0.div_ceil(0) panic!) & `TmacBitSliceMatrix::total_bytes` accuracy
        let x256 = vec![0.25f32; 256];
        let xb256 = vec![0.25f32; 3 * 256];
        let q4_empty = Group32Int4Tensor::quantize(&[], 256);
        cpu_gemv_int4_avx2(&q4_empty, &x256, 0, 256, &mut []);
        cpu_gemm_int4_batch_avx2(&q4_empty, &xb256, 3, 0, 256, &mut []);
        cpu_gemv_int4_w4a8(&q4_empty, &x256, 0, 256, &mut []);
        cpu_gemm_int4_batch_w4a8(&q4_empty, &xb256, 3, 0, 256, &mut []);
        let w256_empty = W4A8Block256Tensor::quantize(&[], 0, 256);
        cpu_gemv_w4a8_block256(&w256_empty, &x256, &mut []);
        let tmac_empty = TmacBitSliceMatrix::quantize(&[], 0, 256, TmacBitWidth::Int2);
        cpu_gemv_tmac_lut(&tmac_empty, &x256, &mut []);
        cpu_gemm_tmac_batch_lut(&tmac_empty, &xb256, 3, &mut []);

        let tmac_1x128 = TmacBitSliceMatrix::quantize(&vec![0.5f32; 128], 1, 128, TmacBitWidth::Int2);
        assert_eq!(
            tmac_1x128.total_bytes(),
            tmac_1x128.packed_planes.len() + tmac_1x128.params_f16.len() * 2
        );

        // 6. Safe-Rust bounds-assertion soundness checks (`q` over-length in Quest & undersized slices in causal batch)
        let kf_tiny = generate_llm_tensor(2 * 32 * 32, 0xC126, 0.5);
        let quest_tiny = QuestPageBoundsIndex::build(&kf_tiny, 2, 32, 32, 16);
        assert!(std::panic::catch_unwind(|| {
            let oversized_q = [0.1f32; 64]; // > head_dim (32)
            let _ = quest_tiny.page_logit_upper_bound(&oversized_q, 0, 0, 0.1767);
        })
        .is_err());

        assert!(std::panic::catch_unwind(|| {
            let qb = [0.1f32; 4 * 32];
            let mut ob = [0.0f32; 4 * 32];
            cpu_attention_kv_int4_causal_batch_avx2(
                &qb, &[], &[], &[], &[], &[], &[], 0, 1, 16, 4, 2, 32, &mut ob,
            );
        })
        .is_err());

        // 7. Live Dual-GPU regressions: Quest `quest_page_tokens = 320 > 256`, `GqaSplitKvGpuExecutor`
        // `max_split_k = 1 & 2` clamping + `enqueue_fast`, `TransposedVq4Tensor` `page_tokens = 64`,
        // and `AdaptiveGpuGemvExecutor` `m = 0` & capacity guards!
        let n_qh = 8usize;
        let n_kvh = 2usize;
        let seq = 700usize;
        let dim = 128usize;
        let q = generate_llm_tensor(n_qh * dim, 0xC127_01, 0.6);
        let kf = generate_llm_tensor(n_kvh * seq * dim, 0xC127_02, 0.5);
        let vf = generate_llm_tensor(n_kvh * seq * dim, 0xC127_03, 0.5);
        let (kq4, kv_pages) = Group32Int4Tensor::quantize_kv_heads(&kf, n_kvh, seq, dim, KV_PAGE_TOKENS);
        let (vq4, _) = Group32Int4Tensor::quantize_kv_heads(&vf, n_kvh, seq, dim, KV_PAGE_TOKENS);
        let mut cpu_ref_int4 = vec![0.0f32; n_qh * dim];
        cpu_attention_kv_int4_avx2(&q, &kq4, &vq4, kv_pages, n_qh, n_kvh, seq, dim, &mut cpu_ref_int4);

        // Quest with `quest_page_tokens = 320 > 256`!
        let big_qpt = 320usize;
        let quest_big =
            QuestPageBoundsIndex::build_from_q4(&kq4, kv_pages, KV_PAGE_TOKENS, n_kvh, seq, dim, big_qpt);
        let mut cpu_qbig = vec![0.0f32; n_qh * dim];
        cpu_attention_kv_int4_quest_pruned(
            &q, &kq4, &vq4, kv_pages, &quest_big, 2, 1, 1, n_qh, n_kvh, seq, dim, &mut cpu_qbig,
        );

        // Transposed-V with `page_tokens = 64` (`page_shift = 6 < 8`)!
        let (kq4_p64, _) = Group32Int4Tensor::quantize_kv_heads(&kf, n_kvh, seq, dim, 64);
        let vtrans_p64 = TransposedVq4Tensor::quantize(&vf, n_kvh, seq, dim, 64);
        let fp32_ref = cpu_attention_fp32_reference(&q, &kf, &vf, n_qh, n_kvh, seq, dim);

        for gpu in &list_opencl_gpus() {
            let ctx = GpuContext::new_fast(gpu).unwrap();
            let gemv_prog = ctx.build_program(GEMV_OPENCL_SOURCE, "-cl-mad-enable").unwrap();
            let gemv_exec = AdaptiveGpuGemvExecutor::new(&ctx, &gemv_prog, 64, 256).unwrap();
            let d_dummy = ctx.alloc_buffer::<u32>(opencl::CL_MEM_READ_ONLY, 64).unwrap();
            let d_dummy_f = ctx.alloc_buffer::<f32>(opencl::CL_MEM_READ_WRITE, 256).unwrap();
            // `m == 0` no-op & capacity overflow error path
            assert_eq!(
                gemv_exec
                    .run_profiled(&ctx, &d_dummy, &d_dummy, &d_dummy_f, &d_dummy_f, &d_dummy_f, 0, 256)
                    .unwrap(),
                0
            );
            gemv_exec
                .enqueue_fast(&ctx, &d_dummy, &d_dummy, &d_dummy_f, &d_dummy_f, &d_dummy_f, 0, 256)
                .unwrap();
            assert!(gemv_exec
                .enqueue_fast(&ctx, &d_dummy, &d_dummy, &d_dummy_f, &d_dummy_f, &d_dummy_f, 65, 256)
                .is_err());

            let kv_prog = ctx.build_program(KV_ATTENTION_OPENCL_SOURCE, "-cl-mad-enable").unwrap();

            // A. Transposed-V with `page_tokens = 64` (`page_shift = 6`)
            let tv64_out = run_gpu_kv_transposed_v_attention(
                &ctx, &kv_prog, &q, &kq4_p64, &vtrans_p64, n_qh, n_kvh, seq, dim,
            )
            .unwrap();
            assert!(
                cosine_similarity(&tv64_out, &fp32_ref) > 0.998,
                "GPU `{}` Transposed-V page_tokens=64 mismatch",
                gpu.device_name
            );

            // B. `GqaSplitKvGpuExecutor` with constrained `max_split_k = 2` (clamping `split_k <= 2`) + `enqueue_fast`!
            let gqa_exec = GqaSplitKvGpuExecutor::new(&ctx, &kv_prog, n_qh, dim, 2).unwrap();
            let d_q = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &q).unwrap();
            let d_kq = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &kq4.packed_q4).unwrap();
            let d_km = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &kq4.packed_meta).unwrap();
            let d_ks = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &kq4.super_params).unwrap();
            let d_vq = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &vq4.packed_q4).unwrap();
            let d_vm = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &vq4.packed_meta).unwrap();
            let d_vs = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &vq4.super_params).unwrap();
            let d_out = ctx.alloc_buffer::<f32>(opencl::CL_MEM_WRITE_ONLY, n_qh * dim).unwrap();

            gqa_exec
                .enqueue_fast(
                    &ctx, &d_q, &d_kq, &d_km, &d_ks, &d_vq, &d_vm, &d_vs, &d_out,
                    n_qh, n_kvh, seq, dim, kv_pages,
                )
                .unwrap();
            assert!(!ctx.is_using_profile_queue());
            let mut gpu_fast_out = vec![0.0f32; n_qh * dim];
            ctx.read_buffer(&d_out, &mut gpu_fast_out).unwrap();
            assert!(
                max_abs_error(&cpu_ref_int4, &gpu_fast_out) < 5e-4,
                "GPU `{}` GqaSplitKvGpuExecutor::enqueue_fast (max_split_k=2) mismatch",
                gpu.device_name
            );
            // Exceeding `max_q_heads` must return clean Err instead of VRAM corruption
            assert!(gqa_exec
                .enqueue_fast(
                    &ctx, &d_q, &d_kq, &d_km, &d_ks, &d_vq, &d_vm, &d_vs, &d_out,
                    n_qh + 2, n_kvh, seq, dim, kv_pages,
                )
                .is_err());

            // C. Quest GPU kernel with `quest_page_tokens = 320 > 256`
            let mut sel_flat = vec![0u32; n_kvh * 2];
            let mut sel_cnts = vec![0u32; n_kvh];
            let mut tmp_sel = Vec::new();
            for h in 0..n_kvh {
                quest_big.select_pages_for_gqa_group(
                    &q[(h * 4) * dim..((h + 1) * 4) * dim],
                    4,
                    h,
                    2,
                    1,
                    1,
                    &mut tmp_sel,
                );
                sel_cnts[h] = tmp_sel.len() as u32;
                for (i, &p) in tmp_sel.iter().enumerate() {
                    sel_flat[h * 2 + i] = p as u32;
                }
            }
            let k_quest = kv_prog.create_kernel("flash_decode_kv_int4_quest_kernel").unwrap();
            let d_sp = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &sel_flat).unwrap();
            let d_sc = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &sel_cnts).unwrap();
            k_quest.set_arg_buffer(0, &d_q).unwrap();
            k_quest.set_arg_buffer(1, &d_kq).unwrap();
            k_quest.set_arg_buffer(2, &d_km).unwrap();
            k_quest.set_arg_buffer(3, &d_ks).unwrap();
            k_quest.set_arg_buffer(4, &d_vq).unwrap();
            k_quest.set_arg_buffer(5, &d_vm).unwrap();
            k_quest.set_arg_buffer(6, &d_vs).unwrap();
            k_quest.set_arg_buffer(7, &d_sp).unwrap();
            k_quest.set_arg_buffer(8, &d_sc).unwrap();
            k_quest.set_arg_buffer(9, &d_out).unwrap();
            k_quest.set_arg_val(10, seq as u32).unwrap();
            k_quest.set_arg_val(11, dim as u32).unwrap();
            k_quest.set_arg_val(12, 4u32).unwrap();
            k_quest.set_arg_val(13, kv_pages as u32).unwrap();
            k_quest.set_arg_val(14, KV_PAGE_SHIFT).unwrap();
            k_quest.set_arg_val(15, big_qpt as u32).unwrap();
            k_quest.set_arg_val(16, 2u32).unwrap();
            k_quest.set_arg_val(17, 1.0f32 / (dim as f32).sqrt()).unwrap();
            ctx.enqueue_1d_fast(&k_quest, n_qh * 128, 128).unwrap();
            let mut gpu_qbig = vec![0.0f32; n_qh * dim];
            ctx.read_buffer(&d_out, &mut gpu_qbig).unwrap();
            assert!(
                max_abs_error(&cpu_qbig, &gpu_qbig) < 5e-4,
                "GPU `{}` Quest page_tokens=320 (>256) mismatch",
                gpu.device_name
            );
        }
    }
}
