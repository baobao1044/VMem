// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Sub-Suite 7 (`bench-hypervram` — Checkbox 7):
//! Real Dual-GPU OpenCL 1.2 + CPU AVX2 `HyperVRAM v5` — Fused `INT4` GEMV, `W4A8` (`8-Group i16`),
//! Bit-Sliced `T-MAC` `vpshufb` (`1.58b / 2b`), `2D (kv_group, split_k) GQA Split-KV` Flash-Decoding,
//! `Quest` `90%` Sub-Linear KV Page Pruning, and `FwhtKiviQjl` `14x+` KV-Cache Compression.
//!
//! Workloads executed sequentially with strict `drop()` between each (`<= 140 MiB` commit ceiling):
//! - **Workload A**: LLM Decode Matrix `2048 x 4096` (`32.00 MiB` FP32 -> `4.53 MiB` Group-32 INT4)
//!   across `AMD Radeon 520` + `Intel UHD 620` + `CPU AVX2`.
//! - **Workload B1**: Compressed INT4 KV-Cache Flash-Decoding (`MHA: 16 Q/16 KV heads, seq=2048, dim=128`).
//! - **Workload B2**: `2D GQA Split-KV` Co-Tiled Flash-Decoding (`GQA: 16 Q/4 KV heads, seq=4096, dim=128`).
//! - **Workload C (`HyperVRAM v5` Silicon-Ceiling Showcase)**:
//!   1. `W4A8` (`W4A8Block256Tensor` 8-group `i16` accumulator + `cpu_gemv_int4_w4a8`)
//!   2. Bit-Sliced `T-MAC` `vpshufb` LUT (`1.58-bit Ternary` & `2-bit Asymmetric` `TmacBitSliceMatrix`)
//!   3. `Quest` Per-Page `FP16` Bounding-Box Pruning (`~90%` KV page skip on CPU & OpenCL GPUs)
//!   4. `FwhtKiviQjlKvCache` (`FWHT + 2-bit KIVI + 1-bit Unbiased QJL` `14x+` KV compression)

use std::time::Instant;

use hyperram_profiler::query_process_os_snapshot;
use hyperram_vram::{
    choose_gpu_kv_splitk_plan, cosine_similarity, cpu_attention_fp32_reference,
    cpu_attention_kv_fwht_kivi_qjl, cpu_attention_kv_int4_avx2, cpu_attention_kv_int4_quest_pruned,
    cpu_gemv_fp32_reference, cpu_gemv_int4_w4a8, cpu_gemv_tmac_lut, cpu_gemv_w4a8_block256,
    format_gemv_report, format_kv_attention_report, generate_llm_tensor, list_opencl_gpus, opencl,
    run_gemv_suite, run_kv_attention_suite, FwhtKiviQjlKvCache, GemvSuiteReport, GpuContext,
    GpuInfo, Group32Int4Tensor, KvAttentionSuiteReport, QjlSketchMode, QuestPageBoundsIndex,
    TmacBitSliceMatrix, TmacBitWidth, W4A8Block256Tensor, KV_ATTENTION_OPENCL_SOURCE,
    KV_PAGE_SHIFT, KV_PAGE_TOKENS,
};

use crate::common::{print_mem_checkpoint, SuiteMemGuard, KIB, MIB};

/// Discovers OpenCL 1.2 GPUs and runs a tiny `32 x 32` (`4 KiB`) warm-up compile on each vendor ICD
/// (`amdocl64.dll` + `igdrcl64.dll`) so the one-time Windows OpenCL shader-compiler DLL mapping
/// is isolated from `SuiteMemGuard`'s `<= 140 MiB` workload tensor/buffer commit check.
pub fn init_opencl_icds() -> Result<(Vec<GpuInfo>, f64), String> {
    let before = query_process_os_snapshot().unwrap_or_default();
    let gpus = list_opencl_gpus();
    if gpus.is_empty() {
        print_mem_checkpoint(
            "No OpenCL 1.2 GPUs detected — activating Headless CPU AVX2+FMA3 fallback (0.00 MiB ICD)",
        );
        return Ok((Vec::new(), 0.0));
    }
    let mut healthy_gpus = Vec::with_capacity(gpus.len());
    for g in gpus {
        let single = std::slice::from_ref(&g);
        if run_gemv_suite(single, 32, 32, 1).is_ok()
            && run_kv_attention_suite(single, 4, 4, 32, 32, 1).is_ok()
        {
            healthy_gpus.push(g);
        } else {
            eprintln!(
                "  [OpenCL ICD Warning] Skipping unhealthy OpenCL device `{}` — falling back safely",
                g.device_name
            );
        }
    }
    let after = query_process_os_snapshot().unwrap_or_default();
    let icd_mib = after
        .private_commit_bytes
        .saturating_sub(before.private_commit_bytes) as f64
        / MIB as f64;
    print_mem_checkpoint(&format!(
        "OpenCL ICD Runtime Initialized ({} healthy GPUs, one-time DLL/JIT singleton = {icd_mib:.2} MiB)",
        healthy_gpus.len()
    ));
    Ok((healthy_gpus, icd_mib))
}

pub const GEMV_FULL_M: usize = 2048;
pub const GEMV_FULL_K: usize = 4096;

#[derive(Debug, Clone)]
pub struct GpuQuestReport {
    pub device_name: String,
    pub quest_ms: f64,
    pub effective_logical_fp32_gbps: f64,
    pub cosine_sim_vs_fp32: f64,
}

#[derive(Debug, Clone)]
pub struct HyperVramV5ShowcaseReport {
    pub gemv_m: usize,
    pub gemv_k: usize,
    pub w4a8_g32_cosine_sim: f64,
    pub w4a8_compression_ratio: f64,
    pub w4a8_latency_ms: f64,
    pub w4a8_logical_fp32_gbps: f64,
    pub w4a8_cosine_sim: f64,
    pub tmac_2b_compression_ratio: f64,
    pub tmac_2b_latency_ms: f64,
    pub tmac_2b_logical_fp32_gbps: f64,
    pub tmac_2b_cosine_sim: f64,
    pub tmac_1p58b_compression_ratio: f64,
    pub tmac_1p58b_latency_ms: f64,
    pub tmac_1p58b_logical_fp32_gbps: f64,
    pub tmac_1p58b_cosine_sim: f64,
    pub kv_seq_len: usize,
    pub quest_evaluated_pages: usize,
    pub quest_total_pages: usize,
    pub quest_skipped_pct: f64,
    pub quest_cpu_ms: f64,
    pub quest_cpu_speedup_vs_full_kv: f64,
    pub quest_cosine_sim: f64,
    pub quest_gpu_reports: Vec<GpuQuestReport>,
    pub fwht_kivi_qjl_compression_ratio: f64,
    pub fwht_kivi_qjl_bytes_per_elem: f64,
    pub fwht_kivi_qjl_cpu_ms: f64,
    pub fwht_kivi_qjl_logical_fp32_gbps: f64,
    pub fwht_kivi_qjl_cosine_sim: f64,
}

#[derive(Debug, Clone)]
pub struct HyperVramFullReport {
    pub gpus: Vec<GpuInfo>,
    pub gemv: GemvSuiteReport,
    pub kv_mha: KvAttentionSuiteReport,
    pub kv_gqa: KvAttentionSuiteReport,
    pub v5_showcase: HyperVramV5ShowcaseReport,
}

#[inline]
fn logical_bw_gbps(bytes: usize, ms: f64) -> f64 {
    if ms <= 0.0 {
        0.0
    } else {
        (bytes as f64 * 1e-9) / (ms * 1e-3)
    }
}

/// Executes the `HyperVRAM v5` silicon-ceiling showcase (`W4A8` 8-group `i16`, `T-MAC` `2b` & `1.58b`
/// `vpshufb` LUT, `Quest` `~90%` KV page skip on CPU + OpenCL GPUs, and `FwhtKiviQjl` `14x+` KV)
/// with strict sequential `drop()` so peak commit stays minimal (`<= 36 MiB`).
pub fn run_v5_showcase(
    guard: &mut SuiteMemGuard,
    gpus: &[GpuInfo],
    gemv_m: usize,
    gemv_k: usize,
    gqa_seq: usize,
    iters: usize,
) -> Result<HyperVramV5ShowcaseReport, String> {
    let iters = iters.max(1);
    let gemv_k = ((gemv_k.max(256) + 255) / 256) * 256;
    let fp32_weight_bytes = gemv_m * gemv_k * 4;
    let logical_gemv_bytes = fp32_weight_bytes + (gemv_k + gemv_m) * 4;

    // ------------------------------------------------------------------------
    // Stage 1: CPU `W4A8` (`8-Group i16` Accumulator) & Bit-Sliced `T-MAC` `2b / 1.58b`
    // ------------------------------------------------------------------------
    let (
        w4a8_g32_cos,
        w4a8_cr,
        w4a8_ms,
        w4a8_cos,
        tmac2_cr,
        tmac2_ms,
        tmac2_cos,
        tmac158_cr,
        tmac158_ms,
        tmac158_cos,
    ) = {
        let w_fp32 = generate_llm_tensor(gemv_m * gemv_k, 0x5505_2026_0001, 0.45);
        let x_fp32 = generate_llm_tensor(gemv_k, 0x5505_2026_0002, 0.85);
        let y_ref = cpu_gemv_fp32_reference(&w_fp32, &x_fp32, gemv_m, gemv_k);
        guard.sample("HyperVRAM v5 FP32 reference matrix generated");

        // 1a-0. Group-32 W4A8 (`Q8_1` activation x `Group32Int4Tensor` -> >0.999 cosine)
        let w4a8_g32_cos = {
            let w_g32 = Group32Int4Tensor::quantize(&w_fp32, gemv_k);
            let mut y = vec![0.0f32; gemv_m];
            cpu_gemv_int4_w4a8(&w_g32, &x_fp32, gemv_m, gemv_k, &mut y);
            cosine_similarity(&y, &y_ref)
        };

        // 1a. W4A8Block256Tensor (`8 * 2 * 15 * 127 = 30,480 <= 32,767` i16 accum!)
        let (w4a8_cr, w4a8_ms, w4a8_cos) = {
            let w256 = W4A8Block256Tensor::quantize(&w_fp32, gemv_m, gemv_k);
            let cr = fp32_weight_bytes as f64 / w256.total_bytes().max(1) as f64;
            let mut y = vec![0.0f32; gemv_m];
            cpu_gemv_w4a8_block256(&w256, &x_fp32, &mut y);
            let t0 = Instant::now();
            for _ in 0..iters {
                cpu_gemv_w4a8_block256(&w256, &x_fp32, &mut y);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let cos = cosine_similarity(&y, &y_ref);
            drop(w256);
            (cr, ms, cos)
        };

        // 1b. T-MAC 2-bit Asymmetric `vpshufb` LUT (`~14.2x` weight compression)
        let (tmac2_cr, tmac2_ms, tmac2_cos) = {
            let tm2 = TmacBitSliceMatrix::quantize(&w_fp32, gemv_m, gemv_k, TmacBitWidth::Int2);
            let cr = tm2.compression_ratio();
            let mut y = vec![0.0f32; gemv_m];
            cpu_gemv_tmac_lut(&tm2, &x_fp32, &mut y);
            let t0 = Instant::now();
            for _ in 0..iters {
                cpu_gemv_tmac_lut(&tm2, &x_fp32, &mut y);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let cos = cosine_similarity(&y, &y_ref);
            drop(tm2);
            (cr, ms, cos)
        };

        // 1c. T-MAC 1.58-bit Ternary (`{-1, 0, +1}`) `vpshufb` LUT (`~18.9x` weight compression)
        let (tmac158_cr, tmac158_ms, tmac158_cos) = {
            let tm158 =
                TmacBitSliceMatrix::quantize(&w_fp32, gemv_m, gemv_k, TmacBitWidth::Ternary1p58);
            let cr = tm158.compression_ratio();
            let mut y = vec![0.0f32; gemv_m];
            cpu_gemv_tmac_lut(&tm158, &x_fp32, &mut y);
            let t0 = Instant::now();
            for _ in 0..iters {
                cpu_gemv_tmac_lut(&tm158, &x_fp32, &mut y);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let cos = cosine_similarity(&y, &y_ref);
            drop(tm158);
            (cr, ms, cos)
        };

        drop(y_ref);
        drop(x_fp32);
        drop(w_fp32);
        (
            w4a8_g32_cos, w4a8_cr, w4a8_ms, w4a8_cos, tmac2_cr, tmac2_ms, tmac2_cos, tmac158_cr,
            tmac158_ms, tmac158_cos,
        )
    };
    guard.sample("HyperVRAM v5 W4A8 + T-MAC stage dropped");

    // ------------------------------------------------------------------------
    // Stage 2: `Quest` ~90% KV Page Pruning & `FwhtKiviQjl` 14x+ KV-Cache
    // ------------------------------------------------------------------------
    let num_q_heads = 16usize;
    let num_kv_heads = 4usize;
    let gqa_ratio = num_q_heads / num_kv_heads;
    let head_dim = 128usize;
    let seq_len = gqa_seq.max(256);
    let logical_kv_bytes = (2 * num_kv_heads * seq_len * head_dim + 2 * num_q_heads * head_dim) * 4;

    let q = generate_llm_tensor(num_q_heads * head_dim, 0x5505_2026_0011, 0.70);
    let k_fp32 = generate_llm_tensor(
        num_kv_heads * seq_len * head_dim,
        0x5505_2026_0022,
        0.55,
    );
    let v_fp32 = generate_llm_tensor(
        num_kv_heads * seq_len * head_dim,
        0x5505_2026_0033,
        0.55,
    );
    let out_dense_ref = cpu_attention_fp32_reference(
        &q,
        &k_fp32,
        &v_fp32,
        num_q_heads,
        num_kv_heads,
        seq_len,
        head_dim,
    );

    // 2a. `FwhtKiviQjlKvCache` (`FWHT + 2-bit KIVI + 1-bit Unbiased QJL` `14x+` KV Compression)
    let (kivi_cr, kivi_bpe, kivi_ms, kivi_cos) = {
        let kv_14x = FwhtKiviQjlKvCache::quantize(
            &k_fp32,
            &v_fp32,
            num_kv_heads,
            seq_len,
            head_dim,
            KV_PAGE_TOKENS,
            QjlSketchMode::CompactQuarterDim,
        );
        let cr = kv_14x.compression_ratio();
        let bpe = kv_14x.bytes_per_element();
        let mut out_14x = vec![0.0f32; num_q_heads * head_dim];
        cpu_attention_kv_fwht_kivi_qjl(&q, &kv_14x, num_q_heads, &mut out_14x);
        let t0 = Instant::now();
        for _ in 0..iters {
            cpu_attention_kv_fwht_kivi_qjl(&q, &kv_14x, num_q_heads, &mut out_14x);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let cos = cosine_similarity(&out_14x, &out_dense_ref);
        drop(kv_14x);
        (cr, bpe, ms, cos)
    };
    drop(out_dense_ref);
    guard.sample("HyperVRAM v5 FwhtKiviQjl 14x KV stage dropped");

    // 2b. `Quest` ~90.6% (`6 / 64` pages) KV Page-Pruned Attention (4 GQA retrieval needles + sink + recent!)
    let mut k_needle_fp32 = k_fp32;
    let quest_page_tokens = (seq_len / 64).clamp(16, 128);
    let pages_per_head = seq_len.div_ceil(quest_page_tokens);
    let page_budget = (pages_per_head / 10).clamp(6.min(pages_per_head), pages_per_head);
    let needle_pages = [
        (pages_per_head / 5).max(1).min(pages_per_head - 2),
        (pages_per_head * 2 / 5).max(1).min(pages_per_head - 2),
        (pages_per_head * 3 / 5).max(1).min(pages_per_head - 2),
        (pages_per_head * 4 / 5).max(1).min(pages_per_head - 2),
    ];
    for kv_h in 0..num_kv_heads {
        for g in 0..gqa_ratio {
            let np = needle_pages[g % needle_pages.len()];
            let q_rep = &q[(kv_h * gqa_ratio + g) * head_dim..(kv_h * gqa_ratio + g + 1) * head_dim];
            let needle_tok = (np * quest_page_tokens + (g + 1).min(quest_page_tokens - 1)).min(seq_len - 1);
            let k_dst = &mut k_needle_fp32
                [(kv_h * seq_len + needle_tok) * head_dim..(kv_h * seq_len + needle_tok + 1) * head_dim];
            for d in 0..head_dim {
                k_dst[d] = q_rep[d] * 8.0;
            }
        }
    }

    let out_ref = cpu_attention_fp32_reference(
        &q,
        &k_needle_fp32,
        &v_fp32,
        num_q_heads,
        num_kv_heads,
        seq_len,
        head_dim,
    );

    let (
        quest_eval_pages,
        quest_total_pages,
        quest_skipped_pct,
        quest_cpu_ms,
        quest_cpu_sp,
        quest_cos,
        quest_gpu_reports,
    ) = {
        let (k_q4, kv_super_pages) = Group32Int4Tensor::quantize_kv_heads(
            &k_needle_fp32,
            num_kv_heads,
            seq_len,
            head_dim,
            KV_PAGE_TOKENS,
        );
        let (v_q4, _) = Group32Int4Tensor::quantize_kv_heads(
            &v_fp32,
            num_kv_heads,
            seq_len,
            head_dim,
            KV_PAGE_TOKENS,
        );
        let quest_idx = QuestPageBoundsIndex::build_from_q4(
            &k_q4,
            kv_super_pages,
            KV_PAGE_TOKENS,
            num_kv_heads,
            seq_len,
            head_dim,
            quest_page_tokens,
        );

        let mut out_full = vec![0.0f32; num_q_heads * head_dim];
        cpu_attention_kv_int4_avx2(
            &q,
            &k_q4,
            &v_q4,
            kv_super_pages,
            num_q_heads,
            num_kv_heads,
            seq_len,
            head_dim,
            &mut out_full,
        );
        let t_full = Instant::now();
        for _ in 0..iters {
            cpu_attention_kv_int4_avx2(
                &q,
                &k_q4,
                &v_q4,
                kv_super_pages,
                num_q_heads,
                num_kv_heads,
                seq_len,
                head_dim,
                &mut out_full,
            );
        }
        let full_ms = t_full.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let mut out_quest = vec![0.0f32; num_q_heads * head_dim];
        let (ev_p, tot_p) = cpu_attention_kv_int4_quest_pruned(
            &q,
            &k_q4,
            &v_q4,
            kv_super_pages,
            &quest_idx,
            page_budget,
            1,
            1,
            num_q_heads,
            num_kv_heads,
            seq_len,
            head_dim,
            &mut out_quest,
        );
        let t_q = Instant::now();
        for _ in 0..iters {
            let _ = cpu_attention_kv_int4_quest_pruned(
                &q,
                &k_q4,
                &v_q4,
                kv_super_pages,
                &quest_idx,
                page_budget,
                1,
                1,
                num_q_heads,
                num_kv_heads,
                seq_len,
                head_dim,
                &mut out_quest,
            );
        }
        let q_ms = t_q.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let q_cos = cosine_similarity(&out_quest, &out_ref);
        let skip_pct = if tot_p > 0 {
            (tot_p.saturating_sub(ev_p) as f64 / tot_p as f64) * 100.0
        } else {
            0.0
        };

        // Also run live GPU `flash_decode_kv_int4_quest_kernel` on all healthy OpenCL GPUs!
        let mut gpu_q_reps = Vec::with_capacity(gpus.len());
        if !gpus.is_empty() {
            let mut sel_flat = vec![0u32; num_kv_heads * page_budget];
            let mut sel_cnts = vec![0u32; num_kv_heads];
            let mut tmp_sel = Vec::new();
            for h in 0..num_kv_heads {
                quest_idx.select_pages_for_gqa_group(
                    &q[(h * gqa_ratio) * head_dim..((h + 1) * gqa_ratio) * head_dim],
                    gqa_ratio,
                    h,
                    page_budget,
                    1,
                    1,
                    &mut tmp_sel,
                );
                sel_cnts[h] = tmp_sel.len() as u32;
                for (i, &p) in tmp_sel.iter().enumerate() {
                    sel_flat[h * page_budget + i] = p as u32;
                }
            }

            for gpu in gpus {
                let ctx = GpuContext::new(gpu)?;
                let prog = ctx.build_program(KV_ATTENTION_OPENCL_SOURCE, "-cl-mad-enable")?;
                let k_quest = prog.create_kernel("flash_decode_kv_int4_quest_kernel")?;
                let d_q = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &q)?;
                let d_kq = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &k_q4.packed_q4)?;
                let d_km = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &k_q4.packed_meta)?;
                let d_ks = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &k_q4.super_params)?;
                let d_vq = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &v_q4.packed_q4)?;
                let d_vm = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &v_q4.packed_meta)?;
                let d_vs = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &v_q4.super_params)?;
                let d_sp = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &sel_flat)?;
                let d_sc = ctx.upload_slice(opencl::CL_MEM_READ_ONLY, &sel_cnts)?;
                let d_out =
                    ctx.alloc_buffer::<f32>(opencl::CL_MEM_WRITE_ONLY, num_q_heads * head_dim)?;

                k_quest.set_arg_buffer(0, &d_q)?;
                k_quest.set_arg_buffer(1, &d_kq)?;
                k_quest.set_arg_buffer(2, &d_km)?;
                k_quest.set_arg_buffer(3, &d_ks)?;
                k_quest.set_arg_buffer(4, &d_vq)?;
                k_quest.set_arg_buffer(5, &d_vm)?;
                k_quest.set_arg_buffer(6, &d_vs)?;
                k_quest.set_arg_buffer(7, &d_sp)?;
                k_quest.set_arg_buffer(8, &d_sc)?;
                k_quest.set_arg_buffer(9, &d_out)?;
                k_quest.set_arg_val(10, seq_len as u32)?;
                k_quest.set_arg_val(11, head_dim as u32)?;
                k_quest.set_arg_val(12, gqa_ratio as u32)?;
                k_quest.set_arg_val(13, kv_super_pages as u32)?;
                k_quest.set_arg_val(14, KV_PAGE_SHIFT)?;
                k_quest.set_arg_val(15, quest_page_tokens as u32)?;
                k_quest.set_arg_val(16, page_budget as u32)?;
                k_quest.set_arg_val(17, 1.0f32 / (head_dim as f32).sqrt())?;

                ctx.enqueue_1d(&k_quest, num_q_heads * 128, 128)?.wait()?;
                let mut hw_ns = 0u64;
                for _ in 0..iters {
                    hw_ns += ctx
                        .enqueue_1d(&k_quest, num_q_heads * 128, 128)?
                        .hardware_elapsed_ns()?;
                }
                let mut gpu_out = vec![0.0f32; num_q_heads * head_dim];
                ctx.read_buffer(&d_out, &mut gpu_out)?;
                let kms = (hw_ns as f64) * 1e-6 / (iters as f64);
                gpu_q_reps.push(GpuQuestReport {
                    device_name: gpu.device_name.clone(),
                    quest_ms: kms,
                    effective_logical_fp32_gbps: logical_bw_gbps(logical_kv_bytes, kms),
                    cosine_sim_vs_fp32: cosine_similarity(&gpu_out, &out_ref),
                });
            }
        }

        (
            ev_p,
            tot_p,
            skip_pct,
            q_ms,
            full_ms / q_ms.max(1e-9),
            q_cos,
            gpu_q_reps,
        )
    };
    guard.sample("HyperVRAM v5 Quest KV stage dropped");

    drop(out_ref);
    drop(v_fp32);
    drop(k_needle_fp32);
    drop(q);
    guard.sample("HyperVRAM v5 Quest KV stage dropped");

    Ok(HyperVramV5ShowcaseReport {
        gemv_m,
        gemv_k,
        w4a8_g32_cosine_sim: w4a8_g32_cos,
        w4a8_compression_ratio: w4a8_cr,
        w4a8_latency_ms: w4a8_ms,
        w4a8_logical_fp32_gbps: logical_bw_gbps(logical_gemv_bytes, w4a8_ms),
        w4a8_cosine_sim: w4a8_cos,
        tmac_2b_compression_ratio: tmac2_cr,
        tmac_2b_latency_ms: tmac2_ms,
        tmac_2b_logical_fp32_gbps: logical_bw_gbps(logical_gemv_bytes, tmac2_ms),
        tmac_2b_cosine_sim: tmac2_cos,
        tmac_1p58b_compression_ratio: tmac158_cr,
        tmac_1p58b_latency_ms: tmac158_ms,
        tmac_1p58b_logical_fp32_gbps: logical_bw_gbps(logical_gemv_bytes, tmac158_ms),
        tmac_1p58b_cosine_sim: tmac158_cos,
        kv_seq_len: seq_len,
        quest_evaluated_pages: quest_eval_pages,
        quest_total_pages: quest_total_pages,
        quest_skipped_pct,
        quest_cpu_ms,
        quest_cpu_speedup_vs_full_kv: quest_cpu_sp,
        quest_cosine_sim: quest_cos,
        quest_gpu_reports,
        fwht_kivi_qjl_compression_ratio: kivi_cr,
        fwht_kivi_qjl_bytes_per_elem: kivi_bpe,
        fwht_kivi_qjl_cpu_ms: kivi_ms,
        fwht_kivi_qjl_logical_fp32_gbps: logical_bw_gbps(logical_kv_bytes, kivi_ms),
        fwht_kivi_qjl_cosine_sim: kivi_cos,
    })
}

pub fn run_hypervram_suite_with_gpus(
    guard: &mut SuiteMemGuard,
    gpus: &[GpuInfo],
    gemv_m: usize,
    gemv_k: usize,
    mha_seq: usize,
    gqa_seq: usize,
    iters: usize,
) -> Result<HyperVramFullReport, String> {
    // Workload A: Fused INT4 GEMV (runs OpenCL GPUs + CPU AVX2, or CPU AVX2 headless when `gpus` is empty)
    let gemv = run_gemv_suite(gpus, gemv_m, gemv_k, iters)?;
    guard.sample("HyperVRAM GEMV suite complete");

    // Workload B1: MHA Compressed KV-Cache Flash-Decoding (16 Q / 16 KV heads, dim=128)
    let kv_mha = run_kv_attention_suite(gpus, 16, 16, mha_seq, 128, iters)?;
    guard.sample("HyperVRAM KV-Cache MHA complete");

    // Workload B2: 2D GQA Split-KV Compressed KV-Cache Flash-Decoding (16 Q / 4 KV heads, dim=128)
    let kv_gqa = run_kv_attention_suite(gpus, 16, 4, gqa_seq, 128, iters)?;
    guard.sample("HyperVRAM KV-Cache GQA complete");

    // Workload C: HyperVRAM v5 Showcase (W4A8 + T-MAC 1.58b/2b + Quest 90% Skip + FwhtKiviQjl 14x KV)
    let v5_showcase = run_v5_showcase(guard, gpus, gemv_m, gemv_k, gqa_seq, iters)?;

    Ok(HyperVramFullReport {
        gpus: gpus.to_vec(),
        gemv,
        kv_mha,
        kv_gqa,
        v5_showcase,
    })
}

pub fn print_v5_showcase_report(v5: &HyperVramV5ShowcaseReport) {
    println!(
        "\n=== HyperVRAM v5 Silicon-Ceiling Showcase ({}x{} GEMV + seq={} GQA KV) ===",
        v5.gemv_m, v5.gemv_k, v5.kv_seq_len
    );
    println!(
        "  * CPU W4A8 (8-Group i16 / VNNI)       : {:>5.2}x CR | {:>7.3} ms | {:>7.2} GB/s Logical FP32 | Cosine = {:.6}",
        v5.w4a8_compression_ratio,
        v5.w4a8_latency_ms,
        v5.w4a8_logical_fp32_gbps,
        v5.w4a8_cosine_sim,
    );
    println!(
        "  * CPU T-MAC 2-Bit `vpshufb` LUT       : {:>5.2}x CR | {:>7.3} ms | {:>7.2} GB/s Logical FP32 | Cosine = {:.6}",
        v5.tmac_2b_compression_ratio,
        v5.tmac_2b_latency_ms,
        v5.tmac_2b_logical_fp32_gbps,
        v5.tmac_2b_cosine_sim,
    );
    println!(
        "  * CPU T-MAC 1.58-Bit Ternary LUT      : {:>5.2}x CR | {:>7.3} ms | {:>7.2} GB/s Logical FP32 | Cosine = {:.6}",
        v5.tmac_1p58b_compression_ratio,
        v5.tmac_1p58b_latency_ms,
        v5.tmac_1p58b_logical_fp32_gbps,
        v5.tmac_1p58b_cosine_sim,
    );
    println!(
        "  * Quest Page-Bound Sub-Linear KV (CPU): Skipped {:>5.1}% ({}/{} pages) | {:>6.3} ms ({:.2}x vs Full INT4 KV) | Cosine = {:.6}",
        v5.quest_skipped_pct,
        v5.quest_total_pages.saturating_sub(v5.quest_evaluated_pages),
        v5.quest_total_pages,
        v5.quest_cpu_ms,
        v5.quest_cpu_speedup_vs_full_kv,
        v5.quest_cosine_sim,
    );
    for gq in &v5.quest_gpu_reports {
        println!(
            "  * Quest Page-Bound Sub-Linear KV (GPU): [{}] {:>6.3} ms | {:>7.2} GB/s Effective FP32 | Cosine = {:.6}",
            gq.device_name,
            gq.quest_ms,
            gq.effective_logical_fp32_gbps,
            gq.cosine_sim_vs_fp32,
        );
    }
    println!(
        "  * FWHT + 2b KIVI + 1b QJL KV-Cache    : {:>5.2}x CR ({:.3} B/elem) | {:>6.3} ms ({:.2} GB/s) | Cosine = {:.6}",
        v5.fwht_kivi_qjl_compression_ratio,
        v5.fwht_kivi_qjl_bytes_per_elem,
        v5.fwht_kivi_qjl_cpu_ms,
        v5.fwht_kivi_qjl_logical_fp32_gbps,
        v5.fwht_kivi_qjl_cosine_sim,
    );
}

pub fn print_hypervram_report(rep: &HyperVramFullReport) {
    println!(
        "\n--- Discovered Live OpenCL GPUs ({} devices via zero-link OpenCL.dll FFI) ---",
        rep.gpus.len()
    );
    for (idx, g) in rep.gpus.iter().enumerate() {
        println!(
            "  [GPU #{idx}] `{}` (Platform: `{}`) | VRAM: {:.2} GiB ({:.0} MiB) | LocalMem: {} KiB | CUs: {} | MaxWG: {} | Discrete: {} | `{}`",
            g.device_name,
            g.platform_name,
            g.global_mem_bytes as f64 / (1024.0 * MIB as f64),
            g.global_mem_bytes as f64 / MIB as f64,
            g.local_mem_bytes / (KIB as u64),
            g.compute_units,
            g.max_work_group_size,
            g.is_discrete,
            g.opencl_c_version,
        );
    }

    println!("\n{}", format_gemv_report(&rep.gemv));
    for g in &rep.gemv.gpu_reports {
        let sp_vs_fp32 =
            g.gpu_fp32.kernel_ms / g.gpu_hypervram_fused_int4.kernel_ms.max(1e-9);
        let sp_vs_unfused = g.gpu_unfused_dequant_fp32.kernel_ms
            / g.gpu_hypervram_fused_int4.kernel_ms.max(1e-9);
        println!(
            "  -> [{}] HyperVRAM Fused INT4 GEMV Kernel Speedup: {:.2}x vs GPU FP32 | {:.2}x vs GPU Unfused Dequant+GEMV | VRAM {:.3} MiB vs {:.3} MiB Unfused!",
            g.gpu.device_name,
            sp_vs_fp32,
            sp_vs_unfused,
            g.gpu_hypervram_fused_int4.vram_footprint_bytes as f64 / MIB as f64,
            g.gpu_unfused_dequant_fp32.vram_footprint_bytes as f64 / MIB as f64,
        );
    }

    println!("\n{}", format_kv_attention_report(&rep.kv_mha));
    for g in &rep.kv_mha.gpu_reports {
        let sp = g.gpu_fp32_kv.kernel_ms / g.gpu_hypervram_int4_kv.kernel_ms.max(1e-9);
        println!(
            "  -> [{}] MHA seq={} Flash-Decoding Speedup: {:.2}x vs GPU FP32 KV (Cosine = {:.6})",
            g.gpu.device_name,
            rep.kv_mha.seq_len,
            sp,
            g.gpu_hypervram_int4_kv.cosine_sim_vs_fp32
        );
    }

    println!("\n{}", format_kv_attention_report(&rep.kv_gqa));
    for g in &rep.kv_gqa.gpu_reports {
        let (gqa_tile, _, kv_groups, split_k, tps) = choose_gpu_kv_splitk_plan(
            &g.gpu,
            rep.kv_gqa.num_q_heads,
            rep.kv_gqa.num_kv_heads,
            rep.kv_gqa.seq_len,
        );
        let sp = g.gpu_fp32_kv.kernel_ms / g.gpu_hypervram_int4_kv.kernel_ms.max(1e-9);
        println!(
            "  -> [{}] 2D GQA Split-KV (tile={}, kv_groups={}, split_k={}, tok/split={}) seq={} Speedup: {:.2}x vs GPU FP32 KV (Cosine = {:.6})",
            g.gpu.device_name,
            gqa_tile,
            kv_groups,
            split_k,
            tps,
            rep.kv_gqa.seq_len,
            sp,
            g.gpu_hypervram_int4_kv.cosine_sim_vs_fp32
        );
    }

    print_v5_showcase_report(&rep.v5_showcase);
}

pub fn run() {
    println!("================================================================================");
    println!("  [CHECKBOX 7] `bench-hypervram` — Real OpenCL HyperVRAM v5 (GEMV, 2D GQA, Quest, KIVI-14x, T-MAC)");
    println!("================================================================================");
    let (gpus, _icd_mib) = init_opencl_icds().unwrap_or_else(|e| {
        eprintln!("  [Headless Fallback] OpenCL init note ({e}); executing CPU AVX2+FMA3 suite.");
        (Vec::new(), 0.0)
    });
    if gpus.is_empty() {
        println!(
            "\n--- [Headless / Zero-GPU Fallback] 0 OpenCL GPUs detected — executing CPU AVX2+FMA3 HyperVRAM v5 Suite ---"
        );
    } else {
        println!(
            "\n--- Discovered Live OpenCL GPUs ({} devices via zero-link OpenCL.dll FFI) ---",
            gpus.len()
        );
        for (idx, g) in gpus.iter().enumerate() {
            println!(
                "  [GPU #{idx}] `{}` (Platform: `{}`) | VRAM: {:.2} GiB ({:.0} MiB) | LocalMem: {} KiB | CUs: {} | MaxWG: {} | Discrete: {} | `{}`",
                g.device_name,
                g.platform_name,
                g.global_mem_bytes as f64 / (1024.0 * MIB as f64),
                g.global_mem_bytes as f64 / MIB as f64,
                g.local_mem_bytes / (KIB as u64),
                g.compute_units,
                g.max_work_group_size,
                g.is_discrete,
                g.opencl_c_version,
            );
        }
    }

    {
        let mut guard_a = SuiteMemGuard::enter("bench-hypervram [Workload A: GEMV 2048x4096]");
        let gemv = run_gemv_suite(&gpus, GEMV_FULL_M, GEMV_FULL_K, 12)
            .expect("Workload A Dual-GPU GEMV 2048x4096 failed");
        guard_a.sample("Workload A GEMV 2048x4096");
        println!("\n{}", format_gemv_report(&gemv));
        for g in &gemv.gpu_reports {
            let sp_vs_fp32 =
                g.gpu_fp32.kernel_ms / g.gpu_hypervram_fused_int4.kernel_ms.max(1e-9);
            let sp_vs_unfused = g.gpu_unfused_dequant_fp32.kernel_ms
                / g.gpu_hypervram_fused_int4.kernel_ms.max(1e-9);
            println!(
                "  -> [{}] HyperVRAM Fused INT4 GEMV Speedup: {:.2}x vs GPU FP32 | {:.2}x vs GPU Unfused Dequant+GEMV | VRAM {:.3} MiB vs {:.3} MiB Unfused!",
                g.gpu.device_name,
                sp_vs_fp32,
                sp_vs_unfused,
                g.gpu_hypervram_fused_int4.vram_footprint_bytes as f64 / MIB as f64,
                g.gpu_unfused_dequant_fp32.vram_footprint_bytes as f64 / MIB as f64,
            );
        }
        drop(gemv);
        let _ = guard_a.finish();
    }

    {
        let mut guard_b1 = SuiteMemGuard::enter("bench-hypervram [Workload B1: KV MHA seq=2048]");
        let kv_mha = run_kv_attention_suite(&gpus, 16, 16, 2048, 128, 12)
            .expect("Workload B1 Dual-GPU MHA seq=2048 failed");
        guard_b1.sample("Workload B1 KV MHA seq=2048");
        println!("\n{}", format_kv_attention_report(&kv_mha));
        for g in &kv_mha.gpu_reports {
            let sp = g.gpu_fp32_kv.kernel_ms / g.gpu_hypervram_int4_kv.kernel_ms.max(1e-9);
            println!(
                "  -> [{}] MHA seq=2048 Flash-Decoding Speedup: {:.2}x vs GPU FP32 KV (Cosine = {:.6})",
                g.gpu.device_name, sp, g.gpu_hypervram_int4_kv.cosine_sim_vs_fp32
            );
        }
        drop(kv_mha);
        let _ = guard_b1.finish();
    }

    {
        let mut guard_b2 = SuiteMemGuard::enter("bench-hypervram [Workload B2: 2D GQA Split-KV seq=4096]");
        let kv_gqa = run_kv_attention_suite(&gpus, 16, 4, 4096, 128, 12)
            .expect("Workload B2 Dual-GPU GQA seq=4096 failed");
        guard_b2.sample("Workload B2 KV GQA seq=4096");
        println!("\n{}", format_kv_attention_report(&kv_gqa));
        for g in &kv_gqa.gpu_reports {
            let (gqa_tile, _, kv_groups, split_k, tps) =
                choose_gpu_kv_splitk_plan(&g.gpu, 16, 4, 4096);
            let sp = g.gpu_fp32_kv.kernel_ms / g.gpu_hypervram_int4_kv.kernel_ms.max(1e-9);
            println!(
                "  -> [{}] 2D GQA Split-KV (tile={}, kv_groups={}, split_k={}, tok/split={}) seq=4096 Speedup: {:.2}x vs GPU FP32 KV (Cosine = {:.6})",
                g.gpu.device_name,
                gqa_tile,
                kv_groups,
                split_k,
                tps,
                sp,
                g.gpu_hypervram_int4_kv.cosine_sim_vs_fp32
            );
        }
        drop(kv_gqa);
        let _ = guard_b2.finish();
    }

    {
        let mut guard_c = SuiteMemGuard::enter(
            "bench-hypervram [Workload C: v5 W4A8 + T-MAC + Quest 90% Skip + FwhtKiviQjl 14x]",
        );
        let v5 = run_v5_showcase(&mut guard_c, &gpus, GEMV_FULL_M, GEMV_FULL_K, 4096, 12)
            .expect("Workload C HyperVRAM v5 Showcase failed");
        print_v5_showcase_report(&v5);
        drop(v5);
        let _ = guard_c.finish();
    }

    drop(gpus);
}
