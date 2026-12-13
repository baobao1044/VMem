// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Unified Head-to-Head SOTA AI Overthrow Benchmark Suite (`vmem-gguf bench-sota-ai`).
//!
//! Executes all 4 paradigm-shattering AI breakthroughs live across all discovered OpenCL GPUs
//! (`AMD Radeon 520`, `Intel UHD 620`, `NVIDIA`) and `CPU AVX2+FMA3 (8T Spin-Park)`:
//! 1. Native Zero-Transcode `1.58-Bit` (`TQ1_0`) & `2-Bit` GPU OpenCL In-SRAM `T-MAC` + CPU `vpshufb` `T-MAC`.
//! 2. `Radix-CoW` Persistent 3-Tier Prefix KV-Cache (`VRAM <-> VirtualRamPool Exact CoW <-> FlashStream 2 MiB LeaFTL .fls`).
//! 3. Matrix-Absorbed `MLA` (`DeepSeek-V3/R1`) + `Gated-DeltaNet` $O(1)$-VRAM Linear-State Kernel (`Qwen3.5/4`).
//! 4. `CATS` Dynamic `SwiGLU` Gate-Threshold Activation Sparsity (`Active-Row W_up + Column-Tiled W_down^T`).

use std::time::Instant;

use hyperram_vram::{list_opencl_gpus, GpuInfo};

use crate::cats_swiglu::{bench_cats_sparse_swiglu_ffn, CatsSwiGluBenchRow};
use crate::gguf::GgufFile;
use crate::mla_deltanet::{bench_mla_and_deltanet_vs_mha, MlaDeltaNetBenchRow};
use crate::opencl_llm::{synthesize_demo_moe_engram_gguf, OpenClMoELlm};
use crate::sub2bit::{bench_sub2bit_vs_int4_and_fp32, Sub2BitBenchRow};

/// Benchmark row for Breakthrough #2 (`Radix-CoW` 3-Tier Prefix KV-Cache).
#[derive(Debug, Clone)]
pub struct RadixCowBenchRow {
    pub device_name: String,
    pub mode_name: String,
    pub prompt_tokens: usize,
    pub prefill_ms: f64,
    pub effective_tok_per_sec: f64,
    pub speedup_vs_uncached: f64,
    pub exact_greedy_token_match: bool,
    pub cow_ram_multiplier_8_agents: f64,
    pub fls_waf: f64,
}

/// Complete report across all 4 SOTA-overthrow breakthroughs.
#[derive(Debug, Clone)]
pub struct SotaAiOverthrowReport {
    pub sub2bit_rows: Vec<Sub2BitBenchRow>,
    pub radix_cow_rows: Vec<RadixCowBenchRow>,
    pub mla_deltanet_rows: Vec<MlaDeltaNetBenchRow>,
    pub cats_swiglu_rows: Vec<CatsSwiGluBenchRow>,
}

/// Benchmarks `RadixCowKvCache` across Uncached Full Prefill, Tier-1/Tier-2 Shared RAG+Query Prefill,
/// Tier-1/Tier-2 Exact Multi-Agent Prefix Hit, `8`-Agent `VirtualRamPool` Exact-CoW Forking, and
/// Tier-3 FlashStream `2 MiB` `.fls` `LeaFTL` Cold-SSD Spill & Restore!
pub fn bench_radix_cow_3tier_prefill(
    gguf: &GgufFile,
    gpu: Option<&GpuInfo>,
    shared_prefix_len: usize,
    user_query_len: usize,
    gen_len: usize,
) -> Result<Vec<RadixCowBenchRow>, String> {
    assert!(shared_prefix_len >= 64 && shared_prefix_len % 32 == 0);
    assert!(user_query_len >= 4);

    let total_len = shared_prefix_len + user_query_len;
    let mut full_prompt = Vec::with_capacity(total_len);
    for i in 0..shared_prefix_len {
        full_prompt.push(((i * 13 + 5) % 59 + 3) as u32);
    }
    for j in 0..user_query_len {
        full_prompt.push(((j * 19 + 11) % 53 + 4) as u32);
    }
    let exact_prefix = &full_prompt[..shared_prefix_len];

    let mut llm = OpenClMoELlm::load(gguf, gpu, 0)?;
    let dev_name = llm.device_label.clone();

    // Warmup
    let _ = llm.generate_greedy(gguf, &full_prompt[..32], 1)?;

    // 1. Baseline: Uncached Full Prefill (`0..total_len`)
    let t_base_p = Instant::now();
    let _rep_base_p = llm.generate_greedy(gguf, &full_prompt, 0)?;
    let base_prefill_ms = t_base_p.elapsed().as_secs_f64() * 1000.0;
    let rep_base_gen = llm.generate_greedy(gguf, &full_prompt, gen_len)?;
    let rep_exact_base = llm.generate_greedy(gguf, exact_prefix, gen_len)?;

    // Build 3-tier RadixCowKvCache (`block_tokens = 32`, `max_vram_blocks = 64`)
    let max_vram_blks = if gpu.is_some() { 64 } else { 0 };
    let mut cache = llm.new_radix_cow_kv_cache(32, max_vram_blks)?;

    // Cold populate `exact_prefix` (`shared_prefix_len` tokens, block-aligned!)
    let rep_cold_exact =
        llm.generate_greedy_with_radix_cache(&mut cache, gguf, exact_prefix, gen_len)?;
    if rep_cold_exact.generated_tokens != rep_exact_base.generated_tokens {
        return Err(format!(
            "Cold Radix prefill greedy mismatch on `{dev_name}`: {:?} vs {:?}",
            rep_cold_exact.generated_tokens, rep_exact_base.generated_tokens
        ));
    }

    // Fork 8 concurrent multi-agent branches sharing the System+RAG prefix in `VirtualRamPool` Exact CoW!
    for agent_id in 0..8 {
        let _ = cache.fork_agent_session(&format!("agent-{agent_id}"), exact_prefix)?;
    }
    let cow_mult = cache.pool_stats().capacity_multiplier;

    // 2. Warm Shared System+RAG Prefix + New User Query (`shared_prefix_len` cached + `user_query_len` new!)
    let _ = llm.generate_greedy_with_radix_cache(&mut cache, gguf, &full_prompt, 0)?;
    let iters_rag = 4usize;
    let t_rag = Instant::now();
    for _ in 0..iters_rag {
        let _ = llm.generate_greedy_with_radix_cache(&mut cache, gguf, &full_prompt, 0)?;
    }
    let rag_prefill_ms = t_rag.elapsed().as_secs_f64() * 1000.0 / (iters_rag as f64);
    let rep_rag_gen =
        llm.generate_greedy_with_radix_cache(&mut cache, gguf, &full_prompt, gen_len)?;
    let rag_exact_match = rep_rag_gen.generated_tokens == rep_base_gen.generated_tokens;

    // 3. Warm 100% Exact Shared Multi-Agent Prefix Hit (`shared_prefix_len` tokens, 0 forward tokens!)
    let iters_exact = 16usize;
    let t_ex = Instant::now();
    for _ in 0..iters_exact {
        let _ = llm.generate_greedy_with_radix_cache(&mut cache, gguf, exact_prefix, 0)?;
    }
    let exact_prefill_ms = t_ex.elapsed().as_secs_f64() * 1000.0 / (iters_exact as f64);
    let rep_warm_exact_gen =
        llm.generate_greedy_with_radix_cache(&mut cache, gguf, exact_prefix, gen_len)?;
    let exact_hit_match = rep_warm_exact_gen.generated_tokens == rep_exact_base.generated_tokens;

    // 4. Cold Tier-3 FlashStream `2 MiB` `.fls` Spill (`100%` eviction of pool pages to disk) + `O(1)` LeaFTL Restore!
    let fls_path = std::env::temp_dir().join(format!(
        "vmem_sota_radix_kv_{}_{}.fls",
        std::process::id(),
        if gpu.is_some() { "gpu" } else { "cpu" }
    ));
    let total_logical_pages = cache.pool_stats().logical_pages;
    let spill_rep = cache.spill_cold_pages_to_flashstream(&fls_path, total_logical_pages)?;

    let t_fls = Instant::now();
    let _ = llm.generate_greedy_with_radix_cache(&mut cache, gguf, &full_prompt, 0)?;
    let fls_restore_ms = t_fls.elapsed().as_secs_f64() * 1000.0;
    let rep_fls_gen =
        llm.generate_greedy_with_radix_cache(&mut cache, gguf, &full_prompt, gen_len)?;
    let fls_exact_match = rep_fls_gen.generated_tokens == rep_base_gen.generated_tokens;
    let _ = std::fs::remove_file(&fls_path);

    let mut rows = Vec::with_capacity(4);
    rows.push(RadixCowBenchRow {
        device_name: dev_name.clone(),
        mode_name: "Uncached Full Prefill (Recompute Baseline)".to_string(),
        prompt_tokens: total_len,
        prefill_ms: base_prefill_ms,
        effective_tok_per_sec: (total_len as f64) / (base_prefill_ms * 1.0e-3).max(1e-12),
        speedup_vs_uncached: 1.0,
        exact_greedy_token_match: true,
        cow_ram_multiplier_8_agents: 1.0,
        fls_waf: 1.0,
    });
    rows.push(RadixCowBenchRow {
        device_name: dev_name.clone(),
        mode_name: format!(
            "Radix-CoW Multi-Turn RAG ({} cached + {} new)",
            shared_prefix_len, user_query_len
        ),
        prompt_tokens: total_len,
        prefill_ms: rag_prefill_ms,
        effective_tok_per_sec: (total_len as f64) / (rag_prefill_ms * 1.0e-3).max(1e-12),
        speedup_vs_uncached: base_prefill_ms / rag_prefill_ms.max(1e-12),
        exact_greedy_token_match: rag_exact_match,
        cow_ram_multiplier_8_agents: cow_mult,
        fls_waf: spill_rep.write_amplification_factor,
    });
    rows.push(RadixCowBenchRow {
        device_name: dev_name.clone(),
        mode_name: format!("Radix-CoW 8-Agent Shared System Prompt ({} tok)", shared_prefix_len),
        prompt_tokens: shared_prefix_len,
        prefill_ms: exact_prefill_ms,
        effective_tok_per_sec: (shared_prefix_len as f64)
            / (exact_prefill_ms * 1.0e-3).max(1e-12),
        speedup_vs_uncached: base_prefill_ms / exact_prefill_ms.max(1e-12),
        exact_greedy_token_match: exact_hit_match,
        cow_ram_multiplier_8_agents: cow_mult,
        fls_waf: spill_rep.write_amplification_factor,
    });
    rows.push(RadixCowBenchRow {
        device_name: dev_name,
        mode_name: "Radix-CoW Tier-3 Cold SSD .fls LeaFTL Restore".to_string(),
        prompt_tokens: total_len,
        prefill_ms: fls_restore_ms,
        effective_tok_per_sec: (total_len as f64) / (fls_restore_ms * 1.0e-3).max(1e-12),
        speedup_vs_uncached: base_prefill_ms / fls_restore_ms.max(1e-12),
        exact_greedy_token_match: fls_exact_match,
        cow_ram_multiplier_8_agents: cow_mult,
        fls_waf: spill_rep.write_amplification_factor,
    });

    Ok(rows)
}

/// Runs all 4 AI SOTA-Overthrow benchmarks across all live OpenCL GPUs + Multicore CPU AVX2
/// and prints formatted Markdown tables.
pub fn run_and_print_sota_ai_benchmarks(quick_mode: bool) -> Result<SotaAiOverthrowReport, String> {
    let gpus = list_opencl_gpus();
    let (m_gemv, k_gemv, iters_gemv) = if quick_mode {
        (1024, 2048, 4)
    } else {
        (2048, 4096, 10)
    };
    let (prefix_len, query_len, gen_len) = if quick_mode {
        (512, 8, 4)
    } else {
        (1024, 8, 6)
    };
    let (mla_seq, iters_mla) = if quick_mode { (4096, 4) } else { (8192, 8) };
    let (ffn_d, ffn_h, iters_ffn) = if quick_mode {
        (1024, 4096, 4)
    } else {
        (2048, 8192, 8)
    };

    println!("==========================================================================================");
    println!("  VMem v5 Wave-3B — Multi-Fold (3x–100x+) SOTA AI/LLM Overthrow Live Hardware Benchmark");
    println!("==========================================================================================");
    println!(
        "Discovered OpenCL GPUs: {} | CPU Pool Threads: {}",
        gpus.len(),
        hyperram_vram::GemvPool::global().num_threads()
    );
    for (idx, g) in gpus.iter().enumerate() {
        println!(
            "  [GPU #{idx}] `{}` | Platform: `{}` | VRAM: {:.2} GiB | CUs: {} | Discrete: {}",
            g.device_name,
            g.platform_name,
            g.global_mem_bytes as f64 / (1024.0_f64).powi(3),
            g.compute_units,
            g.is_discrete
        );
    }

    // ------------------------------------------------------------------------
    // Breakthrough 1: Native Zero-Transcode 1.58-Bit Ternary & 2-Bit Execution
    // ------------------------------------------------------------------------
    let mut sub2bit_rows = Vec::new();
    for g in &gpus {
        sub2bit_rows.extend(bench_sub2bit_vs_int4_and_fp32(
            Some(g),
            m_gemv,
            k_gemv,
            iters_gemv,
        )?);
    }
    sub2bit_rows.extend(bench_sub2bit_vs_int4_and_fp32(
        None,
        m_gemv,
        k_gemv,
        iters_gemv,
    )?);

    println!(
        "\n### [Breakthrough 1] Native Zero-Transcode 1.58-Bit (`TQ1_0`) & 2-Bit GPU OpenCL + CPU `T-MAC` ({m_gemv} x {k_gemv})"
    );
    println!("| Device | Kernel / Representation | Footprint (MiB) | Bits/W | vs FP32 | Size vs INT4 | Time (ms) | Log. BW (GB/s) | Speedup vs INT4 | Cosine |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &sub2bit_rows {
        println!(
            "| {} | {} | {:.3} | {:.2} | {:.2}x | {:.2}x smaller | {:.4} | {:.2} | {:.2}x | {:.6} |",
            r.device_name,
            r.mode_name,
            r.footprint_bytes as f64 / (1024.0 * 1024.0),
            r.bits_per_weight,
            r.compression_vs_fp32,
            r.reduction_vs_int4,
            r.kernel_ms,
            r.logical_fp32_bw_gbps,
            r.speedup_vs_int4,
            r.cosine_vs_truth
        );
    }

    // ------------------------------------------------------------------------
    // Breakthrough 2: Radix-CoW Persistent 3-Tier Prefix KV-Cache
    // ------------------------------------------------------------------------
    let tmp_gguf = std::env::temp_dir().join(format!(
        "vmem_sota_bench_moe_{}.gguf",
        std::process::id()
    ));
    synthesize_demo_moe_engram_gguf(&tmp_gguf, 256, 4, 4, 4096)?;
    let gguf = GgufFile::open(&tmp_gguf)?;

    let mut radix_cow_rows = Vec::new();
    for g in &gpus {
        radix_cow_rows.extend(bench_radix_cow_3tier_prefill(
            &gguf,
            Some(g),
            prefix_len,
            query_len,
            gen_len,
        )?);
    }
    radix_cow_rows.extend(bench_radix_cow_3tier_prefill(
        &gguf,
        None,
        prefix_len,
        query_len,
        gen_len,
    )?);
    let _ = std::fs::remove_file(&tmp_gguf);

    println!(
        "\n### [Breakthrough 2] `Radix-CoW` 3-Tier Prefix KV-Cache (`VRAM <-> VirtualRamPool Exact CoW <-> FlashStream 2 MiB LeaFTL .fls`)"
    );
    println!("| Device | Prefill Tier Mode | Tokens | Prefill (ms) | Eff. Throughput (tok/s) | Speedup | 100% Exact Greedy | 8-Agent CoW Mult | FlashStream WAF |");
    println!("|---|---|---:|---:|---:|---:|:---:|---:|---:|");
    for r in &radix_cow_rows {
        println!(
            "| {} | {} | {} | {:.3} | {:.1} | {:.2}x | {} | {:.2}x | {:.3} |",
            r.device_name,
            r.mode_name,
            r.prompt_tokens,
            r.prefill_ms,
            r.effective_tok_per_sec,
            r.speedup_vs_uncached,
            if r.exact_greedy_token_match { "PASS" } else { "FAIL" },
            r.cow_ram_multiplier_8_agents,
            r.fls_waf
        );
    }

    // ------------------------------------------------------------------------
    // Breakthrough 3: Matrix-Absorbed MLA + Gated-DeltaNet O(1)-VRAM State
    // ------------------------------------------------------------------------
    let mut mla_deltanet_rows = Vec::new();
    for g in &gpus {
        mla_deltanet_rows.extend(bench_mla_and_deltanet_vs_mha(Some(g), mla_seq, iters_mla)?);
    }
    mla_deltanet_rows.extend(bench_mla_and_deltanet_vs_mha(None, mla_seq, iters_mla)?);

    println!(
        "\n### [Breakthrough 3] Matrix-Absorbed `MLA` (`DeepSeek-V3/R1`) + `Gated-DeltaNet` O(1)-VRAM State (`seq_len = {mla_seq}`, 32 Heads)"
    );
    println!("| Device | Attention Architecture | Context | KV / State Memory | Compression vs FP32 MHA | Kernel (ms) | Speedup | Cosine |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|");
    for r in &mla_deltanet_rows {
        println!(
            "| {} | {} | {} | {:.3} MiB | {:.2}x | {:.4} | {:.2}x | {:.6} |",
            r.device_name,
            r.mode_name,
            r.seq_len,
            r.kv_vram_bytes as f64 / (1024.0 * 1024.0),
            r.vram_compression_vs_fp32_mha,
            r.kernel_ms,
            r.speedup_vs_baseline,
            r.cosine_vs_truth
        );
    }

    // ------------------------------------------------------------------------
    // Breakthrough 4: CATS Dynamic SwiGLU Gate-Threshold Activation Sparsity
    // ------------------------------------------------------------------------
    let mut cats_swiglu_rows = Vec::new();
    for g in &gpus {
        cats_swiglu_rows.extend(bench_cats_sparse_swiglu_ffn(
            Some(g),
            ffn_d,
            ffn_h,
            iters_ffn,
        )?);
    }
    cats_swiglu_rows.extend(bench_cats_sparse_swiglu_ffn(None, ffn_d, ffn_h, iters_ffn)?);

    println!(
        "\n### [Breakthrough 4] `CATS` Dynamic `SwiGLU` Gate-Threshold Activation Sparsity (`d_model = {ffn_d}, ffn_dim = {ffn_h}`)"
    );
    println!("| Device | SwiGLU Execution Mode | Active Channels | Sparsity | Time (ms) | Speedup vs Dense INT4 | Speedup vs Dense FP32 | Cosine |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|");
    for r in &cats_swiglu_rows {
        println!(
            "| {} | {} | {}/{} | {:.1}% | {:.4} | {:.2}x | {:.2}x | {:.6} |",
            r.device_name,
            r.mode_name,
            r.active_channels,
            r.total_channels,
            r.sparsity_pct,
            r.kernel_ms,
            r.multiplicative_speedup_vs_dense_int4,
            r.total_speedup_vs_dense_fp32,
            r.cosine_vs_fp32_dense
        );
    }

    Ok(SotaAiOverthrowReport {
        sub2bit_rows,
        radix_cow_rows,
        mla_deltanet_rows,
        cats_swiglu_rows,
    })
}
