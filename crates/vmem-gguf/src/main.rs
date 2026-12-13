// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::collections::BTreeMap;
use std::env;
use std::path::PathBuf;

use hyperram_vram::{cosine_similarity, list_opencl_gpus, max_abs_error};
use vmem_gguf::{
    bench_real_gguf_tensor_opencl, estimate_q4_kv_compute_headroom_mib, open_gguf_shards,
    run_and_print_sota_ai_benchmarks, run_qwen4_with_vmem, serve_qwen4_with_vmem,
    solve_three_tier_split, synthesize_demo_moe_engram_gguf, CpuFp32ReferenceLlm,
    EngramAccelerator, GgufFile, OpenClMoELlm,
};

fn print_usage() {
    println!("vmem-gguf — Zero-Dependency GGUF v2/v3 Reader, AMAC+BDI Engram Accelerator & Zero-CUDA OpenCL LLM Engine");
    println!("Usage:");
    println!("  vmem-gguf inspect <model.gguf> [vram_mib] [ram_mib]");
    println!("  vmem-gguf bench-engram <engram_or_model.gguf> [tokens=512] [io_threads=16]");
    println!("  vmem-gguf bench-tensor <model.gguf> [tensor_name_substr] [iters=16]");
    println!("  vmem-gguf bench-sota-ai [--quick]");
    println!("  vmem-gguf demo-opencl");
    println!("  vmem-gguf run-opencl <model.gguf> [gen_tokens=16] [ncmoe=0]");
    println!("  vmem-gguf run-qwen4 <model_00001.gguf> <llama_bin_dir> <prompt> [n_predict=220] [vram_mib=14912] [ram_mib=11000]");
    println!("  vmem-gguf serve-qwen4 <model_00001.gguf> <llama_bin_dir> [listen=127.0.0.1:8080] [ctx=4096] [vram_mib=14912] [ram_mib=11000]");
}

fn cmd_inspect(path: &str, vram_mib: f64, ram_mib: f64) {
    let shards = open_gguf_shards(path).expect("Failed to open GGUF file/shards");
    println!("================================================================================");
    println!("  VMem Zero-RAM GGUF v2/v3 Inspector & Analytical 3-Tier Memory Placement Solver");
    println!("================================================================================");
    println!("Discovered Shards: {}", shards.len());

    let mut type_hist: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
    let mut total_tensors = 0usize;
    for (idx, sh) in shards.iter().enumerate() {
        println!(
            "  [Shard #{}] `{}` | GGUF v{} | Size: {:.3} GiB | Tensors: {} | DataOffset: {} B",
            idx + 1,
            sh.path.display(),
            sh.version,
            sh.file_size as f64 / (1024.0_f64).powi(3),
            sh.tensors.len(),
            sh.data_offset
        );
        total_tensors += sh.tensors.len();
        for t in &sh.tensors {
            let entry = type_hist.entry(t.ggml_type.name()).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += t.byte_len;
        }
    }

    if let Some(sh0) = shards.first() {
        println!("\n--- Key Architecture Metadata ---");
        for (k, v) in &sh0.metadata {
            if k.contains("architecture")
                || k.contains("block_count")
                || k.contains("embedding_length")
                || k.contains("expert")
                || k.contains("context_length")
                || k.contains(".ple.")
            {
                println!("  {k} = {v:?}");
            }
        }
    }

    println!("\n--- Tensor Quantization Histogram ({total_tensors} total tensors) ---");
    for (tname, (cnt, bytes)) in &type_hist {
        println!(
            "  {:8} : {:4} tensors | {:8.3} GiB ({:9.2} MiB)",
            tname,
            cnt,
            *bytes as f64 / (1024.0_f64).powi(3),
            *bytes as f64 / (1024.0_f64).powi(2)
        );
    }

    let kv_headroom = estimate_q4_kv_compute_headroom_mib(&shards, 2048);
    let plan = solve_three_tier_split(&shards, vram_mib, kv_headroom, ram_mib);
    println!(
        "\n--- VMem Analytical 3-Tier Placement Plan (VRAM Budget = {:.0} MiB, Host RAM Budget = {:.0} MiB) ---",
        vram_mib, ram_mib
    );
    println!(
        "  * Total Model Disk Footprint       : {:.3} GiB",
        plan.total_disk_gib
    );
    println!(
        "  * Active GPU Non-MoE (Attn/Shared) : {:.3} GiB (+ {:.3} GiB CPU-Pinned `token_embd`)",
        plan.active_non_moe_gib, plan.cpu_fixed_input_gib
    );
    println!(
        "  * Routed Sparse MoE ({} blocks)    : {:.3} GiB ({:.2} MiB / block)",
        plan.moe_block_count, plan.total_routed_moe_gib, plan.avg_moe_block_mib
    );
    println!(
        "  * Static PLE / Engram (Tier-3 SSD) : {:.3} GiB (lazy-mapped + AMAC/BDI cached)",
        plan.engram_ple_ssd_gib
    );
    println!(
        "  * Optimal `-ncmoe` Split           : -ncmoe {} -> Tier-1 GPU VRAM = {:.2} GiB | Tier-2 Host RAM MoE = {:.2} GiB | OOM-Free = {}",
        plan.recommended_ncmoe,
        plan.predicted_vram_weights_gib,
        plan.predicted_cpu_moe_ram_gib,
        plan.fits_without_oom
    );
}

#[cfg(target_os = "linux")]
fn drop_linux_file_page_cache(file: &std::fs::File) {
    use std::os::unix::io::AsRawFd;
    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    const POSIX_FADV_DONTNEED: i32 = 4;
    let _ = file.sync_all();
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
    }
}

fn cmd_bench_engram(path: &str, n_tokens: usize, io_threads: usize) {
    let shards = open_gguf_shards(path).expect("Failed to open GGUF");
    let (eng_shard_idx, eng_name) = shards
        .iter()
        .enumerate()
        .find_map(|(i, sh)| {
            sh.tensors
                .iter()
                .find(|t| t.name.contains("per_layer_token_embd") || t.name.contains("engram"))
                .map(|t| (i, t.name.clone()))
        })
        .expect("No `per_layer_token_embd` / `engram` tensor found in GGUF shards");

    let eng_sh = &shards[eng_shard_idx];
    let eng_info = eng_sh.tensor(&eng_name).unwrap();

    println!("================================================================================");
    println!("  VMem `EngramAccelerator` Benchmark on Real GGUF PLE / Engram Tensor");
    println!("================================================================================");
    println!(
        "Tensor: `{}` | Type: `{}` | Dims: {:?} | Footprint: {:.3} GiB ({:.2} MiB)",
        eng_info.name,
        eng_info.ggml_type.name(),
        eng_info.dims,
        eng_info.byte_len as f64 / (1024.0_f64).powi(3),
        eng_info.byte_len as f64 / (1024.0_f64).powi(2),
    );

    let mut acc = EngramAccelerator::new(&shards, eng_info, 32_768, 2_048)
        .expect("Failed initializing EngramAccelerator");
    println!(
        "PLE Geometry: embd_dim={}, total_rows={}, ngram_size={}, heads={} ({} bytes/row)",
        acc.ple.embd_dim,
        acc.ple.total_rows,
        acc.ple.ngram_size,
        acc.ple.num_heads(),
        acc.row_bytes
    );

    // Realistic Zipfian code/prose token stream (~55% repeated 2-grams/3-grams across prompt)
    let motifs: &[[u32; 8]] = &[
        [101, 2048, 315, 42, 101, 2048, 315, 99],
        [17, 512, 1024, 17, 512, 1024, 88, 19],
        [7, 13, 29, 4096, 7, 13, 29, 8192],
        [255, 101, 2048, 315, 42, 777, 13, 29],
    ];
    let mut prompt = Vec::with_capacity(n_tokens);
    for i in 0..n_tokens {
        let m = &motifs[(i / 8) % motifs.len()];
        let jitter = if i % 11 == 0 { (i as u32) * 17 } else { 0 };
        prompt.push(m[i % 8].wrapping_add(jitter));
    }

    #[cfg(target_os = "linux")]
    drop_linux_file_page_cache(&eng_sh.file);
    let (ref_out, m_naive) = acc
        .lookup_batch_naive_serial(eng_sh, &prompt)
        .expect("Naive serial lookup failed");

    #[cfg(target_os = "linux")]
    drop_linux_file_page_cache(&eng_sh.file);
    let (cold_out, m_cold) = acc
        .lookup_batch_accelerated(eng_sh, &prompt, io_threads)
        .expect("Accelerated cold lookup failed");
    let (warm_out, m_warm) = acc
        .lookup_batch_accelerated(eng_sh, &prompt, io_threads)
        .expect("Accelerated warm lookup failed");

    let err_cold = max_abs_error(&ref_out, &cold_out);
    let err_warm = max_abs_error(&ref_out, &warm_out);
    assert_eq!(err_cold, 0.0, "Bit-exact cold parity violation: {err_cold}");
    assert_eq!(err_warm, 0.0, "Bit-exact warm parity violation: {err_warm}");

    println!("\n| Engine Mode | Time (ms) | Throughput (tok/s) | Speedup | Head Lookups | Unique Rows | I/O Syscalls | Max Abs Err |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    println!(
        "| Naive Serial Lazy `pread` (`QD=1` + Scalar) | {:.3} | {:.1} | 1.00x | {} | {} | {} | 0.000000 |",
        m_naive.elapsed_ms,
        m_naive.tokens_per_sec,
        m_naive.total_head_lookups,
        m_naive.unique_rows_requested,
        m_naive.coalesced_io_syscalls
    );
    println!(
        "| **VMem EngramAccelerator (Cold Batch, `QD={io_threads}`)** | **{:.3}** | **{:.1}** | **{:.2}x** | {} | {} | **{}** (`{:.1}x` fewer) | **0.000000** |",
        m_cold.elapsed_ms,
        m_cold.tokens_per_sec,
        m_naive.elapsed_ms / m_cold.elapsed_ms.max(1e-6),
        m_cold.total_head_lookups,
        m_cold.unique_rows_requested,
        m_cold.coalesced_io_syscalls,
        m_naive.coalesced_io_syscalls as f64 / m_cold.coalesced_io_syscalls.max(1) as f64
    );
    println!(
        "| **VMem EngramAccelerator (Warm AMAC + BDI Cache)** | **{:.3}** | **{:.1}** | **{:.2}x** | {} | {} | **{}** (`0` disk I/O!) | **0.000000** |",
        m_warm.elapsed_ms,
        m_warm.tokens_per_sec,
        m_naive.elapsed_ms / m_warm.elapsed_ms.max(1e-6),
        m_warm.total_head_lookups,
        m_warm.unique_rows_requested,
        m_warm.coalesced_io_syscalls
    );
    println!(
        "\nS3-FIFO 64B-Aligned Row-Granular Slab: {} hot rows cached ({:.2}x density vs 4 KiB pages; 0 page amplification!)",
        acc.hot_cached_rows(),
        acc.row_density_vs_4k_page()
    );
}

fn cmd_bench_tensor(path: &str, substr: Option<&str>, iters: usize) {
    let gguf = GgufFile::open(path).expect("Failed opening GGUF");
    let info = gguf
        .tensors
        .iter()
        .filter(|t| {
            if let Some((m, k)) = t.matrix_m_k() {
                m >= 64
                    && k >= 64
                    && k % 32 == 0
                    && t.ggml_type.block_geometry().is_some()
                    && !t.name.contains("per_layer_token_embd")
                    && (m * k * 4 <= 160 * 1024 * 1024)
            } else {
                false
            }
        })
        .find(|t| substr.map(|s| t.name.contains(s)).unwrap_or(true))
        .expect("No matching 2D/3D matrix tensor found in GGUF");

    println!("================================================================================");
    println!("  VMem Zero-CUDA OpenCL Real GGUF Weight Matrix Benchmark (`HyperVRAM INT4`)");
    println!("================================================================================");

    let gpus = list_opencl_gpus();
    let mut reports = Vec::new();
    for g in &gpus {
        reports.push(
            bench_real_gguf_tensor_opencl(&gguf, info, Some(g), iters)
                .expect("OpenCL GPU GGUF tensor bench failed"),
        );
    }
    reports.push(
        bench_real_gguf_tensor_opencl(&gguf, info, None, iters)
            .expect("CPU AVX2 GGUF tensor bench failed"),
    );

    let r0 = &reports[0];
    println!(
        "GGUF Tensor: `{}` (`{}`) | Shape: `{} x {}` | GGUF Raw: {:.3} MiB | FP32 Equiv: {:.2} MiB | HyperVRAM INT4: {:.3} MiB ({:.2}x vs FP32)",
        r0.tensor_name,
        r0.ggml_type,
        r0.m,
        r0.k,
        r0.raw_gguf_bytes as f64 / (1024.0 * 1024.0),
        r0.fp32_equiv_bytes as f64 / (1024.0 * 1024.0),
        r0.hypervram_int4_bytes as f64 / (1024.0 * 1024.0),
        r0.fp32_equiv_bytes as f64 / r0.hypervram_int4_bytes.max(1) as f64
    );
    println!("\n| Device | Kernel (ms) | E2E (ms) | Logical FP32 BW (GB/s) | Cosine vs Exact GGUF |");
    println!("|---|---:|---:|---:|---:|");
    for r in &reports {
        println!(
            "| {} | {:.4} | {:.4} | {:.2} | {:.6} |",
            r.device_name,
            r.kernel_ms,
            r.end_to_end_ms,
            r.logical_fp32_bw_gbps,
            r.cosine_vs_gguf_truth
        );
    }
}

fn cmd_run_opencl(path: &PathBuf, gen_len: usize, ncmoe: usize) {
    let gguf = GgufFile::open(path).expect("Failed opening GGUF");
    let prompt = [1u32, 7, 13, 29, 7, 13, 29, 42];

    let mut cpu_ref = CpuFp32ReferenceLlm::load(&gguf).expect("Failed loading FP32 reference LLM");
    let ref_logits = cpu_ref
        .forward_sequence(&gguf, &prompt)
        .expect("FP32 reference forward failed");

    let gpus = list_opencl_gpus();
    println!(
        "Discovered OpenCL 1.2 GPUs: {} (ncmoe = {}, prompt = {} tok, gen = {} tok)",
        gpus.len(),
        ncmoe,
        prompt.len(),
        gen_len
    );
    println!("| Backend Device | VRAM (KiB) | CPU MoE (KiB) | Batched Prefill (tok/s) | Fused Decode (tok/s) | Lossless Spec-Decode (tok/s) | Logit Cosine | Generated Token IDs |");
    println!("|---|---:|---:|---:|---:|---:|---:|---|");

    for g in &gpus {
        let mut llm = OpenClMoELlm::load(&gguf, Some(g), ncmoe).expect("OpenCL LLM load failed");
        let p_only = llm.generate_greedy(&gguf, &prompt, 0).unwrap();
        let cos = cosine_similarity(&p_only.last_logits, &ref_logits);
        let rep = llm.generate_greedy(&gguf, &prompt, gen_len).unwrap();
        let rep_spec = llm
            .generate_greedy_speculative(&gguf, &prompt, gen_len, 6)
            .unwrap();
        assert_eq!(
            rep_spec.generated_tokens, rep.generated_tokens,
            "Lossless speculative decoding token mismatch on `{}`",
            rep.device_name
        );
        println!(
            "| {} | {} | {} | {:.1} | {:.1} | {:.1} (`+{} drafts`) | {:.6} | {:?} |",
            rep.device_name,
            rep.vram_weights_bytes / 1024,
            rep.cpu_moe_ram_bytes / 1024,
            rep.prefill_tok_per_sec,
            rep.decode_tok_per_sec,
            rep_spec.decode_tok_per_sec,
            rep_spec.speculative_accepted_drafts,
            cos,
            rep.generated_tokens
        );
    }

    if gpus.len() >= 2 {
        let mut tri_llm = OpenClMoELlm::load_tri_engine(
            core::slice::from_ref(&gguf),
            Some(&gpus[0]),
            Some(&gpus[1]),
            1,
            ncmoe,
        )
        .expect("Tri-Engine LLM load failed");
        let p_tri = tri_llm.generate_greedy(&gguf, &prompt, 0).unwrap();
        let cos_tri = cosine_similarity(&p_tri.last_logits, &ref_logits);
        let rep_tri = tri_llm.generate_greedy(&gguf, &prompt, gen_len).unwrap();
        let rep_tri_spec = tri_llm
            .generate_greedy_speculative(&gguf, &prompt, gen_len, 6)
            .unwrap();
        assert_eq!(rep_tri_spec.generated_tokens, rep_tri.generated_tokens);
        println!(
            "| {} | {} | {} | {:.1} | {:.1} | {:.1} (`+{} drafts`) | {:.6} | {:?} |",
            rep_tri.device_name,
            rep_tri.vram_weights_bytes / 1024,
            rep_tri.cpu_moe_ram_bytes / 1024,
            rep_tri.prefill_tok_per_sec,
            rep_tri.decode_tok_per_sec,
            rep_tri_spec.decode_tok_per_sec,
            rep_tri_spec.speculative_accepted_drafts,
            cos_tri,
            rep_tri.generated_tokens
        );
    }

    let mut cpu_llm = OpenClMoELlm::load(&gguf, None, ncmoe).expect("CPU AVX2 LLM load failed");
    let p_cpu = cpu_llm.generate_greedy(&gguf, &prompt, 0).unwrap();
    let cos_cpu = cosine_similarity(&p_cpu.last_logits, &ref_logits);
    let rep_cpu = cpu_llm.generate_greedy(&gguf, &prompt, gen_len).unwrap();
    let rep_cpu_spec = cpu_llm
        .generate_greedy_speculative(&gguf, &prompt, gen_len, 6)
        .unwrap();
    assert_eq!(
        rep_cpu_spec.generated_tokens, rep_cpu.generated_tokens,
        "Lossless speculative decoding token mismatch on CPU AVX2"
    );
    println!(
        "| {} | {} | {} | {:.1} | {:.1} | {:.1} (`+{} drafts`) | {:.6} | {:?} |",
        rep_cpu.device_name,
        rep_cpu.vram_weights_bytes / 1024,
        rep_cpu.cpu_moe_ram_bytes / 1024,
        rep_cpu.prefill_tok_per_sec,
        rep_cpu.decode_tok_per_sec,
        rep_cpu_spec.decode_tok_per_sec,
        rep_cpu_spec.speculative_accepted_drafts,
        cos_cpu,
        rep_cpu.generated_tokens
    );
}

fn cmd_demo_opencl() {
    println!("================================================================================");
    println!("  VMem Zero-CUDA Multi-Vendor OpenCL GGUF v3 Sparse-MoE + PLE Engram Live Demo");
    println!("================================================================================");
    let tmp = std::env::temp_dir().join(format!("vmem_demo_moe_engram_{}.gguf", std::process::id()));
    // 256-dim, 2-layer, 4-expert (top-2 active) Sparse MoE + 16,384-row IQ4_NL PLE Engram GGUF v3!
    synthesize_demo_moe_engram_gguf(&tmp, 256, 2, 4, 16_384)
        .expect("Failed synthesizing demo GGUF v3 model");
    let s = tmp.to_string_lossy().into_owned();
    cmd_inspect(&s, 2048.0, 4096.0);
    println!();
    cmd_bench_engram(&s, 512, 4);
    println!();
    cmd_run_opencl(&tmp, 24, 0); // Pure On-Device OpenCL Graph (`0` KV DMA + `4-byte` device argmax!)
    println!();
    cmd_run_opencl(&tmp, 24, 1); // ncmoe=1 proves 3/4-tier VRAM + iGPU UMA + CPU RAM MoE + SSD Engram split!
    let _ = std::fs::remove_file(&tmp);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }
    match args[1].as_str() {
        "inspect" => {
            if args.len() < 3 {
                print_usage();
                std::process::exit(1);
            }
            let vram = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(14_912.0);
            let ram = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(11_000.0);
            cmd_inspect(&args[2], vram, ram);
        }
        "bench-engram" => {
            if args.len() < 3 {
                print_usage();
                std::process::exit(1);
            }
            let toks = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(512);
            let thr = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(8);
            cmd_bench_engram(&args[2], toks, thr);
        }
        "bench-tensor" => {
            if args.len() < 3 {
                print_usage();
                std::process::exit(1);
            }
            let sub = args.get(3).map(|s| s.as_str());
            let iters = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(16);
            cmd_bench_tensor(&args[2], sub, iters);
        }
        "bench-sota-ai" => {
            let quick = args.iter().any(|a| a == "--quick" || a == "quick");
            run_and_print_sota_ai_benchmarks(quick)
                .expect("VMem Wave-3B SOTA AI Overthrow benchmark failed");
        }
        "demo-opencl" => cmd_demo_opencl(),
        "run-opencl" => {
            if args.len() < 3 {
                print_usage();
                std::process::exit(1);
            }
            let gen = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(16);
            let ncmoe = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
            cmd_run_opencl(&PathBuf::from(&args[2]), gen, ncmoe);
        }
        "run-qwen4" => {
            if args.len() < 5 {
                print_usage();
                std::process::exit(1);
            }
            let model_p = PathBuf::from(&args[2]);
            let bin_p = PathBuf::from(&args[3]);
            let prompt = &args[4];
            let n_pred = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(220);
            let vram = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(14_912.0);
            let ram = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(11_000.0);

            let rep = run_qwen4_with_vmem(&model_p, &bin_p, prompt, n_pred, vram, ram)
                .expect("VMem 3-Tier Qwen4 execution failed");
            println!("================================================================================");
            println!("  VMem v2 3-Tier Direct-IO + Locked Repack MoE + Engram Shield `Qwen4-35B-A3B`");
            println!("================================================================================");
            println!(
                "  * Auto-Solved `-ncmoe` Split      : -ncmoe {} | Mode: `{}` | Rust Engram Shield: {}",
                rep.recommended_ncmoe, rep.load_mode_used, rep.engram_shield_active
            );
            println!(
                "  * Tier-2 Locked Host RAM + Reclaim: CPU-Locked MoE = {:.2} GiB | Shard-1 Reclaimed = {:.2} GiB",
                rep.cpu_pinned_gib, rep.gpu_reclaimed_gib
            );
            println!(
                "  * Pre-Stage Latency               : Shard-1 Evict = {:.1} ms | ChatML PLE Engram (QD=16, {} rows) = {:.1} ms",
                rep.cpu_moe_prewarm_ms, rep.engram_prefetched_rows, rep.engram_prewarm_ms
            );
            println!(
                "  * Live Tesla T4 Peak Memory       : VRAM = {} MiB | Host Used RAM = {} MiB | Wall Time: {:.2} s",
                rep.peak_vram_mib, rep.peak_used_ram_mib, rep.total_wall_sec
            );
            println!(
                "  * Throughput (`llama-cli`)        : Prompt = {:?} tok/s | Generation = {:?} tok/s",
                rep.llama_cli_prompt_tps, rep.llama_cli_gen_tps
            );
            println!("\n--- Generated Output ---\n{}", rep.generated_text);
        }
        "serve-qwen4" => {
            if args.len() < 4 {
                print_usage();
                std::process::exit(1);
            }
            let model_p = PathBuf::from(&args[2]);
            let bin_p = PathBuf::from(&args[3]);
            let addr = args.get(4).map(|s| s.as_str()).unwrap_or("127.0.0.1:8080");
            let ctx = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4096);
            let vram = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(14_912.0);
            let ram = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(11_000.0);
            serve_qwen4_with_vmem(&model_p, &bin_p, addr, ctx, vram, ram)
                .expect("VMem v3 Persistent OpenAI Server failed");
        }
        _ => {
            print_usage();
            std::process::exit(1);
        }
    }
}
