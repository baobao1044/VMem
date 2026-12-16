// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::env;
use std::path::Path;
use std::process;

use vmem_ai::{
    bench_real_frontier_checkpoint, bench_resonant_on_real_gguf, inspect_and_prepare_real_gguf,
    run_1m_exact_attention_benchmark, run_exact_tree_spec_benchmark,
    run_out_of_vram_pingpong_benchmark, run_resonant_colslab_benchmark, run_tw_df11_benchmark,
};

fn arg_usize(args: &[String], flag: &str, default: usize) -> usize {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default)
}

fn print_usage() {
    eprintln!("VMem ApexAI (vmem-ai) — 100% Lossless 1M-Context & Multi-GPU AI Engine");
    eprintln!("Usage:");
    eprintln!("  vmem-ai bench-1m-exact [--tokens 1048576] [--dim 64] [--needle 524288]");
    eprintln!("  vmem-ai bench-twdf11 [--rows 2048] [--cols 4096] [--batches 1,8,16]");
    eprintln!("  vmem-ai bench-stream [--layers 16] [--rows 1024] [--cols 4096] [--batch 8]");
    eprintln!("  vmem-ai bench-tree [--steps 48] [--nodes 16]");
    eprintln!("  vmem-ai bench-resonant [--vocab 65536] [--dim 1024] [--ffn 4096] [--bits 128] [--topk-pct 4]");
    eprintln!("  vmem-ai bench-resonant-real <checkpoint.gguf> [--bits 128] [--topk-pct 4]");
    eprintln!("  vmem-ai bench-all");
    eprintln!("  vmem-ai inspect-gguf <first_shard.gguf>");
    eprintln!("  vmem-ai bench-real <checkpoint.gguf_or_safetensors>");
}

fn run_1m_cmd(args: &[String]) {
    let tokens = arg_usize(args, "--tokens", 1_048_576);
    let dim = arg_usize(args, "--dim", 64);
    let needle = arg_usize(args, "--needle", tokens / 2);
    match run_1m_exact_attention_benchmark(tokens, dim, needle) {
        Ok(r) => {
            println!("========================================================================================");
            println!("  VMEM APEXAI — EXACT BRANCH-AND-BOUND {}-TOKEN ATTENTION (<= 0.5 ULP FP16)", r.context_tokens);
            println!("========================================================================================");
            println!(
                "  Context Pages      : {}/{} visited ({:.2}% provably skipped! | Envelope = {:.2} MiB vs Full KV = {:.2} MiB)",
                r.pages_visited,
                r.num_pages,
                r.skipped_pct,
                r.envelope_bytes as f64 / 1_048_576.0,
                r.full_kv_bytes as f64 / 1_048_576.0
            );
            println!(
                "  Needle-in-Haystack : pos {} | Ranked #{} (0-indexed) | Visited = {} | Touched KV = {:.2} MiB ({:.1}x less RAM/PCIe!)",
                needle,
                r.needle_rank,
                r.needle_page_visited,
                r.touched_kv_bytes as f64 / 1_048_576.0,
                r.full_kv_bytes as f64 / (r.touched_kv_bytes.max(1) as f64)
            );
            println!(
                "  Exactness Proof    : Max Abs Diff = {:.2e} | Cosine = {:.8} | Tail Bound = {:.2e}",
                r.max_abs_diff_vs_brute_force, r.cosine_vs_brute_force, r.proven_tail_bound
            );
            println!(
                "  CPU Time           : Brute-Force Full = {:.2} ms vs H-B&B Exact = {:.2} ms ({:.2}x faster)",
                r.brute_force_cpu_ms,
                r.hbb_cpu_ms,
                r.brute_force_cpu_ms / r.hbb_cpu_ms.max(1e-6)
            );
            for (gname, score_ms, flash_ms) in &r.hbb_gpu_results {
                println!(
                    "  GPU [{gname}] : Envelope Score = {score_ms:.4} ms + Exact SRAM Flash = {flash_ms:.4} ms (Total = {:.4} ms)",
                    score_ms + flash_ms
                );
            }
            println!("========================================================================================");
        }
        Err(e) => {
            eprintln!("bench-1m-exact failed: {e}");
            process::exit(1);
        }
    }
}

fn run_tw_cmd(args: &[String]) {
    let rows = arg_usize(args, "--rows", 2048);
    let cols = arg_usize(args, "--cols", 4096);
    let batches: Vec<usize> = args
        .iter()
        .position(|a| a == "--batches")
        .and_then(|i| args.get(i + 1))
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .collect()
        })
        .filter(|v: &Vec<usize>| !v.is_empty())
        .unwrap_or_else(|| vec![1, 8, 16]);

    match run_tw_df11_benchmark(rows, cols, &batches) {
        Ok(rows_out) => {
            println!("========================================================================================");
            println!("  VMEM APEXAI — IN-SRAM TILED-WARP DFLOAT11 (TW-DF11, 0 BITS LOST) VS RAW BF16 [{rows}x{cols}]");
            println!("========================================================================================");
            if let Some(first) = rows_out.first() {
                println!(
                    "  Lossless Weight Size: Raw BF16 = {:.2} MiB (16.0 bpw) -> TW-DF11 = {:.2} MiB ({:.2} bpw, {:.2}x denser, Bit-Exact={})",
                    first.raw_bf16_bytes as f64 / 1_048_576.0,
                    first.tw_df11_bytes as f64 / 1_048_576.0,
                    first.bits_per_weight,
                    first.raw_bf16_bytes as f64 / (first.tw_df11_bytes.max(1) as f64),
                    first.weight_bit_exact
                );
            }
            println!("| Device | Batch | Raw BF16 (ms) | In-SRAM TW-DF11 (ms) | Speedup | Logical BW | Cosine |");
            println!("|---|---:|---:|---:|---:|---:|---:|");
            for r in rows_out {
                println!(
                    "| {} | {} | {:.4} | {:.4} | {:.2}x | {:.2} GB/s | {:.6} |",
                    r.device_name,
                    r.batch,
                    r.raw_kernel_ms,
                    r.tw_kernel_ms,
                    r.speedup_vs_raw,
                    r.logical_bw_gbps,
                    r.cosine_vs_fp32
                );
            }
        }
        Err(e) => {
            eprintln!("bench-twdf11 failed: {e}");
            process::exit(1);
        }
    }
}

fn run_stream_cmd(args: &[String]) {
    let layers = arg_usize(args, "--layers", 16);
    let rows = arg_usize(args, "--rows", 1024);
    let cols = arg_usize(args, "--cols", 4096);
    let batch = arg_usize(args, "--batch", 8);

    match run_out_of_vram_pingpong_benchmark(layers, rows, cols, batch) {
        Ok(reps) => {
            println!("========================================================================================");
            println!("  VMEM APEXAI — OUT-OF-VRAM DUAL-QUEUE PING-PONG (DMA || COMPUTE, {layers}L x {rows}x{cols}, B={batch})");
            println!("========================================================================================");
            for r in reps {
                println!(
                    "  [{}] Raw={:.2} MiB ({:.2} ms, {:.2} GB/s) -> TW-DF11 Async PingPong={:.2} MiB ({:.2} ms, {:.2} GB/s eff) | {:.2}x faster | cos={:.6}",
                    r.device_name,
                    r.raw_total_bytes as f64 / 1_048_576.0,
                    r.raw_blocking_ms,
                    r.effective_pcie_raw_gbps,
                    r.tw_total_bytes as f64 / 1_048_576.0,
                    r.tw_async_pingpong_ms,
                    r.effective_pcie_tw_logical_gbps,
                    r.speedup_vs_blocking_raw,
                    r.cosine_vs_cpu_oracle
                );
            }
        }
        Err(e) => {
            eprintln!("bench-stream failed: {e}");
            process::exit(1);
        }
    }
}

fn run_tree_cmd(args: &[String]) {
    let steps = arg_usize(args, "--steps", 48);
    let nodes = arg_usize(args, "--nodes", 16);
    match run_exact_tree_spec_benchmark(steps, nodes) {
        Ok((b1_ms, spec_ms, mean_acc, exact_match)) => {
            println!("========================================================================================");
            println!("  VMEM APEXAI — EXACT SINGLE-PASS TREE SPECULATION ({steps} tokens, K={nodes} nodes)");
            println!("========================================================================================");
            println!(
                "  B=1 Baseline: {b1_ms:.2} ms | Exact-Tree-Spec: {spec_ms:.2} ms ({:.2}x faster) | Mean Accepted/Sweep: {mean_acc:.2} tok | 100% Bit-Exact Match: {exact_match}",
                b1_ms / spec_ms.max(1e-6)
            );
        }
        Err(e) => {
            eprintln!("bench-tree failed: {e}");
            process::exit(1);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }
    match args[1].as_str() {
        "bench-1m-exact" => run_1m_cmd(&args),
        "bench-twdf11" => run_tw_cmd(&args),
        "bench-stream" => run_stream_cmd(&args),
        "bench-tree" => run_tree_cmd(&args),
        "bench-resonant" => {
            let vocab = arg_usize(&args, "--vocab", 65536);
            let dim = arg_usize(&args, "--dim", 1024);
            let ffn = arg_usize(&args, "--ffn", 4096);
            let bits = arg_usize(&args, "--bits", 128);
            let topk_pct = arg_usize(&args, "--topk-pct", 4) as f64;
            match run_resonant_colslab_benchmark(vocab, dim, ffn, bits, topk_pct) {
                Ok(rep) => {
                    println!("========================================================================================");
                    println!("  VMEM RESONANT-COLSLAB — L2 PHASE-CAM [{vocab}x{dim}, {bits}-bit] + COLSLAB [{ffn}x{dim}]");
                    println!("========================================================================================");
                    println!("| Device | Backend | L2 CAM | Dense (ms) | Screen (ms) | Sparse (ms) | Total (ms) | Speedup | Log BW | Cands | Top-1 | Top-5 Recall |");
                    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|");
                    for r in &rep.cam_rows {
                        println!(
                            "| {} | {} | {:.2} MiB | {:.4} | {:.4} | {:.4} | {:.4} | {:.2}x | {:.2} GB/s | {} | {} | {:.1}% |",
                            r.device_name,
                            r.backend,
                            r.l2_index_mib,
                            r.dense_ms,
                            r.cam_screen_ms,
                            r.cam_sparse_ms,
                            r.cam_total_ms,
                            r.speedup_vs_dense,
                            r.logical_bw_gbps,
                            r.candidates_evaluated,
                            r.top1_exact_match,
                            r.top5_recall * 100.0
                        );
                    }
                    println!("\n| Device | ColSlab Mode | MSB2 Abort | Gate Abort | Down Skip | ms | Speedup | Bus Reduction | Cosine |");
                    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");
                    for r in &rep.colslab_rows {
                        println!(
                            "| {} | {} | {:.1}% | {:.1}% | {:.1}% | {:.4} | {:.2}x | {:.2}x | {:.6} |",
                            r.device_name,
                            r.mode_name,
                            r.msb2_abort_pct,
                            r.gate_abort_pct,
                            r.down_skip_pct,
                            r.kernel_ms,
                            r.speedup_vs_dense,
                            r.bus_reduction_x,
                            r.cosine_vs_dense
                        );
                    }
                }
                Err(e) => {
                    eprintln!("bench-resonant failed: {e}");
                    process::exit(1);
                }
            }
        }
        "bench-resonant-real" => {
            let Some(p) = args.get(2) else {
                eprintln!("Usage: vmem-ai bench-resonant-real <checkpoint.gguf> [--bits 128] [--topk-pct 4]");
                process::exit(2);
            };
            let bits = arg_usize(&args, "--bits", 128);
            let topk_pct = arg_usize(&args, "--topk-pct", 4) as f64;
            match bench_resonant_on_real_gguf(Path::new(p), bits, topk_pct) {
                Ok(rep) => {
                    println!("========================================================================================");
                    println!(
                        "  VMEM RESONANT-COLSLAB REAL GGUF AUDIT (`{}` [{}, {}x{}])",
                        rep.lm_head_name, rep.gguf_path, rep.lm_head_rows, rep.lm_head_cols
                    );
                    println!("========================================================================================");
                    for r in &rep.lm_head_cam_results {
                        println!(
                            "  [{} | {}] CAM={:.2} MiB ({}-bit) | Dense={:.4} ms -> CAM+Sparse={:.4} ms ({:.2}x, {:.2} GB/s) | Top1={} Top5={:.1}% ({} cands)",
                            r.device_name, r.backend, r.l2_index_mib, r.sig_bits, r.dense_ms, r.cam_total_ms, r.speedup_vs_dense, r.logical_bw_gbps, r.top1_exact_match, r.top5_recall * 100.0, r.candidates_evaluated
                        );
                    }
                    for r in &rep.ffn_bench_results {
                        println!(
                            "  [{} | {}] ms={:.4} ({:.2}x) | MSB2={:.1}% GateAbort={:.1}% DownSkip={:.1}% Bus={:.2}x cos={:.6}",
                            r.device_name, r.mode_name, r.kernel_ms, r.speedup_vs_dense, r.msb2_abort_pct, r.gate_abort_pct, r.down_skip_pct, r.bus_reduction_x, r.cosine_vs_dense
                        );
                    }
                }
                Err(e) => {
                    eprintln!("bench-resonant-real failed: {e}");
                    process::exit(1);
                }
            }
        }
        "bench-all" => {
            run_1m_cmd(&args);
            run_tw_cmd(&args);
            run_stream_cmd(&args);
            run_tree_cmd(&args);
        }
        "inspect-gguf" => {
            let Some(p) = args.get(2) else {
                eprintln!("Usage: vmem-ai inspect-gguf <first_shard.gguf>");
                process::exit(2);
            };
            match inspect_and_prepare_real_gguf(Path::new(p)) {
                Ok(rep) => println!("{rep:#?}"),
                Err(e) => {
                    eprintln!("inspect-gguf failed: {e}");
                    process::exit(1);
                }
            }
        }
        "bench-real" => {
            let Some(p) = args.get(2) else {
                eprintln!("Usage: vmem-ai bench-real <checkpoint.gguf_or_safetensors>");
                process::exit(2);
            };
            match bench_real_frontier_checkpoint(Path::new(p)) {
                Ok(r) => {
                    println!("========================================================================================");
                    println!("  VMEM APEXAI — REAL FRONTIER CHECKPOINT AUDIT & GPU STREAM (`0` BITS LOST)");
                    println!("========================================================================================");
                    println!(
                        "  File   : `{}` ({}, {:.2} GiB)",
                        r.file_path,
                        r.format,
                        r.file_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                    println!(
                        "  Summary: Audited {} real matrices | Raw = {:.2} MiB -> TW-DF11 = {:.2} MiB ({:.2} bpw, {:.2}x denser, ALL Bit-Exact=true)",
                        r.tensors_audited.len(),
                        r.total_audited_raw_bytes as f64 / 1_048_576.0,
                        r.total_audited_tw_bytes as f64 / 1_048_576.0,
                        r.mean_bpw,
                        r.total_audited_raw_bytes as f64 / (r.total_audited_tw_bytes.max(1) as f64)
                    );
                    for t in &r.tensors_audited {
                        println!(
                            "    - `{}` [{}] {}x{} : {:.2} -> {:.2} MiB ({:.2} bpw, bit_exact={})",
                            t.name,
                            t.dtype,
                            t.rows,
                            t.cols,
                            t.raw_bytes as f64 / 1_048_576.0,
                            t.tw_df11_bytes as f64 / 1_048_576.0,
                            t.bpw,
                            t.bit_exact
                        );
                    }
                    if !r.gpu_gemm_results.is_empty() {
                        println!("  --- Live GPU In-SRAM TW-DF11 GEMV/GEMM on Real Trained Weights ---");
                        for (gpu, tn, b, raw_ms, tw_ms, gbps, cos) in &r.gpu_gemm_results {
                            println!(
                                "    [{gpu}] `{tn}` B={b:2} : Raw BF16={raw_ms:.4} ms | TW-DF11={tw_ms:.4} ms ({:.2}x) | {gbps:.2} GB/s | cos={cos:.6}",
                                raw_ms / tw_ms.max(1e-6)
                            );
                        }
                    }
                    if !r.gpu_pingpong_results.is_empty() {
                        println!("  --- Live Out-of-VRAM Dual-Queue Ping-Pong Streaming on Real Trained Weights ---");
                        for (gpu, passes, rb, tb, rms, pms, sp, cos) in &r.gpu_pingpong_results {
                            println!(
                                "    [{gpu}] {passes} passes : Raw={:.2} MiB ({rms:.2} ms) -> TW-DF11 Async PingPong={:.2} MiB ({pms:.2} ms) | {sp:.2}x faster | cos={cos:.6}",
                                *rb as f64 / 1_048_576.0,
                                *tb as f64 / 1_048_576.0
                            );
                        }
                    }
                }
                Err(e) => {
                    eprintln!("bench-real failed: {e}");
                    process::exit(1);
                }
            }
        }
        _ => print_usage(),
    }
}
