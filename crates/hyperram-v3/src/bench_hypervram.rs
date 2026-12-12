// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Sub-Suite 7 (`bench-hypervram` — Checkbox 7):
//! Real Dual-GPU OpenCL 1.2 `HyperVRAM` — Fused `INT4` GEMV & Compressed LLM `KV-Cache`
//! Flash-Decoding Attention on BOTH `AMD Radeon (TM) 520 (2.00 GiB GDDR5 VRAM)` AND
//! `Intel(R) UHD Graphics 620` + `CPU AVX2+FMA3`.
//!
//! Workloads executed sequentially with strict `drop()` between each:
//! - **Workload A**: LLM Decode Matrix `2048 x 4096` (`32.00 MiB` FP32 -> `4.53 MiB` Group-32 INT4):
//!   `GPU FP32 GEMV` vs `GPU Unfused Dequant+GEMV` vs **`HyperVRAM Fused INT4 GEMV`** vs `CPU AVX2`.
//! - **Workload B1**: Compressed INT4 KV-Cache Flash-Decoding (`MHA: 16 Q/16 KV heads, seq=2048, dim=128`).
//! - **Workload B2**: Compressed INT4 KV-Cache Flash-Decoding (`GQA: 16 Q/4 KV heads, seq=4096, dim=128`).

use hyperram_profiler::query_process_os_snapshot;
use hyperram_vram::{
    format_gemv_report, format_kv_attention_report, list_opencl_gpus, run_gemv_suite,
    run_kv_attention_suite, GemvSuiteReport, GpuInfo, KvAttentionSuiteReport,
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
pub struct HyperVramFullReport {
    pub gpus: Vec<GpuInfo>,
    pub gemv: GemvSuiteReport,
    pub kv_mha: KvAttentionSuiteReport,
    pub kv_gqa: KvAttentionSuiteReport,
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

    // Workload B2: GQA Compressed KV-Cache Flash-Decoding (16 Q / 4 KV heads, dim=128)
    let kv_gqa = run_kv_attention_suite(gpus, 16, 4, gqa_seq, 128, iters)?;
    guard.sample("HyperVRAM KV-Cache GQA complete");

    Ok(HyperVramFullReport {
        gpus: gpus.to_vec(),
        gemv,
        kv_mha,
        kv_gqa,
    })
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
        let sp = g.gpu_fp32_kv.kernel_ms / g.gpu_hypervram_int4_kv.kernel_ms.max(1e-9);
        println!(
            "  -> [{}] GQA seq={} Flash-Decoding Speedup: {:.2}x vs GPU FP32 KV (Cosine = {:.6})",
            g.gpu.device_name,
            rep.kv_gqa.seq_len,
            sp,
            g.gpu_hypervram_int4_kv.cosine_sim_vs_fp32
        );
    }
}

pub fn run() {
    println!("================================================================================");
    println!("  [CHECKBOX 7] `bench-hypervram` — Real OpenCL HyperVRAM (Fused INT4 GEMV & KV-Cache)");
    println!("================================================================================");
    let (gpus, _icd_mib) = init_opencl_icds().unwrap_or_else(|e| {
        eprintln!("  [Headless Fallback] OpenCL init note ({e}); executing CPU AVX2+FMA3 suite.");
        (Vec::new(), 0.0)
    });
    if gpus.is_empty() {
        println!(
            "\n--- [Headless / Zero-GPU Fallback] 0 OpenCL GPUs detected — executing CPU AVX2+FMA3 HyperVRAM Suite ---"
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
        let mut guard_b2 = SuiteMemGuard::enter("bench-hypervram [Workload B2: KV GQA seq=4096]");
        let kv_gqa = run_kv_attention_suite(&gpus, 16, 4, 4096, 128, 12)
            .expect("Workload B2 Dual-GPU GQA seq=4096 failed");
        guard_b2.sample("Workload B2 KV GQA seq=4096");
        println!("\n{}", format_kv_attention_report(&kv_gqa));
        for g in &kv_gqa.gpu_reports {
            let sp = g.gpu_fp32_kv.kernel_ms / g.gpu_hypervram_int4_kv.kernel_ms.max(1e-9);
            println!(
                "  -> [{}] GQA seq=4096 Flash-Decoding Speedup: {:.2}x vs GPU FP32 KV (Cosine = {:.6})",
                g.gpu.device_name, sp, g.gpu_hypervram_int4_kv.cosine_sim_vs_fp32
            );
        }
        drop(kv_gqa);
        let _ = guard_b2.finish();
    }

    drop(gpus);
}
