// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Integration tests for `hyperram-v3` verifying all 7 checkboxes end-to-end under strict
//! low-commit memory caps (`--test-threads=1`, peak commit delta `<= 64..96 MiB <= 140 MiB`).

use hyperram_jit_fusion::{FORBIDDEN_PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_READ};
use hyperram_profiler::ProfilerSession;

use crate::bench_amac_autotune::run_amac_suite;
use crate::bench_clickbench::run_clickbench_suite;
use crate::bench_dist_c::{run_dist_c_regime, DistCRegime};
use crate::bench_energy_sched::run_energy_sched_suite;
use crate::bench_faiss_duel::run_faiss_duel_suite;
use crate::bench_hypervram::{init_opencl_icds, run_hypervram_suite_with_gpus};
use crate::bench_jit_fusion::run_jit_fusion_suite;
use crate::common::SuiteMemGuard;

#[test]
fn test_01_dist_c_varpfor_conquers_fixed_split_plane() {
    let mut guard = SuiteMemGuard::enter("test_01_dist_c");
    let mut session = ProfilerSession::new();
    // 1,048,576 x u32 = 4.00 MiB logical (`<< 32 MiB` test budget)
    let n = 1_048_576;

    let rep1 = run_dist_c_regime(
        &mut guard,
        &mut session,
        DistCRegime::Skewed4To6BitOutliers,
        n,
        15,
    );
    assert_eq!(rep1.rows.len(), 5);
    let v2_split = &rep1.rows[1];
    let v3_varpfor = &rep1.rows[4];
    assert!(
        v3_varpfor.compression_ratio > v2_split.compression_ratio * 1.8,
        "VarWidthPfor ({:.2}x) must beat fixed 8+4 SplitPlanePfor ({:.2}x) on Dist C1",
        v3_varpfor.compression_ratio,
        v2_split.compression_ratio
    );
    assert!(rep1.varpfor_width_histogram[4] > 0);
    assert!(rep1.varpfor_width_histogram[5] > 0);
    assert!(rep1.varpfor_width_histogram[6] > 0);
    drop(rep1);

    let rep2 = run_dist_c_regime(
        &mut guard,
        &mut session,
        DistCRegime::MultiRegimeMixed0To12BitOutliers,
        n,
        15,
    );
    assert!(rep2.varpfor_width_histogram[0] > 0);
    assert!(rep2.varpfor_width_histogram[2] > 0);
    assert!(rep2.varpfor_width_histogram[4] > 0);
    assert!(rep2.varpfor_width_histogram[6] > 0);
    assert!(rep2.varpfor_width_histogram[8] > 0);
    assert!(rep2.varpfor_width_histogram[12] > 0);
    drop(rep2);
    drop(session);

    let peak_mib = guard.finish();
    assert!(peak_mib <= 64.0, "test_01 peak commit {peak_mib:.2} MiB > 64 MiB");
}

#[test]
fn test_02_jit_fusion_wx_and_multi_selectivity_exactness() {
    let mut guard = SuiteMemGuard::enter("test_02_jit_fusion");
    let mut session = ProfilerSession::new();
    // 524,288 rows (~2 MiB logical)
    let rep = run_jit_fusion_suite(&mut guard, &mut session, 524_288, 524_288, 15);
    assert_eq!(rep.wx_protect_groupby, PAGE_EXECUTE_READ);
    assert_eq!(rep.wx_protect_dot, PAGE_EXECUTE_READ);
    assert_ne!(rep.wx_protect_groupby, FORBIDDEN_PAGE_EXECUTE_READWRITE);
    assert_ne!(rep.wx_protect_dot, FORBIDDEN_PAGE_EXECUTE_READWRITE);
    assert_eq!(rep.groupby_rows.len(), 4);
    assert_eq!(rep.dot_rows.len(), 4);
    for r in &rep.groupby_rows {
        assert!(r.jit_1t.logical_gbps > 0.0 && r.jit_8t.logical_gbps > 0.0);
    }
    for r in &rep.dot_rows {
        assert!(r.jit_1t.logical_gbps > 0.0 && r.jit_8t.logical_gbps > 0.0);
    }
    drop(rep);
    drop(session);

    let peak_mib = guard.finish();
    assert!(peak_mib <= 64.0, "test_02 peak commit {peak_mib:.2} MiB > 64 MiB");
}

#[test]
fn test_03_amac_autotune_and_04_energy_scheduler() {
    let mut guard = SuiteMemGuard::enter("test_03_04_autonomy");

    let amac_rep = run_amac_suite(&mut guard);
    if amac_rep.analytic.l3_total_bytes < 10 * 1024 * 1024 {
        assert!(amac_rep.is_out_of_l3);
        assert!(amac_rep.optimal_group_width >= 2);
        assert!(amac_rep.empirical_mlp_speedup > 1.15);
    }
    drop(amac_rep);

    // 262,144 x u32 = 1.00 MiB logical -> ~5.2 MiB CodecCorpus build peak (`<< 32 MiB`)
    let energy_rep = run_energy_sched_suite(&mut guard, 262_144, 20);
    assert_eq!(energy_rep.points_selective.len(), 20);
    assert!(energy_rep.opt_min_edp.is_pareto_optimal);
    assert!(
        energy_rep.ski_rental_worst_ratio <= energy_rep.ski_rental_discrete_bound + 1e-6
    );
    assert!(
        energy_rep.ping_pong_hysteresis_switches <= energy_rep.ping_pong_stateless_switches,
        "Ski-Rental hysteresis must not switch more than stateless greedy"
    );
    drop(energy_rep);

    let peak_mib = guard.finish();
    assert!(peak_mib <= 64.0, "test_03_04 peak commit {peak_mib:.2} MiB > 64 MiB");
}

#[test]
fn test_05_clickbench_4_queries_bit_exact_and_compressed() {
    let mut guard = SuiteMemGuard::enter("test_05_clickbench");
    let mut session = ProfilerSession::new();
    // 204,800 rows = ~5.1 MiB Raw table (`<< 32 MiB`)
    let rep = run_clickbench_suite(&mut guard, &mut session, 204_800, 15);
    assert!(
        rep.raw_physical_bytes > rep.hyper_total_resident_bytes * 2,
        "Expected >2.0x whole-table resident RAM compression (Raw={} vs Hyper={})",
        rep.raw_physical_bytes,
        rep.hyper_total_resident_bytes
    );
    assert_eq!(rep.queries.len(), 4);
    assert!(rep.q1_matches > 0);
    assert!(rep.q3_matched_rows > 0 && rep.q3_total_response_ms > 0);
    assert!(rep.q4_result.count > 0);
    drop(rep);
    drop(session);

    let peak_mib = guard.finish();
    assert!(peak_mib <= 64.0, "test_05 peak commit {peak_mib:.2} MiB > 64 MiB");
}

#[test]
fn test_06_faiss_duel_iso_recall_ip_and_l2() {
    let mut guard = SuiteMemGuard::enter("test_06_faiss_duel");

    // 2,048 x 128-dim = 1.00 MiB FP32 across both InnerProduct and L2
    let (ip_res, l2_res) = run_faiss_duel_suite(&mut guard, 2_048, 48, 128, 16, 16, 16, 8);
    assert_eq!(ip_res.matched_tiers.len(), 4);
    assert_eq!(l2_res.matched_tiers.len(), 4);
    assert!(ip_res.matched_tiers[3].hyper_8plus4.metrics.recall_at_10 >= 0.98);
    assert!(l2_res.matched_tiers[3].hyper_8plus4.metrics.recall_at_10 >= 0.98);
    drop(ip_res);
    drop(l2_res);

    let peak_mib = guard.finish();
    assert!(
        peak_mib <= 64.0,
        "test_06 peak commit {peak_mib:.2} MiB > 64 MiB"
    );
}

#[test]
fn test_07_dual_gpu_hypervram_gemv_and_kv_attention() {
    if hyperram_vram::list_opencl_gpus().is_empty() {
        println!(
            "[CI Notice] No OpenCL GPU detected on runner; running CPU AVX2 verification only"
        );
        let gemv = hyperram_vram::run_gemv_suite(&[], 512, 1024, 4)
            .expect("CPU AVX2 GEMV verification must succeed");
        assert!(gemv.weight_compression_ratio > 7.0);
        assert!(gemv.cpu_avx2_fused_int4.cosine_sim_vs_fp32 > 0.999);
        let kv = hyperram_vram::run_kv_attention_suite(&[], 16, 16, 512, 128, 4)
            .expect("CPU AVX2 KV-Cache verification must succeed");
        assert!(kv.kv_compression_ratio > 7.0);
        assert!(kv.cpu_avx2_int4_kv.cosine_sim_vs_fp32 > 0.998);
        return;
    }
    let (gpus, _icd_mib) =
        init_opencl_icds().expect("Live OpenCL 1.2 Dual-GPU ICD init must succeed");
    let mut guard = SuiteMemGuard::enter("test_07_hypervram");

    // Dual-GPU OpenCL 1.2 GEMV (512 x 1024 = 2.0 MiB FP32) + MHA (seq=512) + GQA (seq=1024)
    let vram_rep = run_hypervram_suite_with_gpus(&mut guard, &gpus, 512, 1024, 512, 1024, 4)
        .expect("Live Dual-GPU OpenCL HyperVRAM integration test must succeed");
    assert!(
        !vram_rep.gpus.is_empty(),
        "Expected at least 1 OpenCL GPU"
    );
    assert!(vram_rep.gemv.weight_compression_ratio > 7.0);
    for g in &vram_rep.gemv.gpu_reports {
        assert!(g.gpu_hypervram_fused_int4.cosine_sim_vs_fp32 > 0.999);
    }
    for g in &vram_rep.kv_mha.gpu_reports {
        assert!(g.gpu_hypervram_int4_kv.cosine_sim_vs_fp32 > 0.998);
    }
    for g in &vram_rep.kv_gqa.gpu_reports {
        assert!(g.gpu_hypervram_int4_kv.cosine_sim_vs_fp32 > 0.998);
    }
    drop(vram_rep);
    drop(gpus);

    let peak_mib = guard.finish();
    assert!(
        peak_mib <= 96.0,
        "test_07 workload peak commit delta {peak_mib:.2} MiB > 96 MiB (<= 140 MiB cap)"
    );
}

#[test]
fn test_08_headless_zero_gpu_hypervram_fallback_never_panics() {
    let mut guard = SuiteMemGuard::enter("test_08_headless_hypervram");
    let rep = run_hypervram_suite_with_gpus(&mut guard, &[], 512, 1024, 512, 1024, 2)
        .expect("Headless zero-GPU HyperVRAM fallback must succeed without panicking");
    assert!(rep.gpus.is_empty());
    assert!(rep.gemv.gpu_reports.is_empty());
    assert!(rep.gemv.cpu_avx2_fused_int4.cosine_sim_vs_fp32 > 0.999);
    assert!(rep.kv_mha.cpu_avx2_int4_kv.cosine_sim_vs_fp32 > 0.998);
    assert!(rep.kv_gqa.cpu_avx2_int4_kv.cosine_sim_vs_fp32 > 0.998);
    let _ = guard.finish();
}
