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
use crate::bench_sota_duel::{
    run_sota_duel_suite, AlpResidualBackend, HyperAlpHomomorphic, HyperSymbolOrderPreservingJit,
};
use crate::common::{SplitMix64, SuiteMemGuard};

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
    assert_eq!(
        rep.hyper_total_resident_bytes, rep.hyper_core_compressed_bytes,
        "Zero-Aux ClickBench v5 must have 0 B duplicate auxiliary projection bloat!"
    );
    assert!(
        (rep.raw_physical_bytes as f64) > (rep.hyper_total_resident_bytes as f64) * 3.0,
        "Expected >3.0x whole-table Zero-Aux resident RAM compression (Raw={} vs Hyper={})",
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
    assert!(ip_res.matched_tiers[3].hyper_v4.metrics.recall_at_10 >= 0.98);
    assert!(l2_res.matched_tiers[3].hyper_v4.metrics.recall_at_10 >= 0.98);
    assert!(ip_res.v4_pure_rabitq_code_compression >= 31.9);
    assert!(l2_res.v4_pure_rabitq_code_compression >= 31.9);
    assert!(!ip_res.nprobe_sweep.is_empty());
    assert!(!l2_res.nprobe_sweep.is_empty());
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
    assert!(vram_rep.v5_showcase.w4a8_g32_cosine_sim > 0.999);
    assert!(vram_rep.v5_showcase.w4a8_cosine_sim > 0.998);
    assert!(vram_rep.v5_showcase.tmac_2b_compression_ratio > 14.0);
    assert!(vram_rep.v5_showcase.tmac_1p58b_compression_ratio > 14.0);
    assert!(vram_rep.v5_showcase.quest_skipped_pct >= 85.0);
    assert!(vram_rep.v5_showcase.quest_cosine_sim > 0.985);
    assert!(vram_rep.v5_showcase.fwht_kivi_qjl_compression_ratio >= 13.8);
    assert!(vram_rep.v5_showcase.fwht_kivi_qjl_cosine_sim > 0.980);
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
    assert!(rep.v5_showcase.w4a8_g32_cosine_sim > 0.999);
    assert!(rep.v5_showcase.w4a8_cosine_sim > 0.998);
    assert!(rep.v5_showcase.quest_skipped_pct >= 85.0);
    assert!(rep.v5_showcase.fwht_kivi_qjl_compression_ratio >= 13.8);
    let _ = guard.finish();
}

#[test]
fn test_09_sota_duel_alp_and_fsst_homomorphic_overthrow_and_edge_cases() {
    let mut guard = SuiteMemGuard::enter("test_09_sota_duel");
    let mut session = ProfilerSession::new();

    // 1. End-to-end SOTA duel suite (262,144 ALP f64 rows + 204,800 FSST URL rows)
    let rep = run_sota_duel_suite(&mut guard, &mut session, 262_144, 204_800, 15);
    assert_eq!(rep.queries.len(), 6);
    assert!(
        rep.hyper_alp_bytes < rep.alp_sota_bytes,
        "HyperAlpHomomorphic ({}) must compress tighter than flat AlpF64Column ({}) on drifting telemetry",
        rep.hyper_alp_bytes,
        rep.alp_sota_bytes
    );
    assert!(rep.hyper_alp_sloped_blocks > 0);
    assert!(
        rep.hyper_sym_bytes * 4 < rep.fsst_sota_bytes,
        "HyperSymbolOrderPreservingJit ({}) must be >4x smaller than FsstSymbolColumn ({})",
        rep.hyper_sym_bytes,
        rep.fsst_sota_bytes
    );
    let host_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let min_8t = if host_cpus <= 4 { 0.80 } else { 1.25 };
    for q in &rep.queries {
        assert!(
            q.speedup_1t > 1.5 && q.speedup_8t > min_8t,
            "Query {} expected clear speedup over {}, got 1T={:.2}x, 8T={:.2}x",
            q.query_id,
            q.sota_name,
            q.speedup_1t,
            q.speedup_8t
        );
    }
    drop(rep);

    // 2. Explicit `SimdForSlopeArray` (`256`-tuple `FOR + Slope_Q8`) backend + IEEE-754 special values
    assert!(HyperAlpHomomorphic::from_slice(&[]).is_empty());
    let mut sub_slope_data = Vec::with_capacity(2117);
    for i in 0..2117usize {
        // Fractional sub-integer drift (+0.25 cents per tick -> `slope_q8 = 64`)
        let cents = 50_000 + (i / 4) + (i % 3);
        sub_slope_data.push((cents as f64) * 0.01);
    }
    let h_fs256 = HyperAlpHomomorphic::with_simd_for_slope_backend(&sub_slope_data);
    assert!(matches!(
        h_fs256.residual_backend(),
        AlpResidualBackend::SimdForSlope256(_)
    ));
    for (i, &v) in sub_slope_data.iter().enumerate() {
        assert_eq!(h_fs256.get(i).to_bits(), v.to_bits());
    }
    let exp_fs_sum: f64 = sub_slope_data.iter().copied().sum();
    assert!((h_fs256.sum_f64() - exp_fs_sum).abs() <= 1e-7 * exp_fs_sum.abs());
    let exp_fs_cnt = sub_slope_data
        .iter()
        .filter(|&&v| v >= 501.00 && v <= 503.50)
        .count();
    assert_eq!(h_fs256.count_between_f64(501.00, 503.50), exp_fs_cnt);

    let specials = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0,
        0.0,
        f64::from_bits(1),
        -123.45,
        987.65,
    ];
    let h_sp = HyperAlpHomomorphic::from_slice(&specials);
    for (i, &v) in specials.iter().enumerate() {
        assert_eq!(h_sp.get(i).to_bits(), v.to_bits());
        assert_eq!(h_sp.to_vec()[i].to_bits(), v.to_bits());
    }
    assert_eq!(h_sp.count_between_f64(-200.0, 1000.0), 5);
    assert_eq!(h_sp.count_between_f64(f64::NAN, 10.0), 0);
    assert_eq!(h_sp.count_between_f64(10.0, -10.0), 0);

    // 3. High-cardinality `HyperSymbolOrderPreservingJit` (`64 < K <= 256` AND `K = 1,200 > 256` `VarWidthPfor` codes!)
    assert!(HyperSymbolOrderPreservingJit::from_strs(&[]).is_empty());
    for &k_card in &[180usize, 1_200usize] {
        let n_rows = 9_001usize;
        let mut rng = SplitMix64::new(0x51B0_2026 ^ (k_card as u64));
        let dict_pool: Vec<String> = (0..k_card)
            .map(|c| {
                if c % 3 == 0 {
                    format!("https://api.vmem.io/v5/user/{c:05}/profile")
                } else if c % 3 == 1 {
                    format!("https://cdn.vmem.io/shard/{c:05}.bin")
                } else {
                    format!("wss://realtime.vmem.io/room/{c:05}")
                }
            })
            .collect();
        let mut rows = Vec::with_capacity(n_rows);
        let mut vals = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            // Cluster first 4096-row block strictly inside `cdn` to exercise 64-bit presence skip & tautology!
            let idx = if i < 4096 {
                let c = ((rng.next_u32() as usize) % (k_card / 3).max(1)) * 3 + 1;
                c.min(k_card - 1)
            } else {
                (rng.next_u32() as usize) % k_card
            };
            rows.push(dict_pool[idx].clone());
            vals.push((rng.next_u32() % 2000) + 10);
        }

        let hsym = HyperSymbolOrderPreservingJit::from_strings(&rows);
        let val_pfor = hyperram_varpfor::VarWidthPforColumn::from_slice(&vals);
        assert_eq!(hsym.to_strings(), rows);

        for needle in [
            dict_pool[0].as_str(),
            dict_pool[k_card / 2].as_str(),
            "https://missing.vmem.io/404",
        ] {
            let exp = rows.iter().filter(|s| s.as_str() == needle).count() as u64;
            assert_eq!(hsym.count_eq(needle), exp);
            assert_eq!(hsym.count_eq_mt(needle, 8), exp);
        }

        for prefix in [
            "https://api.vmem.io/v5/user/",
            "https://cdn.vmem.io/",
            "wss://",
            "ftp://none",
            "",
        ] {
            let exp = rows.iter().filter(|s| s.starts_with(prefix)).count() as u64;
            assert_eq!(hsym.count_prefix(prefix), exp);
            assert_eq!(hsym.count_prefix_mt(prefix, 8), exp);
        }

        let fsst_ref = hyperram_competitors::FsstSymbolColumn::from_strings(&rows);
        let exp_gb = fsst_ref.groupby_filtered_sum_u32(&vals, 1000);
        assert_eq!(hsym.groupby_filtered_sum_pfor(&val_pfor, 1000), exp_gb);
        assert_eq!(
            hsym.groupby_filtered_sum_pfor_mt(&val_pfor, 1000, 8),
            exp_gb
        );
    }

    drop(session);
    let peak_mib = guard.finish();
    assert!(
        peak_mib <= 64.0,
        "test_09 peak commit {peak_mib:.2} MiB > 64 MiB"
    );
}

fn ieee754_next_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let b = x.to_bits();
    f64::from_bits(if x > 0.0 { b + 1 } else { b - 1 })
}

fn ieee754_next_down(x: f64) -> f64 {
    -ieee754_next_up(-x)
}

#[test]
fn test_10_adversarial_fuzz_alp_homomorphic_ulp_specials_and_overflow() {
    use hyperram_competitors::{alp_decode_scalar, AlpF64Column};

    let mut guard = SuiteMemGuard::enter("test_10_fuzz_alp_homo");

    // 1. 1-ULP grid-point boundary snapping across flat, sloped, high-exponent (`e=17,18`, `f=14`),
    //    and `SimdForSlope256` backends + empty inter-grid gaps `(next_up(g(d)), next_down(g(d+1)))`
    for &(e, f, slope_step) in &[
        (0u8, 0u8, 0i64),
        (2, 0, 3),
        (2, 0, -5),
        (6, 2, 17),
        (17, 0, -11),
        (18, 0, 7),
        (18, 14, 1),
    ] {
        let len = 1024 + 263;
        let data: Vec<f64> = (0..len)
            .map(|i| {
                let d = 100_000i64 + slope_step * ((i & 1023) as i64) + ((i * 13) % 9) as i64;
                alp_decode_scalar(d, e, f)
            })
            .collect();

        let sota = AlpF64Column::from_slice(&data);
        let homo = HyperAlpHomomorphic::from_slice(&data);
        let homo256 = HyperAlpHomomorphic::with_simd_for_slope_backend(&data);
        if e == 18 {
            assert_eq!(
                homo.total_exceptions(),
                0,
                "HyperAlpHomomorphic must detrend and quantize (e={e}, f={f}) with 0 exceptions"
            );
            assert!(
                sota.block_metas()
                    .iter()
                    .all(|m| m.exp_e >= m.fac_f && (m.exp_e - m.fac_f) == (e - f)),
                "AlpF64Column must recover exact effective decimal scale e-f={} across all blocks, got {:?}",
                e - f,
                sota.block_metas()
            );
        }

        let dec_homo = homo.to_vec();
        let dec_h256 = homo256.to_vec();
        for (i, &v) in data.iter().enumerate() {
            assert_eq!(homo.get(i).to_bits(), v.to_bits());
            assert_eq!(dec_homo[i].to_bits(), v.to_bits());
            assert_eq!(homo256.get(i).to_bits(), v.to_bits());
            assert_eq!(dec_h256[i].to_bits(), v.to_bits());
        }

        let anchors = [data[0], data[17], data[512], data[1023], data[len - 1]];
        for &va in &anchors {
            for &vb in &anchors {
                for lo in [ieee754_next_down(va), va, ieee754_next_up(va)] {
                    for hi in [ieee754_next_down(vb), vb, ieee754_next_up(vb)] {
                        let exp_c = sota.count_between_f64(lo, hi);
                        assert_eq!(
                            homo.count_between_f64(lo, hi),
                            exp_c,
                            "1-ULP count mismatch (e={e}, f={f}, slope={slope_step}, lo={lo:e}, hi={hi:e})"
                        );
                        assert_eq!(homo.count_between_f64_mt(lo, hi, 4), exp_c);
                        assert_eq!(homo256.count_between_f64(lo, hi), exp_c);

                        let (sc, ss) = sota.filtered_sum_f64(lo, hi);
                        let (hc, hs) = homo.filtered_sum_f64(lo, hi);
                        let (hc8, hs8) = homo.filtered_sum_f64_mt(lo, hi, 4);
                        let (c256, s256) = homo256.filtered_sum_f64(lo, hi);
                        assert_eq!(hc, sc);
                        assert_eq!(hc8, sc);
                        assert_eq!(c256, sc);
                        let tol = 1e-9 * ss.abs().max(1.0);
                        assert!((hs - ss).abs() <= tol);
                        assert!((hs8 - ss).abs() <= tol);
                        assert!((s256 - ss).abs() <= tol);
                    }
                }
            }
            // Empty gap strictly between `va` and the next representable grid point
            let gap_lo = ieee754_next_up(va);
            if let Some(&next_grid) = data.iter().filter(|&&x| x > gap_lo).min_by(|a, b| a.total_cmp(b)) {
                let gap_hi = ieee754_next_down(next_grid);
                if gap_lo <= gap_hi {
                    let exp_gap = data.iter().filter(|&&x| x >= gap_lo && x <= gap_hi).count();
                    assert_eq!(homo.count_between_f64(gap_lo, gap_hi), exp_gap);
                    assert_eq!(homo.filtered_sum_f64(gap_lo, gap_hi).0, exp_gap);
                }
            }
        }
    }

    // 2. Signed `i32` residual tail boundary (`slope < 0` + `r[tail] > i32::MAX as u32` on `n = 33, 1025`)
    //    AND `i64` safe-integer limit `±(1i64 << 51)` + `±(1i64 << 62)` overflow boundaries!
    for &n_tail in &[33usize, 1025usize] {
        let mut adv = Vec::with_capacity(n_tail);
        for i in 0..n_tail {
            let in_b = (i & 1023) as i64;
            let d = if i + 1 == n_tail {
                // Residual `r = 2_160_000_000 > i32::MAX` while `rel = slope*i + r <= i32::MAX - 2`!
                500_000_000i64 - 1_000_000 * in_b + 2_160_000_000i64
            } else {
                500_000_000i64 - 1_000_000 * in_b + (in_b % 7)
            };
            adv.push(d as f64);
        }
        let sota_adv = AlpF64Column::from_slice(&adv);
        let homo_adv = HyperAlpHomomorphic::from_slice(&adv);
        for i in 0..n_tail {
            assert_eq!(homo_adv.get(i).to_bits(), adv[i].to_bits());
        }
        for &(lo, hi) in &[
            (-2e12, 5e12),
            (0.0, 3e9),
            (adv[n_tail - 1] - 1.0, adv[n_tail - 1] + 1.0),
            (adv[n_tail - 1], adv[n_tail - 1]),
        ] {
            assert_eq!(
                homo_adv.count_between_f64(lo, hi),
                sota_adv.count_between_f64(lo, hi)
            );
            let (sc, ss) = sota_adv.filtered_sum_f64(lo, hi);
            let (hc, hs) = homo_adv.filtered_sum_f64(lo, hi);
            assert_eq!(hc, sc);
            assert!((hs - ss).abs() <= 1e-7 * ss.abs().max(1.0));
        }
    }

    // 3. Special IEEE-754 blocks: all-NaN block, mixed NaN + finite (non-poisoned filtered_sum!),
    //    `+Inf` + `-Inf`, `-0.0` vs `+0.0`, subnormals, and `±(1i64 << 51)` / `±(1i64 << 62)`
    let all_nans = vec![
        f64::NAN,
        f64::from_bits(0x7FF8_0000_0000_1234),
        f64::from_bits(0xFFF8_0000_0000_5678),
    ];
    let h_nan = HyperAlpHomomorphic::from_slice(&all_nans);
    for i in 0..all_nans.len() {
        assert_eq!(h_nan.get(i).to_bits(), all_nans[i].to_bits());
    }
    assert!(h_nan.sum_f64().is_nan());
    assert_eq!(h_nan.count_between_f64(f64::NEG_INFINITY, f64::INFINITY), 0);
    assert_eq!(
        h_nan.filtered_sum_f64(f64::NEG_INFINITY, f64::INFINITY),
        (0, 0.0)
    );

    let limit51 = (1i64 << 51) as f64;
    let limit62 = (1i64 << 62) as f64;
    let mixed_special = [
        -0.0,
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::from_bits(0x000F_FFFF_FFFF_FFFF),
        -f64::from_bits(0x000F_FFFF_FFFF_FFFF),
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        limit51 - 1.0,
        limit51,
        limit51 + 1.0,
        -limit51 + 1.0,
        -limit51,
        -limit51 - 1.0,
        limit62,
        -limit62,
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7FF8_0000_ABCD_EF01),
    ];
    let sota_ms = AlpF64Column::from_slice(&mixed_special);
    let homo_ms = HyperAlpHomomorphic::from_slice(&mixed_special);
    let vec_ms = homo_ms.to_vec();
    for (i, &v) in mixed_special.iter().enumerate() {
        assert_eq!(homo_ms.get(i).to_bits(), v.to_bits());
        assert_eq!(vec_ms[i].to_bits(), v.to_bits());
    }
    guard.sample("test_10 after boundary & special checks");
    assert!(homo_ms.sum_f64().is_nan() && sota_ms.sum_f64().is_nan());
    for &(lo, hi) in &[
        (-0.0, 0.0),
        (0.0, -0.0),
        (-0.0, -0.0),
        (-1.0, 1.0),
        (-limit51, limit51),
        (f64::NEG_INFINITY, 0.0),
        (0.0, f64::INFINITY),
        (f64::NEG_INFINITY, f64::INFINITY),
    ] {
        assert_eq!(
            homo_ms.count_between_f64(lo, hi),
            sota_ms.count_between_f64(lo, hi),
            "special count mismatch for [{lo}, {hi}]"
        );
        let (sc, ss) = sota_ms.filtered_sum_f64(lo, hi);
        let (hc, hs) = homo_ms.filtered_sum_f64(lo, hi);
        assert_eq!(hc, sc, "special filtered_sum count mismatch for [{lo}, {hi}]");
        if ss.is_nan() {
            assert!(hs.is_nan());
        } else if ss.is_infinite() {
            assert_eq!(hs, ss);
        } else {
            assert!((hs - ss).abs() <= 1e-7 * ss.abs().max(1.0));
        }
    }

    // 3b. Periodic stride-32 `NaN`/`+-Inf` sentinels must not blind `choose_homo_alp_exponents`
    let stride_sentinels: Vec<f64> = (0..1024)
        .map(|i| {
            if i % 32 == 0 {
                if i % 64 == 0 {
                    f64::NAN
                } else {
                    f64::NEG_INFINITY
                }
            } else {
                ((25_000 + i * 5) as f64) * 0.01
            }
        })
        .collect();
    let sota_st = AlpF64Column::from_slice(&stride_sentinels);
    let homo_st = HyperAlpHomomorphic::from_slice(&stride_sentinels);
    assert_eq!(
        homo_st.total_exceptions(),
        32,
        "HyperAlpHomomorphic must isolate only 32 stride-32 NaN/-Inf sentinels, got {}",
        homo_st.total_exceptions()
    );
    for (i, &v) in stride_sentinels.iter().enumerate() {
        assert_eq!(homo_st.get(i).to_bits(), v.to_bits());
    }
    assert_eq!(
        homo_st.count_between_f64(250.0, 280.0),
        sota_st.count_between_f64(250.0, 280.0)
    );
    let (stc, sts) = sota_st.filtered_sum_f64(250.0, 280.0);
    let (htc, hts) = homo_st.filtered_sum_f64(250.0, 280.0);
    assert_eq!(htc, stc);
    assert!((hts - sts).abs() <= 1e-7 * sts.abs().max(1.0));

    // 4. 200-trial differential PRNG fuzzing across lengths, decimals, slopes, specials & 1-ULP queries
    let mut rng = SplitMix64::new(0xA19F_AD7E_2026_F022);
    let lens = [0usize, 1, 7, 8, 9, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2049];
    for trial in 0..200usize {
        let len = lens[trial % lens.len()];
        let exp_e = (rng.next_u32() % 19) as u8;
        let fac_f = if exp_e == 0 {
            0
        } else {
            (rng.next_u32() % (exp_e as u32 + 1)) as u8
        };
        let slope = (rng.next_u64() % 40_001) as i64 - 20_000;
        let base_d = (rng.next_u64() % 20_000_000) as i64 - 10_000_000;
        let spread_bits = rng.next_u32() % 20;
        let spread_mask = if spread_bits == 0 {
            0i64
        } else {
            (1i64 << spread_bits) - 1
        };

        let mut buf = Vec::with_capacity(len);
        let mut has_extreme = false;
        for i in 0..len {
            let roll = rng.next_u32() % 128;
            let v = if roll == 0 {
                -0.0
            } else if roll == 1 {
                has_extreme = true;
                f64::NAN
            } else if roll == 2 {
                has_extreme = true;
                if (rng.next_u32() & 1) == 0 {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                }
            } else if roll == 3 {
                f64::from_bits((rng.next_u64() & 0x000F_FFFF_FFFF_FFFF).max(1))
            } else if roll == 4 {
                f64::from_bits(rng.next_u64() & 0x7FEF_FFFF_FFFF_FFFF)
            } else {
                let d = base_d + slope * ((i & 1023) as i64) + ((rng.next_u64() as i64) & spread_mask);
                alp_decode_scalar(d, exp_e, fac_f)
            };
            if v.abs() > 1e150 {
                has_extreme = true;
            }
            buf.push(v);
        }

        let sota = AlpF64Column::from_slice(&buf);
        let homo = if trial % 5 == 0 {
            HyperAlpHomomorphic::with_simd_for_slope_backend(&buf)
        } else {
            HyperAlpHomomorphic::from_slice(&buf)
        };
        let dec = homo.to_vec();
        assert_eq!(dec.len(), len);
        for i in 0..len {
            assert_eq!(
                homo.get(i).to_bits(),
                buf[i].to_bits(),
                "fuzz trial {trial} get({i}) mismatch"
            );
            assert_eq!(
                dec[i].to_bits(),
                buf[i].to_bits(),
                "fuzz trial {trial} to_vec({i}) mismatch"
            );
        }

        if !has_extreme {
            let ss = sota.sum_f64();
            let hs = homo.sum_f64();
            let hs4 = homo.sum_f64_mt(4);
            let tol = 1e-6 * ss.abs().max(1.0);
            assert!((hs - ss).abs() <= tol, "fuzz trial {trial} sum mismatch: {hs} vs {ss}");
            assert!((hs4 - ss).abs() <= tol);
        }

        if len > 0 {
            let p0 = buf[(rng.next_u32() as usize) % len];
            let p1 = buf[(rng.next_u32() as usize) % len];
            let (a, b) = if p0 <= p1 { (p0, p1) } else { (p1, p0) };
            for &(lo, hi) in &[
                (a, b),
                (ieee754_next_down(a), ieee754_next_up(b)),
                (ieee754_next_up(a), ieee754_next_down(b)),
                (p0, p0),
            ] {
                let sc = sota.count_between_f64(lo, hi);
                assert_eq!(
                    homo.count_between_f64(lo, hi),
                    sc,
                    "fuzz trial {trial} count_between mismatch on [{lo}, {hi}]"
                );
                assert_eq!(homo.count_between_f64_mt(lo, hi, 4), sc);
                let (fsc, fss) = sota.filtered_sum_f64(lo, hi);
                let (fhc, fhs) = homo.filtered_sum_f64(lo, hi);
                assert_eq!(fhc, fsc, "fuzz trial {trial} filtered_sum count mismatch");
                if !has_extreme && !fss.is_nan() && fss.is_finite() {
                    assert!((fhs - fss).abs() <= 1e-6 * fss.abs().max(1.0));
                }
            }
        }
    }

    let peak_mib = guard.finish();
    assert!(
        peak_mib <= 64.0,
        "test_10 peak commit {peak_mib:.2} MiB > 64 MiB"
    );
}

#[test]
fn test_11_adversarial_fuzz_symbol_order_jit_tiers_blocks_and_64bucket_collisions() {
    use hyperram_competitors::FsstSymbolColumn;
    use hyperram_varpfor::VarWidthPforColumn;

    let mut guard = SuiteMemGuard::enter("test_11_fuzz_sym_jit");
    let mut rng = SplitMix64::new(0x594B_0064_2026_FFFF);

    // 1. Exact block boundaries `N in [0, 1, 4095, 4096, 4097]` across `CodesU8` (`K <= 256`)
    //    and `CodesVarPfor` (`K > 256`)
    for &k_target in &[17usize, 300usize] {
        let pool: Vec<String> = (0..k_target)
            .map(|c| format!("https://svc-{:02}.vmem.io/item/{c:05}", c / 8))
            .collect();
        for &n in &[0usize, 1, 4095, 4096, 4097] {
            let rows: Vec<&str> = (0..n)
                .map(|i| {
                    if i == 0 && n > 0 {
                        pool[0].as_str()
                    } else if i + 1 == n {
                        pool[k_target - 1].as_str()
                    } else {
                        pool[(rng.next_u32() as usize) % k_target].as_str()
                    }
                })
                .collect();
            let vals: Vec<u32> = (0..n).map(|_| rng.next_u32() % 1000).collect();

            let fsst = FsstSymbolColumn::from_strs(&rows);
            let hsym = HyperSymbolOrderPreservingJit::from_strs(&rows);
            let vpfor = VarWidthPforColumn::from_slice(&vals);

            assert_eq!(hsym.len(), n);
            assert_eq!(hsym.to_strings(), fsst.to_strings());
            if n > 0 {
                assert_eq!(hsym.get_string(0), rows[0]);
                assert_eq!(hsym.get_string(n - 1), rows[n - 1]);
            }

            for needle in [pool[0].as_str(), pool[k_target - 1].as_str(), "https://404"] {
                let exp = fsst.count_eq(needle);
                assert_eq!(hsym.count_eq(needle), exp, "eq mismatch N={n}, K_pool={k_target}");
                assert_eq!(hsym.count_eq_mt(needle, 4), exp);
            }
            for pfx in ["", "https://svc-00.", "https://svc-02.", "https://svc-99."] {
                let exp = fsst.count_prefix(pfx);
                assert_eq!(
                    hsym.count_prefix(pfx),
                    exp,
                    "prefix mismatch N={n}, K_pool={k_target}, pfx={pfx}"
                );
                assert_eq!(hsym.count_prefix_mt(pfx, 4), exp);
            }
            let exp_gb = fsst.groupby_filtered_sum_u32(&vals, 500);
            assert_eq!(hsym.groupby_filtered_sum_pfor(&vpfor, 500), exp_gb);
            assert_eq!(hsym.groupby_filtered_sum_pfor_mt(&vpfor, 500, 4), exp_gb);
        }
    }

    // 2. Exact cardinality tier boundaries `K in [0, 1, 255, 256, 257, 65535, 65536, 65537]`!
    //    Uses zero-`Vec<String>` streaming generator for `65535..=65537` to keep commit `< 25 MiB`!
    for &k in &[0usize, 1, 255, 256, 257, 65_535, 65_536, 65_537] {
        let n = if k == 0 {
            0
        } else if k <= 257 {
            4097 // exercises 2 presence blocks + code `255` (`0xFF`) + tail row!
        } else {
            k + 129 // guarantees every one of `0..k` appears at least once + repeats across blocks!
        };

        // Pre-format `k` sorted 20-byte keys in a single flat byte buffer (`65537 * 20 B = 1.31 MiB`!)
        const KEY_LEN: usize = 20;
        let mut flat_keys = Vec::with_capacity(k * KEY_LEN);
        for c in 0..k {
            use std::io::Write;
            write!(&mut flat_keys, "k/{:03}/{:05}/vmem_key", c >> 8, c).unwrap();
        }
        let key_at = |c: usize| -> &str {
            let s = c * KEY_LEN;
            std::str::from_utf8(&flat_keys[s..s + KEY_LEN]).unwrap()
        };
        let row_str = |i: usize| -> &str {
            if i < k {
                key_at(i)
            } else {
                key_at((i * 2654435761) % k)
            }
        };

        let vals: Vec<u32> = (0..n).map(|i| ((i as u32).wrapping_mul(73)) & 1023).collect();
        let vpfor = VarWidthPforColumn::from_slice(&vals);
        let fsst = FsstSymbolColumn::from_generator(n, row_str);
        let hsym = HyperSymbolOrderPreservingJit::from_generator(n, row_str);
        guard.sample("test_11 after building tier K");

        assert_eq!(hsym.len(), n);
        assert_eq!(
            hsym.dict_cardinality(),
            k,
            "unexpected dict_cardinality for exact tier K={k}"
        );

        // Spot-check boundary row decodes (first, 4095, 4096, last, and code K-1)
        for &probe_i in &[0usize, k.saturating_sub(1), 4095, 4096, n.saturating_sub(1)] {
            if probe_i < n {
                assert_eq!(hsym.get_string(probe_i), row_str(probe_i));
                assert_eq!(fsst.get_string(probe_i), row_str(probe_i));
            }
        }

        // Exact equality probes at lexicographical min (`0`), mid (`k/2`), max (`k-1`, e.g. `255` / `65535`), and missing
        let mut needles: Vec<&str> = vec!["k/999/99999/missing_"];
        if k > 0 {
            needles.push(key_at(0));
            needles.push(key_at(k / 2));
            needles.push(key_at(k - 1));
            if k >= 256 {
                needles.push(key_at(254));
                needles.push(key_at(255));
            }
        }
        for needle in needles {
            let exp = fsst.count_eq(needle);
            assert_eq!(hsym.count_eq(needle), exp, "tier K={k} count_eq mismatch on {needle}");
            assert_eq!(hsym.count_eq_mt(needle, 4), exp, "tier K={k} 4T count_eq mismatch");
        }

        for pfx in ["", "k/000/", "k/000/0025", "k/001/", "k/255/", "k/256/", "zzz"] {
            let exp = fsst.count_prefix(pfx);
            assert_eq!(
                hsym.count_prefix(pfx),
                exp,
                "tier K={k} count_prefix mismatch on {pfx}"
            );
            assert_eq!(
                hsym.count_prefix_mt(pfx, 4),
                exp,
                "tier K={k} 4T count_prefix mismatch on {pfx}"
            );
        }

        let exp_gb = fsst.groupby_filtered_sum_u32(&vals, 700);
        assert_eq!(
            hsym.groupby_filtered_sum_pfor(&vpfor, 700),
            exp_gb,
            "tier K={k} 1T groupby mismatch"
        );
        assert_eq!(
            hsym.groupby_filtered_sum_pfor_mt(&vpfor, 700, 4),
            exp_gb,
            "tier K={k} 4T groupby mismatch"
        );

        drop(hsym);
        drop(fsst);
        drop(vpfor);
        drop(vals);
        drop(flat_keys);
    }

    // 3. Adversarial 64-bucket presence bitmap collision stress (`K = 200` `CodesU8` & `K = 513` `CodesVarPfor`)
    //    Bucket `b = 17` for `K = 200` holds colliding codes `{54, 55, 56}` (`(c * 64) / 200 == 17`).
    for &k_col in &[200usize, 513usize] {
        let dict: Vec<String> = (0..k_col).map(|c| format!("bkt/{c:04}")).collect();
        // Find a bucket `b` containing >= 3 colliding sorted codes `[c_min..=c_max]`
        let target_b = 17usize;
        let c_min = (target_b * k_col).div_ceil(64);
        let c_max = ((target_b + 1) * k_col - 1) / 64;
        assert!(c_max >= c_min + 2, "expected >=3 colliding codes in bucket 17");

        // Construct 4 x 4096-row blocks + 17 tail rows = 16,401 rows:
        // - Block 0 (0..4096): ONLY `c_max` (collides in bucket 17 with `c_min`, MUST NOT falsely fold as tautology for `c_min`!)
        // - Block 1 (4096..8192): ONLY `{c_min..=c_max}` (exact interior tautology when prefix matches `[c_min..=c_max]`!)
        // - Block 2 (8192..12288): ONLY code `0` (disjoint bucket 0 -> O(1) skip!)
        // - Block 3 + tail (12288..16401): all `0..k_col` cycled so dictionary cardinality is exactly `k_col`!
        let total_n = 4096 * 4 + 17;
        let mut rows = Vec::with_capacity(total_n);
        for i in 0..total_n {
            let code = if i < 4096 {
                c_max
            } else if i < 8192 {
                c_min + (i % (c_max - c_min + 1))
            } else if i < 12288 {
                0
            } else {
                (i - 12288) % k_col
            };
            rows.push(dict[code].as_str());
        }

        let fsst = FsstSymbolColumn::from_strs(&rows);
        let hsym = HyperSymbolOrderPreservingJit::from_strs(&rows);
        assert_eq!(hsym.dict_cardinality(), k_col);

        // Query every code inside and neighboring the colliding bucket `[c_min - 1 ..= c_max + 1]`
        for c in c_min.saturating_sub(1)..=(c_max + 1).min(k_col - 1) {
            let key = &dict[c];
            let exp = fsst.count_eq(key);
            assert_eq!(
                hsym.count_eq(key),
                exp,
                "64-bucket collision false-fold/skip at K={k_col}, code={c}"
            );
            assert_eq!(hsym.count_eq_mt(key, 4), exp);
        }
        // Prefix queries spanning partial colliding buckets (`bkt/005`, `bkt/01`, `bkt/0`)
        for pfx in ["bkt/000", "bkt/005", "bkt/0054", "bkt/01", "bkt/02", "bkt/"] {
            let exp = fsst.count_prefix(pfx);
            assert_eq!(
                hsym.count_prefix(pfx),
                exp,
                "64-bucket prefix collision mismatch at K={k_col}, pfx={pfx}"
            );
            assert_eq!(hsym.count_prefix_mt(pfx, 4), exp);
        }
    }

    // 4. High-cardinality `K = 100,123 > 100,000` `UnboundedFsst` stress with embedded NUL bytes (`\0`),
    //    surrogate-adjacent & max 4-byte UTF-8 codepoints (`U+D7FF`, `U+E000`, `U+10FFFF`), and multi-KiB keys!
    {
        let k_large = 100_123usize;
        let k_short = k_large - 4;
        let n_large = k_large + 211;
        // `"u\0\u{10FFFF}\u{D7FF}\u{E000}/"` = 13 UTF-8 bytes + 7 ASCII digits = exact 20 bytes/key
        const SHORT_LEN: usize = 20;
        let mut flat_utf8 = Vec::with_capacity(k_short * SHORT_LEN);
        for c in 0..k_short {
            use std::io::Write;
            write!(&mut flat_utf8, "u\0\u{10FFFF}\u{D7FF}\u{E000}/{c:07}").unwrap();
        }
        let multi_kib: [String; 4] = [
            format!("long\0\u{0080}\u{07FF}\u{0800}\u{FFFF}\u{10000}\u{10FFFF}/0/{}", "α\0Ω".repeat(520)),
            format!("long\0\u{0080}\u{07FF}\u{0800}\u{FFFF}\u{10000}\u{10FFFF}/1/{}", "β\0🚀".repeat(420)),
            format!("long\0\u{0080}\u{07FF}\u{0800}\u{FFFF}\u{10000}\u{10FFFF}/2/{}", "γ\0\u{10FFFF}".repeat(420)),
            format!("long\0\u{0080}\u{07FF}\u{0800}\u{FFFF}\u{10000}\u{10FFFF}/3/{}", "δ\0z".repeat(800)),
        ];
        let large_key_at = |c: usize| -> &str {
            if c < k_short {
                let s = c * SHORT_LEN;
                std::str::from_utf8(&flat_utf8[s..s + SHORT_LEN]).unwrap()
            } else {
                multi_kib[c - k_short].as_str()
            }
        };
        let large_row = |i: usize| -> &str {
            if i < k_large {
                large_key_at(i)
            } else {
                large_key_at((i * 2654435761) % k_large)
            }
        };

        let vals_large: Vec<u32> = (0..n_large)
            .map(|i| ((i as u32).wrapping_mul(131)) & 1023)
            .collect();
        let vpfor_large = VarWidthPforColumn::from_slice(&vals_large);
        let fsst_large = FsstSymbolColumn::from_generator(n_large, large_row);
        let hsym_large = HyperSymbolOrderPreservingJit::from_generator(n_large, large_row);
        guard.sample("test_11 after K=100,123 UnboundedFsst build");

        assert_eq!(
            hsym_large.dict_cardinality(),
            k_large,
            "UnboundedFsst must report exact cardinality K={k_large}, got {}",
            hsym_large.dict_cardinality()
        );
        for &idx in &[0usize, k_short - 1, k_short, k_large - 1, n_large - 1] {
            assert_eq!(hsym_large.get_string(idx), large_row(idx));
            assert_eq!(fsst_large.get_string(idx), large_row(idx));
        }
        for needle in [
            large_key_at(0),
            large_key_at(77_777),
            large_key_at(k_large - 1),
            "u\0\u{10FFFF}\u{D7FF}\u{E000}/9999999",
        ] {
            let exp = fsst_large.count_eq(needle);
            assert_eq!(hsym_large.count_eq(needle), exp);
            assert_eq!(hsym_large.count_eq_mt(needle, 8), exp);
        }
        for pfx in [
            "",
            "u\0\u{10FFFF}\u{D7FF}\u{E000}/001",
            "long\0\u{0080}",
            "u\0\u{10FFFF}\u{D7FF}\u{E000}/999",
        ] {
            let exp = fsst_large.count_prefix(pfx);
            assert_eq!(hsym_large.count_prefix(pfx), exp);
            assert_eq!(hsym_large.count_prefix_mt(pfx, 8), exp);
        }
        let exp_gb = fsst_large.groupby_filtered_sum_u32(&vals_large, 900);
        assert_eq!(hsym_large.groupby_filtered_sum_pfor(&vpfor_large, 900), exp_gb);
        assert_eq!(
            hsym_large.groupby_filtered_sum_pfor_mt(&vpfor_large, 900, 8),
            exp_gb
        );
        drop(hsym_large);
        drop(fsst_large);
        drop(vpfor_large);
        drop(vals_large);
        drop(flat_utf8);
    }

    let peak_mib = guard.finish();
    assert!(
        peak_mib <= 64.0,
        "test_11 peak commit {peak_mib:.2} MiB > 64 MiB"
    );
}
