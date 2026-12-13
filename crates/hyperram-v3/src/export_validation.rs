// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Exact Dataset & Ground-Truth Exporter for Independent Competitive Validation (`export-validation`).
//!
//! Writes byte-exact datasets (`f64`, UTF-8 TSV, ClickBench columnar binaries, `f32` clustered
//! vectors/queries + exact top-10 ground truth) along with VMem's own measured footprints, timings,
//! recalls, and exact integer/`f64` query results to `<out_dir>/vmem_analytics_vector_truth.json`
//! under strict low-commit `drop()` discipline.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use hyperram_faiss_duel::{
    evaluate_search_batch, DuelDataset, FaissFlatFp32, HyperSearchParamsV4, HyperV4Mode,
    HyperVectorV4, MetricType,
};
use hyperram_jit_fusion::MAX_GROUPS;
use hyperram_varpfor::VarWidthPforColumn;

use crate::bench_clickbench::{generate_hit_row, HyperClickBenchTable, CLICKBENCH_FULL_ROWS};
use crate::bench_faiss_duel::{FAISS_DIM, FAISS_FULL_QUERIES, FAISS_FULL_VECTORS};
use crate::bench_sota_duel::{
    generate_financial_telemetry_f64, generate_log_url_and_latency, HyperAlpHomomorphic,
    HyperSymbolOrderPreservingJit, GROUPBY_MIN_LATENCY_US, SOTA_ALP_FULL_ROWS, SOTA_FSST_FULL_ROWS,
    TARGET_EQ_URL, TARGET_LIKE_PREFIX,
};

fn write_f64_le_file(path: &Path, data: &[f64]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    for &v in data {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_f32_le_file(path: &Path, data: &[f32]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    for &v in data {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_u32_le_file(path: &Path, data: &[u32]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    for &v in data {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_i32_le_file(path: &Path, data: &[i32]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    for &v in data {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_u8_file(path: &Path, data: &[u8]) -> Result<(), String> {
    fs::write(path, data).map_err(|e| format!("write {}: {e}", path.display()))
}

fn write_i8_file(path: &Path, data: &[i8]) -> Result<(), String> {
    let bytes: &[u8] =
        unsafe { core::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
    fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Measures median wall time (in ms) over `reps` runs of `f` after 1 warmup.
fn bench_median_ms<T, F: FnMut() -> T>(reps: usize, mut f: F) -> (f64, T) {
    let warm = f();
    let mut times = Vec::with_capacity(reps);
    let mut last = warm;
    for _ in 0..reps {
        let t0 = Instant::now();
        last = f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    (times[times.len() / 2], last)
}

pub fn run_export_validation(out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let hw_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    let mt_threads = hw_threads.clamp(1, 8);
    let reps = 5usize;

    // ------------------------------------------------------------------------
    // 1. ALP f64 Dataset (4,000,000 rows = 30.52 MiB logical)
    // ------------------------------------------------------------------------
    println!("[export-validation] 1/4 Exporting ALP 4M f64 dataset + VMem measurements...");
    let (
        alp_raw_bytes,
        alp_vmem_bytes,
        alp_sum,
        alp_cnt_between,
        alp_sum_between,
        alp_q1_1t_ms,
        alp_q1_mt_ms,
        alp_q2_1t_ms,
        alp_q2_mt_ms,
        alp_q3_1t_ms,
        alp_q3_mt_ms,
    ) = {
        let mut vals = Vec::with_capacity(SOTA_ALP_FULL_ROWS);
        let mut truth_sum = 0.0f64;
        let mut truth_cnt = 0u64;
        let mut truth_fsum = 0.0f64;
        for i in 0..SOTA_ALP_FULL_ROWS {
            let v = generate_financial_telemetry_f64(i);
            truth_sum += v;
            if (365.0..=415.0).contains(&v) {
                truth_cnt += 1;
                truth_fsum += v;
            }
            vals.push(v);
        }
        write_f64_le_file(&out_dir.join("alp_f64_4m.bin"), &vals)?;
        let raw_bytes = vals.len() * 8;
        let hyper = HyperAlpHomomorphic::from_slice(&vals);
        drop(vals);

        let vmem_bytes = hyper.compressed_bytes();
        let (q1_1t, s1) = bench_median_ms(reps, || hyper.sum_f64());
        let (q1_mt, sm) = bench_median_ms(reps, || hyper.sum_f64_mt(mt_threads));
        let (q2_1t, c1) = bench_median_ms(reps, || hyper.count_between_f64(365.0, 415.0));
        let (q2_mt, cm) =
            bench_median_ms(reps, || hyper.count_between_f64_mt(365.0, 415.0, mt_threads));
        let (q3_1t, (fc1, fs1)) =
            bench_median_ms(reps, || hyper.filtered_sum_f64(365.0, 415.0));
        let (q3_mt, (fcm, fsm)) =
            bench_median_ms(reps, || hyper.filtered_sum_f64_mt(365.0, 415.0, mt_threads));

        assert_eq!(c1 as u64, truth_cnt);
        assert_eq!(cm as u64, truth_cnt);
        assert_eq!(fc1 as u64, truth_cnt);
        assert_eq!(fcm as u64, truth_cnt);
        assert!((s1 - truth_sum).abs() / truth_sum.abs().max(1.0) < 1e-10);
        assert!((sm - truth_sum).abs() / truth_sum.abs().max(1.0) < 1e-10);
        assert!((fs1 - truth_fsum).abs() / truth_fsum.abs().max(1.0) < 1e-10);
        assert!((fsm - truth_fsum).abs() / truth_fsum.abs().max(1.0) < 1e-10);
        drop(hyper);

        (
            raw_bytes,
            vmem_bytes,
            truth_sum,
            truth_cnt,
            truth_fsum,
            q1_1t,
            q1_mt,
            q2_1t,
            q2_mt,
            q3_1t,
            q3_mt,
        )
    };

    // ------------------------------------------------------------------------
    // 2. FSST URL + Latency Dataset (2,000,000 rows)
    // ------------------------------------------------------------------------
    println!("[export-validation] 2/4 Exporting FSST 2M URL+latency TSV + VMem measurements...");
    let (
        fsst_raw_utf8_bytes,
        fsst_vmem_bytes,
        fsst_cnt_eq,
        fsst_cnt_like,
        fsst_gb_groups,
        fsst_gb_cnt,
        fsst_gb_sum,
        fsst_q1_1t_ms,
        fsst_q1_mt_ms,
        fsst_q2_1t_ms,
        fsst_q2_mt_ms,
        fsst_q3_1t_ms,
        fsst_q3_mt_ms,
    ) = {
        let tsv_path = out_dir.join("fsst_urls_2m.tsv");
        let f = File::create(&tsv_path).map_err(|e| format!("create {}: {e}", tsv_path.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        let mut truth_eq = 0u64;
        let mut truth_like = 0u64;
        let mut lats = Vec::with_capacity(SOTA_FSST_FULL_ROWS);
        for i in 0..SOTA_FSST_FULL_ROWS {
            let (u, lat) = generate_log_url_and_latency(i);
            if u == TARGET_EQ_URL {
                truth_eq += 1;
            }
            if u.starts_with(TARGET_LIKE_PREFIX) {
                truth_like += 1;
            }
            lats.push(lat);
            w.write_all(u.as_bytes()).map_err(|e| e.to_string())?;
            w.write_all(b"\t").map_err(|e| e.to_string())?;
            writeln!(w, "{lat}").map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;

        let lat_pfor = VarWidthPforColumn::from_slice(&lats);
        drop(lats);
        let hyper_sym = HyperSymbolOrderPreservingJit::from_generator(SOTA_FSST_FULL_ROWS, |i| {
            generate_log_url_and_latency(i).0
        });
        let raw_utf8_bytes = hyper_sym.logical_bytes();
        let vmem_bytes = hyper_sym.compressed_bytes();

        let (q1_1t, c_eq1) = bench_median_ms(reps, || hyper_sym.count_eq(TARGET_EQ_URL));
        let (q1_mt, c_eqm) =
            bench_median_ms(reps, || hyper_sym.count_eq_mt(TARGET_EQ_URL, mt_threads));
        let (q2_1t, c_lk1) = bench_median_ms(reps, || hyper_sym.count_prefix(TARGET_LIKE_PREFIX));
        let (q2_mt, c_lkm) =
            bench_median_ms(reps, || hyper_sym.count_prefix_mt(TARGET_LIKE_PREFIX, mt_threads));
        let (q3_1t, gb1) = bench_median_ms(reps, || {
            hyper_sym.groupby_filtered_sum_pfor(&lat_pfor, GROUPBY_MIN_LATENCY_US)
        });
        let (q3_mt, gbm) = bench_median_ms(reps, || {
            hyper_sym.groupby_filtered_sum_pfor_mt(&lat_pfor, GROUPBY_MIN_LATENCY_US, mt_threads)
        });

        assert_eq!(c_eq1, truth_eq);
        assert_eq!(c_eqm, truth_eq);
        assert_eq!(c_lk1, truth_like);
        assert_eq!(c_lkm, truth_like);
        assert_eq!(gb1, gbm);
        let gb_groups = gb1.len();
        let gb_cnt: u64 = gb1.iter().map(|x| x.1).sum();
        let gb_sum: u64 = gb1.iter().map(|x| x.2).sum();

        drop(hyper_sym);
        drop(lat_pfor);

        (
            raw_utf8_bytes,
            vmem_bytes,
            truth_eq,
            truth_like,
            gb_groups,
            gb_cnt,
            gb_sum,
            q1_1t,
            q1_mt,
            q2_1t,
            q2_mt,
            q3_1t,
            q3_mt,
        )
    };

    // ------------------------------------------------------------------------
    // 3. ClickBench 4,000,000-Row Columnar Dataset
    // ------------------------------------------------------------------------
    println!("[export-validation] 3/4 Exporting ClickBench 4M columnar bins + VMem measurements...");
    let (
        cb_vmem_bytes,
        cb_q1_cnt,
        cb_q2_sum_adv,
        cb_q2_sum_res,
        cb_q3_rows,
        cb_q3_sum_rt,
        cb_q4_cnt,
        cb_q4_dot,
        cb_q1_1t_ms,
        cb_q1_mt_ms,
        cb_q2_1t_ms,
        cb_q2_mt_ms,
        cb_q3_1t_ms,
        cb_q3_mt_ms,
        cb_q4_1t_ms,
        cb_q4_mt_ms,
    ) = {
        let mut adv = Vec::with_capacity(CLICKBENCH_FULL_ROWS);
        let mut res = Vec::with_capacity(CLICKBENCH_FULL_ROWS);
        let mut reg = Vec::with_capacity(CLICKBENCH_FULL_ROWS);
        let mut refr = Vec::with_capacity(CLICKBENCH_FULL_ROWS);
        let mut rt = Vec::with_capacity(CLICKBENCH_FULL_ROWS);
        let mut bkt = Vec::with_capacity(CLICKBENCH_FULL_ROWS);
        let mut load = Vec::with_capacity(CLICKBENCH_FULL_ROWS);
        let mut wt = Vec::with_capacity(CLICKBENCH_FULL_ROWS);

        for i in 0..CLICKBENCH_FULL_ROWS {
            let r = generate_hit_row(i);
            adv.push(r.adv_engine_id);
            res.push(r.resolution_width);
            reg.push(r.region_id);
            refr.push(r.is_refresh);
            rt.push(r.response_time_ms);
            bkt.push(r.response_time_bucket);
            load.push(r.load_byte);
            wt.push(r.anomaly_weight_i8);
        }

        write_u32_le_file(&out_dir.join("cb_adv_engine_id.u32"), &adv)?;
        write_u32_le_file(&out_dir.join("cb_resolution_width.u32"), &res)?;
        write_u8_file(&out_dir.join("cb_region_id.u8"), &reg)?;
        write_u8_file(&out_dir.join("cb_is_refresh.u8"), &refr)?;
        write_u32_le_file(&out_dir.join("cb_response_time_ms.u32"), &rt)?;
        write_u8_file(&out_dir.join("cb_response_time_bucket.u8"), &bkt)?;
        write_u8_file(&out_dir.join("cb_load_byte.u8"), &load)?;
        write_i8_file(&out_dir.join("cb_anomaly_weight_i8.i8"), &wt)?;
        drop((adv, res, reg, refr, rt, bkt, load, wt));

        let hyper_cb = HyperClickBenchTable::generate_low_commit(CLICKBENCH_FULL_ROWS);
        let vmem_bytes = hyper_cb.total_resident_physical_bytes();
        let (q1_1t, q1_c) = bench_median_ms(reps, || hyper_cb.q1_1t());
        let (q1_mt, q1_cm) = bench_median_ms(reps, || hyper_cb.q1_8t());
        assert_eq!(q1_c, q1_cm);

        let (q2_1t, (sa1, _, sr1)) = bench_median_ms(reps, || hyper_cb.q2_1t());
        let (q2_mt, (sam, _, srm)) = bench_median_ms(reps, || hyper_cb.q2_8t());
        assert_eq!((sa1, sr1), (sam, srm));

        let (q3_1t, (c3_1, s3_1)) = bench_median_ms(reps, || hyper_cb.q3_1t());
        let (q3_mt, (c3_m, s3_m)) = bench_median_ms(reps, || hyper_cb.q3_8t());
        assert_eq!((c3_1, s3_1), (c3_m, s3_m));
        let q3_rows: u64 = (0..MAX_GROUPS).map(|g| c3_1[g]).sum();
        let q3_sum: u64 = (0..MAX_GROUPS).map(|g| s3_1[g]).sum();

        let (q4_1t, r4_1) = bench_median_ms(reps, || hyper_cb.q4_1t());
        let (q4_mt, r4_m) = bench_median_ms(reps, || hyper_cb.q4_8t());
        assert_eq!(r4_1.count, r4_m.count);
        assert_eq!(r4_1.dot, r4_m.dot);

        drop(hyper_cb);

        (
            vmem_bytes,
            q1_c,
            sa1,
            sr1,
            q3_rows,
            q3_sum,
            r4_1.count,
            r4_1.dot,
            q1_1t,
            q1_mt,
            q2_1t,
            q2_mt,
            q3_1t,
            q3_mt,
            q4_1t,
            q4_mt,
        )
    };

    // ------------------------------------------------------------------------
    // 4. FAISS Vector Search Duel Dataset (16,384 x 128d, 160 queries)
    // ------------------------------------------------------------------------
    println!("[export-validation] 4/4 Exporting 16,384 x 128d vectors + HyperVectorV4 sweep...");
    let mut faiss_json_rows = String::new();
    {
        let ds = DuelDataset::generate_clustered(
            FAISS_FULL_VECTORS,
            FAISS_FULL_QUERIES,
            FAISS_DIM,
            64,
            0xFA15_5001,
        );
        write_f32_le_file(&out_dir.join("faiss_vectors.f32"), &ds.vectors)?;
        write_f32_le_file(&out_dir.join("faiss_queries.f32"), &ds.queries)?;

        for &(metric, metric_name, gt_file) in &[
            (MetricType::L2, "L2", "faiss_gt_l2.i32"),
            (MetricType::InnerProduct, "InnerProduct", "faiss_gt_ip.i32"),
        ] {
            let flat = FaissFlatFp32::new(&ds.vectors, ds.num_vectors, ds.dim, metric);
            let mut gt: Vec<Vec<usize>> = Vec::with_capacity(ds.num_queries);
            let mut gt_flat = Vec::with_capacity(ds.num_queries * 10);
            for qi in 0..ds.num_queries {
                let q = &ds.queries[qi * ds.dim..(qi + 1) * ds.dim];
                let top = flat.search(q, 10);
                let mut row = Vec::with_capacity(10);
                for (id, _) in top {
                    row.push(id);
                    gt_flat.push(id as i32);
                }
                gt.push(row);
            }
            write_i32_le_file(&out_dir.join(gt_file), &gt_flat)?;
            drop(flat);

            let v4 = HyperVectorV4::train_and_add(
                &ds.vectors,
                ds.num_vectors,
                ds.dim,
                64,
                HyperV4Mode::RaBitQCascadedInt8,
                metric,
                HyperSearchParamsV4 {
                    nprobe: 1,
                    vamana_ef: 0,
                    shortlist_rerank: 24,
                },
                12,
                0xFA15_5001,
            );
            let v4_bytes = v4.memory_bytes();

            for &np in &[1usize, 4, 16, 32, 64] {
                let rr = match np {
                    1 => 24,
                    4 => 40,
                    16 => 64,
                    32 => 96,
                    _ => 128,
                };
                let prm = HyperSearchParamsV4 {
                    nprobe: np,
                    vamana_ef: 0,
                    shortlist_rerank: rr,
                };
                let m1 = evaluate_search_batch(&ds.queries, ds.num_queries, ds.dim, &gt, v4_bytes, |q, k| {
                    v4.search_with_params(q, k, prm).0
                });
                let _ = v4.search_batch_parallel(&ds.queries, ds.num_queries, 10, prm, mt_threads);
                let t_mt = Instant::now();
                let res_mt =
                    v4.search_batch_parallel(&ds.queries, ds.num_queries, 10, prm, mt_threads);
                let qps_mt = ds.num_queries as f64 / t_mt.elapsed().as_secs_f64().max(1e-9);
                let mut hits = 0usize;
                for (qi, res) in res_mt.iter().enumerate() {
                    for &(id, _) in res.iter().take(10) {
                        if gt[qi].contains(&id) {
                            hits += 1;
                        }
                    }
                }
                let r10_mt = hits as f64 / (ds.num_queries * 10) as f64;

                if !faiss_json_rows.is_empty() {
                    faiss_json_rows.push_str(",\n");
                }
                faiss_json_rows.push_str(&format!(
                    "    {{\"metric\": \"{metric_name}\", \"nprobe\": {np}, \"memory_bytes\": {v4_bytes}, \"recall_at_10_1t\": {:.6}, \"qps_1t\": {:.2}, \"p50_us_1t\": {:.3}, \"p99_us_1t\": {:.3}, \"recall_at_10_mt\": {:.6}, \"qps_mt\": {:.2}}}",
                    m1.recall_at_10, m1.qps, m1.p50_us, m1.p99_us, r10_mt, qps_mt
                ));
            }
            drop(v4);
        }
    }

    let json = format!(
        r#"{{
  "hw_threads": {hw_threads},
  "vmem_mt_threads": {mt_threads},
  "alp": {{
    "rows": {SOTA_ALP_FULL_ROWS},
    "raw_bytes": {alp_raw_bytes},
    "vmem_bytes": {alp_vmem_bytes},
    "truth_sum": {alp_sum:.15e},
    "truth_cnt_between": {alp_cnt_between},
    "truth_sum_between": {alp_sum_between:.15e},
    "q1_1t_ms": {alp_q1_1t_ms:.4},
    "q1_mt_ms": {alp_q1_mt_ms:.4},
    "q2_1t_ms": {alp_q2_1t_ms:.4},
    "q2_mt_ms": {alp_q2_mt_ms:.4},
    "q3_1t_ms": {alp_q3_1t_ms:.4},
    "q3_mt_ms": {alp_q3_mt_ms:.4}
  }},
  "fsst": {{
    "rows": {SOTA_FSST_FULL_ROWS},
    "raw_utf8_bytes": {fsst_raw_utf8_bytes},
    "vmem_bytes": {fsst_vmem_bytes},
    "target_eq_url": "{TARGET_EQ_URL}",
    "target_like_prefix": "{TARGET_LIKE_PREFIX}",
    "groupby_min_latency_us": {GROUPBY_MIN_LATENCY_US},
    "truth_cnt_eq": {fsst_cnt_eq},
    "truth_cnt_like": {fsst_cnt_like},
    "truth_gb_groups": {fsst_gb_groups},
    "truth_gb_cnt": {fsst_gb_cnt},
    "truth_gb_sum": {fsst_gb_sum},
    "q1_1t_ms": {fsst_q1_1t_ms:.4},
    "q1_mt_ms": {fsst_q1_mt_ms:.4},
    "q2_1t_ms": {fsst_q2_1t_ms:.4},
    "q2_mt_ms": {fsst_q2_mt_ms:.4},
    "q3_1t_ms": {fsst_q3_1t_ms:.4},
    "q3_mt_ms": {fsst_q3_mt_ms:.4}
  }},
  "clickbench": {{
    "rows": {CLICKBENCH_FULL_ROWS},
    "vmem_bytes": {cb_vmem_bytes},
    "truth_q1_cnt": {cb_q1_cnt},
    "truth_q2_sum_adv": {cb_q2_sum_adv},
    "truth_q2_sum_res": {cb_q2_sum_res},
    "truth_q3_rows": {cb_q3_rows},
    "truth_q3_sum_rt": {cb_q3_sum_rt},
    "truth_q4_cnt": {cb_q4_cnt},
    "truth_q4_dot": {cb_q4_dot},
    "q1_1t_ms": {cb_q1_1t_ms:.4},
    "q1_mt_ms": {cb_q1_mt_ms:.4},
    "q2_1t_ms": {cb_q2_1t_ms:.4},
    "q2_mt_ms": {cb_q2_mt_ms:.4},
    "q3_1t_ms": {cb_q3_1t_ms:.4},
    "q3_mt_ms": {cb_q3_mt_ms:.4},
    "q4_1t_ms": {cb_q4_1t_ms:.4},
    "q4_mt_ms": {cb_q4_mt_ms:.4}
  }},
  "vector": [
{faiss_json_rows}
  ]
}}
"#
    );

    fs::write(out_dir.join("vmem_analytics_vector_truth.json"), json)
        .map_err(|e| format!("write truth json: {e}"))?;
    println!("[export-validation] Wrote `{}`", out_dir.join("vmem_analytics_vector_truth.json").display());
    Ok(())
}
