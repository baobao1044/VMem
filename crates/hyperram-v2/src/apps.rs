// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Suite 4: `apps` — Real-World Applications (Option C: App A + App B) with RAPL Energy & Latency.
//!
//! - App A (`HyperColumnDB`): In-Memory Columnar & Time-Series Analytics on 50,000,000 events (~1.0 GB logical)
//! - App B (`HyperVectorKV`): Quantized Embedding & LLM KV-Cache Search on 131,072 x 512-dim vectors (256 MiB FP32 eq.)

use std::collections::HashSet;

use hyperram_algebra::{Fp32VectorStore, Int8VectorStore, QuantizedVectorStore, SplitPlanePfor};
use hyperram_bitslice::{raw_avx2_count_ge, raw_avx2_sum_u64};
use hyperram_competitors::NativeU8Column;
use hyperram_jit::{JitSplitPlaneFilterSum, JitSplitPlaneQuery, SplitPlane8_4Blocks};
use hyperram_profiler::ProfilerSession;

use crate::common::{parallel_map_slices, print_mem_checkpoint, SplitMix64, MIB};

pub fn run() {
    println!("================================================================================");
    println!("  HYPERRAM v2 — SUITE 4: `apps` REAL-WORLD APPLICATIONS (A + B) WITH RAPL");
    println!("================================================================================");
    print_mem_checkpoint("apps start");

    run_app_a_hyper_column_db();
    print_mem_checkpoint("after App A");

    run_app_b_hyper_vector_kv();
    print_mem_checkpoint("after App B");
}

// ============================================================================
// App A: HyperColumnDB (50,000,000 events, 5 x u32 columns = 1,000 MB / 953.7 MiB)
// ============================================================================
const EVENTS: usize = 50_000_000;
const APP_A_SHARDS: usize = 8;
const EVENTS_PER_SHARD: usize = EVENTS / APP_A_SHARDS; // 6,250,000

struct RawEventTable {
    ts_delta_ms: Vec<u32>,
    latency_us: Vec<u32>,
    device_id: Vec<u32>,
    status_code: Vec<u32>,
    bytes_sent: Vec<u32>,
}

fn generate_raw_event_table() -> RawEventTable {
    let mut ts_delta_ms = Vec::with_capacity(EVENTS);
    let mut latency_us = Vec::with_capacity(EVENTS);
    let mut device_id = Vec::with_capacity(EVENTS);
    let mut status_code = Vec::with_capacity(EVENTS);
    let mut bytes_sent = Vec::with_capacity(EVENTS);

    let mut rng = SplitMix64::new(0xDB50_0000_2026);
    for i in 0..EVENTS {
        let r = rng.next_u32();
        ts_delta_ms.push(r & 0xFF);
        // 0.5% SLA tail-latency breaches >= 9950 inside [6000..10095] (12-bit range)
        let lat = if (i % 200) == 0 {
            9950 + (r % 146)
        } else {
            6000 + (r % 500)
        };
        latency_us.push(lat);
        device_id.push(10_000 + ((r >> 8) & 0x0FFF));
        status_code.push((r >> 20) & 0xFF);
        bytes_sent.push(1024 + ((r >> 4) & 0x0FFF));
    }

    RawEventTable {
        ts_delta_ms,
        latency_us,
        device_id,
        status_code,
        bytes_sent,
    }
}

struct HyperColumnDb {
    _ts_delta: Vec<NativeU8Column>,
    latency_sp: Vec<SplitPlanePfor>,
    latency_jit_blocks: Vec<SplitPlane8_4Blocks>,
    device_sp: Vec<SplitPlanePfor>,
    _status_u8: Vec<NativeU8Column>,
    bytes_sp: Vec<SplitPlanePfor>,
}

impl HyperColumnDb {
    fn from_raw_and_drop(raw: RawEventTable) -> (Self, usize) {
        let ts_delta: Vec<NativeU8Column> = raw
            .ts_delta_ms
            .chunks(EVENTS_PER_SHARD)
            .map(NativeU8Column::from_slice)
            .collect();
        drop(raw.ts_delta_ms);

        let latency_sp: Vec<SplitPlanePfor> = raw
            .latency_us
            .chunks(EVENTS_PER_SHARD)
            .map(SplitPlanePfor::from_slice)
            .collect();
        let latency_jit_blocks: Vec<SplitPlane8_4Blocks> = raw
            .latency_us
            .chunks(EVENTS_PER_SHARD)
            .map(|c| SplitPlane8_4Blocks::from_u32_with_base(c, 6000))
            .collect();
        drop(raw.latency_us);

        let device_sp: Vec<SplitPlanePfor> = raw
            .device_id
            .chunks(EVENTS_PER_SHARD)
            .map(SplitPlanePfor::from_slice)
            .collect();
        drop(raw.device_id);

        let status_u8: Vec<NativeU8Column> = raw
            .status_code
            .chunks(EVENTS_PER_SHARD)
            .map(NativeU8Column::from_slice)
            .collect();
        drop(raw.status_code);

        let bytes_sp: Vec<SplitPlanePfor> = raw
            .bytes_sent
            .chunks(EVENTS_PER_SHARD)
            .map(SplitPlanePfor::from_slice)
            .collect();
        drop(raw.bytes_sent);

        let phys_bytes = ts_delta.iter().map(|c| c.compressed_bytes()).sum::<usize>()
            + latency_sp.iter().map(|c| c.compressed_bytes()).sum::<usize>()
            + device_sp.iter().map(|c| c.compressed_bytes()).sum::<usize>()
            + status_u8.iter().map(|c| c.compressed_bytes()).sum::<usize>()
            + bytes_sp.iter().map(|c| c.compressed_bytes()).sum::<usize>();

        (
            Self {
                _ts_delta: ts_delta,
                latency_sp,
                latency_jit_blocks,
                device_sp,
                _status_u8: status_u8,
                bytes_sp,
            },
            phys_bytes,
        )
    }
}

fn run_app_a_hyper_column_db() {
    println!("\n[App A: HyperColumnDB] 50,000,000 Events (~953.7 MiB / 1.00 GB Logical Table, 8T AVX2)");
    let raw = generate_raw_event_table();
    let raw_bytes = EVENTS * 5 * 4;
    let mut session = ProfilerSession::new();

    // --- Raw Columnar Engine Queries ---
    let raw_q1_slices_b: Vec<&[u32]> = raw.bytes_sent.chunks(EVENTS_PER_SHARD).collect();
    let raw_q1_slices_l: Vec<&[u32]> = raw.latency_us.chunks(EVENTS_PER_SHARD).collect();
    let raw_q3_slices_d: Vec<&[u32]> = raw.device_id.chunks(EVENTS_PER_SHARD).collect();

    const Q_ITERS: usize = 5;
    // Warmup
    let raw_q1_expected: u64 = parallel_map_slices(&raw_q1_slices_b, 8, |_, s| raw_avx2_sum_u64(s))
        .into_iter()
        .sum::<u64>()
        + parallel_map_slices(&raw_q1_slices_l, 8, |_, s| raw_avx2_sum_u64(s))
            .into_iter()
            .sum::<u64>();

    let (_, prof_raw_q1) = session.profile(|| {
        for _ in 0..Q_ITERS {
            let sb: u64 = parallel_map_slices(&raw_q1_slices_b, 8, |_, s| raw_avx2_sum_u64(s))
                .into_iter()
                .sum();
            let sl: u64 = parallel_map_slices(&raw_q1_slices_l, 8, |_, s| raw_avx2_sum_u64(s))
                .into_iter()
                .sum();
            assert_eq!(sb + sl, raw_q1_expected);
        }
    });

    // Q2: 0.5% SLA Tail-Latency Breach Filter (latency_us >= 9950)
    let raw_q2_expected_cnt: u64 =
        parallel_map_slices(&raw_q1_slices_l, 8, |_, s| raw_avx2_count_ge(s, 9950) as u64)
            .into_iter()
            .sum();
    let raw_q2_expected_sum: u64 = parallel_map_slices(&raw_q1_slices_l, 8, |_, s| {
        let mut acc = 0u64;
        for &v in *s {
            if v >= 9950 {
                acc += v as u64;
            }
        }
        acc
    })
    .into_iter()
    .sum();

    let (_, prof_raw_q2) = session.profile(|| {
        for _ in 0..Q_ITERS {
            let (cnt, fsum): (u64, u64) = parallel_map_slices(&raw_q1_slices_l, 8, |_, s| {
                let mut c = 0u64;
                let mut a = 0u64;
                for &v in *s {
                    if v >= 9950 {
                        c += 1;
                        a += v as u64;
                    }
                }
                (c, a)
            })
            .into_iter()
            .fold((0, 0), |acc, x| (acc.0 + x.0, acc.1 + x.1));
            assert_eq!(cnt, raw_q2_expected_cnt);
            assert_eq!(fsum, raw_q2_expected_sum);
        }
    });

    // Q3: Windowed Device Rollup (device_id >= 13_686 [10%] + bytes_sent sum)
    let raw_q3_expected: u64 =
        parallel_map_slices(&raw_q3_slices_d, 8, |_, s| raw_avx2_count_ge(s, 13_686) as u64)
            .into_iter()
            .sum::<u64>()
            + parallel_map_slices(&raw_q1_slices_b, 8, |_, s| raw_avx2_sum_u64(s))
                .into_iter()
                .sum::<u64>();
    let (_, prof_raw_q3) = session.profile(|| {
        for _ in 0..Q_ITERS {
            let cnt: u64 = parallel_map_slices(&raw_q3_slices_d, 8, |_, s| {
                raw_avx2_count_ge(s, 13_686) as u64
            })
            .into_iter()
            .sum();
            let sb: u64 = parallel_map_slices(&raw_q1_slices_b, 8, |_, s| raw_avx2_sum_u64(s))
                .into_iter()
                .sum();
            assert_eq!(cnt + sb, raw_q3_expected);
        }
    });

    // Convert Raw -> HyperColumnDb and immediately drop raw Vecs!
    let (db, db_phys_bytes) = HyperColumnDb::from_raw_and_drop(raw);

    // --- HyperColumnDB Queries ---
    let (_, prof_db_q1) = session.profile(|| {
        for _ in 0..Q_ITERS {
            let sb: u64 = parallel_map_slices(&db.bytes_sp, 8, |_, s| s.sum_u64())
                .into_iter()
                .sum();
            let sl: u64 = parallel_map_slices(&db.latency_sp, 8, |_, s| s.sum_u64())
                .into_iter()
                .sum();
            assert_eq!(sb + sl, raw_q1_expected);
        }
    });

    // Q2 with W^X JIT SplitPlaneFilterSum (0.5% tail-latency breach)
    let jit_q2 = JitSplitPlaneFilterSum::compile(JitSplitPlaneQuery::for_absolute_range(
        6000, 9950, 10095, 1, 0,
    ))
    .expect("JIT Q2 compile");

    let (_, prof_db_q2) = session.profile(|| {
        for _ in 0..Q_ITERS {
            let (cnt, fsum): (u64, u64) =
                parallel_map_slices(&db.latency_jit_blocks, 8, |_, blk| {
                    let r = jit_q2.execute(blk);
                    (r.count, r.transformed_sum)
                })
                .into_iter()
                .fold((0, 0), |acc, x| (acc.0 + x.0, acc.1 + x.1));
            assert_eq!(cnt, raw_q2_expected_cnt);
            assert_eq!(fsum, raw_q2_expected_sum);
        }
    });

    let (_, prof_db_q3) = session.profile(|| {
        for _ in 0..Q_ITERS {
            let cnt: u64 = parallel_map_slices(&db.device_sp, 8, |_, s| s.count_ge(13_686).0 as u64)
                .into_iter()
                .sum();
            let sb: u64 = parallel_map_slices(&db.bytes_sp, 8, |_, s| s.sum_u64())
                .into_iter()
                .sum();
            assert_eq!(cnt + sb, raw_q3_expected);
        }
    });

    println!(
        "  Table Footprint: Raw={:.1} MiB vs HyperColumnDB={:.1} MiB ({:.2}x compression)",
        raw_bytes as f64 / MIB as f64,
        db_phys_bytes as f64 / MIB as f64,
        raw_bytes as f64 / db_phys_bytes as f64
    );
    println!("  Query                              | Engine        | Latency ms | Log GB/s | Pkg mJ/q | DRAM mJ/q");
    println!("  -----------------------------------+---------------+------------+----------+----------+----------");

    let q1_bytes = (EVENTS * 2 * 4) as f64;
    let q2_bytes = (EVENTS * 4) as f64;
    let q3_bytes = (EVENTS * 2 * 4) as f64;

    for (qname, eng, prof, q_bytes) in [
        ("Q1: Full Time-Series Agg (2 cols)", "Raw Columnar", prof_raw_q1, q1_bytes),
        ("Q1: Full Time-Series Agg (2 cols)", "HyperColumnDB", prof_db_q1, q1_bytes),
        ("Q2: 0.5% SLA Breach (>=9950 us)", "Raw Columnar", prof_raw_q2, q2_bytes),
        ("Q2: 0.5% SLA Breach (>=9950 us)", "HyperCol JIT", prof_db_q2, q2_bytes),
        ("Q3: Windowed Device Rollup (10%)", "Raw Columnar", prof_raw_q3, q3_bytes),
        ("Q3: Windowed Device Rollup (10%)", "HyperColumnDB", prof_db_q3, q3_bytes),
    ] {
        let ms_per_q = (prof.wall_sec * 1e3) / Q_ITERS as f64;
        let gbs = (q_bytes * Q_ITERS as f64 * 1e-9) / prof.wall_sec.max(1e-9);
        let pkg_mj = (prof.pkg_joules * 1e3) / Q_ITERS as f64;
        let dram_mj = (prof.dram_joules * 1e3) / Q_ITERS as f64;
        println!(
            "  {:<34} | {:<13} | {:>10.2} | {:>8.2} | {:>8.2} | {:>9.2}",
            qname, eng, ms_per_q, gbs, pkg_mj, dram_mj
        );
    }

    drop(db);
}

// ============================================================================
// App B: HyperVectorKV (131,072 x 512-dim vectors = 256 MiB FP32 eq.)
// ============================================================================
fn recall_at_k(truth: &[(usize, f32)], cand: &[(usize, f32)], k: usize) -> f64 {
    let truth_set: HashSet<usize> = truth.iter().take(k).map(|&(id, _)| id).collect();
    let hits = cand
        .iter()
        .take(k)
        .filter(|&&(id, _)| truth_set.contains(&id))
        .count();
    (hits as f64) / (k as f64)
}

fn run_app_b_hyper_vector_kv() {
    println!("\n[App B: HyperVectorKV] 131,072 x 512-dim Embeddings (256 MiB FP32 Eq., Top-10 Search)");
    const NUM_VECS: usize = 131_072;
    const DIM: usize = 512;
    const NUM_QUERIES: usize = 8;
    const TOP_K: usize = 10;

    // Generate 131,072 x 512 f32 vectors (256 MiB)
    let mut vecs_f32 = Vec::with_capacity(NUM_VECS * DIM);
    let mut rng = SplitMix64::new(0x5EED_CAFE_0512);
    for v in 0..NUM_VECS {
        // Structured semantic cluster + random residual so Top-10 has meaningful separation
        let cluster = (v % 64) as f32 * 0.05;
        for d in 0..DIM {
            let r = ((rng.next_u32() & 0xFFFF) as f32 / 32768.0) - 1.0;
            let val = if d < 16 { cluster + r * 0.35 } else { r * 0.5 };
            vecs_f32.push(val);
        }
    }

    let mut queries = Vec::with_capacity(NUM_QUERIES);
    for q in 0..NUM_QUERIES {
        let mut qv = Vec::with_capacity(DIM);
        let cluster = (q % 64) as f32 * 0.05;
        for d in 0..DIM {
            let r = ((rng.next_u32() & 0xFFFF) as f32 / 32768.0) - 1.0;
            qv.push(if d < 16 { cluster + r * 0.35 } else { r * 0.5 });
        }
        queries.push(qv);
    }

    let mut session = ProfilerSession::new();
    let fp32_bytes = NUM_VECS * DIM * 4;

    // 1. Exact FP32 AVX2 Baseline
    let fp32_store = Fp32VectorStore::from_f32(&vecs_f32, NUM_VECS, DIM);
    let mut ground_truth: Vec<Vec<(usize, f32)>> = Vec::with_capacity(NUM_QUERIES);
    let (_, prof_fp32) = session.profile(|| {
        for q in &queries {
            ground_truth.push(fp32_store.top_k(q, TOP_K));
        }
    });
    let fp32_phys = fp32_store.compressed_bytes();
    drop(fp32_store);

    // 2. INT8 AVX2 Store
    let int8_store = Int8VectorStore::from_f32(&vecs_f32, NUM_VECS, DIM);
    let mut int8_res = Vec::with_capacity(NUM_QUERIES);
    let (_, prof_int8) = session.profile(|| {
        for q in &queries {
            int8_res.push(int8_store.top_k(q, TOP_K));
        }
    });
    let int8_phys = int8_store.compressed_bytes();
    let int8_recall: f64 = ground_truth
        .iter()
        .zip(int8_res.iter())
        .map(|(t, c)| recall_at_k(t, c, TOP_K))
        .sum::<f64>()
        / NUM_QUERIES as f64;
    drop(int8_store);

    // 3. HyperRAM v2 4-bit Plane-Quantized (vpmaddubsw)
    let q4_store = QuantizedVectorStore::from_f32_4bit(&vecs_f32, NUM_VECS, DIM);
    let mut q4_res = Vec::with_capacity(NUM_QUERIES);
    let (_, prof_q4) = session.profile(|| {
        for q in &queries {
            q4_res.push(q4_store.top_k(q, TOP_K));
        }
    });
    let q4_phys = q4_store.compressed_bytes();
    let q4_recall: f64 = ground_truth
        .iter()
        .zip(q4_res.iter())
        .map(|(t, c)| recall_at_k(t, c, TOP_K))
        .sum::<f64>()
        / NUM_QUERIES as f64;
    drop(q4_store);

    // 4. HyperRAM v2 8+4-bit Split-Plane Quantized (exact & pruned 2-phase)
    let q12_store = QuantizedVectorStore::from_f32_split_12bit(&vecs_f32, NUM_VECS, DIM);
    drop(vecs_f32);

    let mut q12_res = Vec::with_capacity(NUM_QUERIES);
    let (_, prof_q12) = session.profile(|| {
        for q in &queries {
            q12_res.push(q12_store.top_k(q, TOP_K));
        }
    });
    let q12_phys = q12_store.compressed_bytes();
    let q12_recall: f64 = ground_truth
        .iter()
        .zip(q12_res.iter())
        .map(|(t, c)| recall_at_k(t, c, TOP_K))
        .sum::<f64>()
        / NUM_QUERIES as f64;

    let mut q12p_res = Vec::with_capacity(NUM_QUERIES);
    let (_, prof_q12p) = session.profile(|| {
        for q in &queries {
            q12p_res.push(q12_store.top_k_pruned_12bit(q, TOP_K, 128));
        }
    });
    let q12p_recall: f64 = ground_truth
        .iter()
        .zip(q12p_res.iter())
        .map(|(t, c)| recall_at_k(t, c, TOP_K))
        .sum::<f64>()
        / NUM_QUERIES as f64;
    drop(q12_store);

    println!("  Store                      | Phys RAM MiB | Recall@10 | Latency ms/q | Eff BW GB/s | Pkg mJ/q | DRAM mJ/q");
    println!("  ---------------------------+--------------+-----------+--------------+-------------+----------+----------");

    for (name, phys, rec, prof) in [
        ("FP32 AVX2 Baseline", fp32_phys, 1.000, prof_fp32),
        ("INT8 AVX2 Baseline", int8_phys, int8_recall, prof_int8),
        ("HyperRAM v2 4-bit Plane", q4_phys, q4_recall, prof_q4),
        ("HyperRAM v2 8+4-bit Full", q12_phys, q12_recall, prof_q12),
        ("HyperRAM v2 8+4 Pruned128", q12_phys, q12p_recall, prof_q12p),
    ] {
        let ms_q = (prof.wall_sec * 1e3) / NUM_QUERIES as f64;
        let eff_gbs = (fp32_bytes as f64 * NUM_QUERIES as f64 * 1e-9) / prof.wall_sec.max(1e-9);
        let pkg_mj = (prof.pkg_joules * 1e3) / NUM_QUERIES as f64;
        let dram_mj = (prof.dram_joules * 1e3) / NUM_QUERIES as f64;
        println!(
            "  {:<26} | {:>12.2} | {:>9.3} | {:>12.2} | {:>11.2} | {:>8.2} | {:>9.2}",
            name,
            phys as f64 / MIB as f64,
            rec,
            ms_q,
            eff_gbs,
            pkg_mj,
            dram_mj
        );
    }
}
