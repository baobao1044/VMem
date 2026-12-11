// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Sub-Suite 2 (`bench-jit-fusion` — Checkbox 2):
//! Strict `W^X` AVX2 JIT Operator Fusion (`Filter + GroupBy + Sum` and `Filter + DotI8`).
//!
//! Out-of-L3 (`32.00 MiB` logical) multi-selectivity (`1%, 5%, 25%, 50%`) comparison of:
//! - `UnfusedMaterializingBaseline` (Pass 1 AVX2 -> `Vec<u32>` selection vector -> Pass 2 gather)
//! - `InterpretedFusedBaseline` (1024-tuple vectorized bytecode expression + mask buffer)
//! - **`JitFusedFilterGroupBySum`** & **`JitFusedFilterDotI8`** (`PAGE_READWRITE -> PAGE_EXECUTE_READ`)
//! across both `1T` and `8T` (`std::thread::scope`) with live Intel RAPL `PKG & DRAM mJ`.

use std::thread;

use hyperram_jit_fusion::{
    scalar_filter_dot_i8, scalar_filter_groupby_sum, FusedDotResult, InterpretedFusedBaseline,
    JitFusedFilterDotI8, JitFusedFilterGroupBySum, UnfusedMaterializingBaseline,
    FORBIDDEN_PAGE_EXECUTE_READWRITE, MAX_GROUPS, PAGE_EXECUTE_READ,
};
use hyperram_profiler::ProfilerSession;

use crate::common::{
    profile_window_rapl, SplitMix64, SuiteMemGuard, WindowProfile, MIB,
};

/// `8,388,608` rows x `(filter_u8: 1B + group_u8: 1B + val_u16: 2B) = 4 B/row = 32.00 MiB` logical (`5.33x` L3).
pub const GROUPBY_FULL_ROWS: usize = 8_388_608;
/// `11,184,896` rows (`43,691 * 256`, divisible by `8` threads x `32` SIMD lanes) x `3 B/row = 32.00 MiB` logical.
pub const DOT_FULL_ROWS: usize = 11_184_896;
const THREADS_8T: usize = 8;

/// Exact selectivities over uniform `filter_u8 in 0..200`:
/// `0..=1` = 1.0%, `0..=9` = 5.0%, `0..=49` = 25.0%, `0..=99` = 50.0%.
pub const SELECTIVITY_SPECS: [(&str, u8, u8); 4] = [
    (" 1%", 0, 1),
    (" 5%", 0, 9),
    ("25%", 0, 49),
    ("50%", 0, 99),
];

#[derive(Debug, Clone)]
pub struct JitSelectivityRow {
    pub sel_label: &'static str,
    pub lo: u8,
    pub hi: u8,
    pub unfused_1t: WindowProfile,
    pub interp_1t: WindowProfile,
    pub jit_1t: WindowProfile,
    pub unfused_8t: WindowProfile,
    pub interp_8t: WindowProfile,
    pub jit_8t: WindowProfile,
}

#[derive(Debug, Clone)]
pub struct JitFusionReport {
    pub groupby_logical_bytes: usize,
    pub dot_logical_bytes: usize,
    pub wx_protect_groupby: u32,
    pub wx_protect_dot: u32,
    pub groupby_rows: Vec<JitSelectivityRow>,
    pub dot_rows: Vec<JitSelectivityRow>,
}

fn fold_counts_sums(counts: &[u64; MAX_GROUPS], sums: &[u64; MAX_GROUPS]) -> u64 {
    let mut h = 0u64;
    for g in 0..MAX_GROUPS {
        h = h
            .wrapping_mul(131)
            .wrapping_add(counts[g] ^ sums[g].rotate_left(17));
    }
    h
}

fn run_groupby_mt<F>(
    filter: &[u8],
    group: &[u8],
    val: &[u16],
    threads: usize,
    worker: F,
) -> ([u64; MAX_GROUPS], [u64; MAX_GROUPS])
where
    F: Fn(&[u8], &[u8], &[u16], &mut [u64; MAX_GROUPS], &mut [u64; MAX_GROUPS]) + Sync,
{
    let n = filter.len();
    let nt = threads.max(1);
    let raw_chunk = n.div_ceil(nt);
    // Align per-thread chunk to 32-byte AVX2 vector boundary.
    let chunk_len = ((raw_chunk + 31) & !31).max(32);

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        let mut start = 0usize;
        while start < n {
            let end = (start + chunk_len).min(n);
            let f_s = &filter[start..end];
            let g_s = &group[start..end];
            let v_s = &val[start..end];
            let w_ref = &worker;
            handles.push(s.spawn(move || {
                let mut c = [0u64; MAX_GROUPS];
                let mut sm = [0u64; MAX_GROUPS];
                w_ref(f_s, g_s, v_s, &mut c, &mut sm);
                (c, sm)
            }));
            start = end;
        }
        let mut total_c = [0u64; MAX_GROUPS];
        let mut total_s = [0u64; MAX_GROUPS];
        for h in handles {
            let (c, sm) = h.join().expect("groupby worker panicked");
            for g in 0..MAX_GROUPS {
                total_c[g] += c[g];
                total_s[g] += sm[g];
            }
        }
        (total_c, total_s)
    })
}

fn run_dot_mt<F>(
    filter: &[u8],
    x: &[u8],
    w: &[i8],
    threads: usize,
    worker: F,
) -> FusedDotResult
where
    F: Fn(&[u8], &[u8], &[i8]) -> FusedDotResult + Sync,
{
    let n = filter.len();
    let nt = threads.max(1);
    let raw_chunk = n.div_ceil(nt);
    let chunk_len = ((raw_chunk + 31) & !31).max(32);

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        let mut start = 0usize;
        while start < n {
            let end = (start + chunk_len).min(n);
            let f_s = &filter[start..end];
            let x_s = &x[start..end];
            let w_s = &w[start..end];
            let w_ref = &worker;
            handles.push(s.spawn(move || w_ref(f_s, x_s, w_s)));
            start = end;
        }
        let mut total = FusedDotResult::default();
        for h in handles {
            let part = h.join().expect("dot worker panicked");
            total.count += part.count;
            total.dot += part.dot;
        }
        total
    })
}

pub fn run_jit_fusion_suite(
    guard: &mut SuiteMemGuard,
    session: &mut ProfilerSession,
    groupby_rows_len: usize,
    dot_rows_len: usize,
    min_window_ms: u64,
) -> JitFusionReport {
    let groupby_logical_bytes = groupby_rows_len * 4;
    let dot_logical_bytes = dot_rows_len * 3;

    // ========================================================================
    // Workload A: Filter(u8) + GroupBy(u8 in 0..64) + Count/Sum(u16)
    // ========================================================================
    let mut wx_protect_groupby = 0u32;
    let mut groupby_rows = Vec::with_capacity(SELECTIVITY_SPECS.len());
    {
        let mut rng = SplitMix64::new(0xF05E_2026_0002_AAAA);
        let mut filter_u8 = vec![0u8; groupby_rows_len];
        let mut group_u8 = vec![0u8; groupby_rows_len];
        let mut val_u16 = vec![0u16; groupby_rows_len];

        for i in 0..groupby_rows_len {
            let r = rng.next_u64();
            filter_u8[i] = ((r as u32) % 200) as u8;
            group_u8[i] = ((r >> 32) & 63) as u8;
            val_u16[i] = (((r >> 40) as u16) & 0x0FFF) + 10;
        }
        guard.sample("JIT GroupBy columns allocated (32 MiB)");

        for &(sel_label, lo, hi) in &SELECTIVITY_SPECS {
            let unfused = UnfusedMaterializingBaseline::new(lo, hi);
            let interp = InterpretedFusedBaseline::from_range(lo, hi);
            let jit = JitFusedFilterGroupBySum::compile(lo, hi, MAX_GROUPS)
                .expect("JitFusedFilterGroupBySum::compile");

            let mbi = jit
                .executable_buffer()
                .query_kernel_wx_protection()
                .expect("VirtualQuery W^X check");
            assert_eq!(mbi.protect, PAGE_EXECUTE_READ);
            assert_ne!(mbi.protect, FORBIDDEN_PAGE_EXECUTE_READWRITE);
            wx_protect_groupby = mbi.protect;

            // Bit-exact verification across scalar, unfused, interpreted, and JIT (1T & 8T)!
            let mut ref_c = [0u64; MAX_GROUPS];
            let mut ref_s = [0u64; MAX_GROUPS];
            scalar_filter_groupby_sum(
                &filter_u8,
                &group_u8,
                &val_u16,
                lo,
                hi,
                &mut ref_c,
                &mut ref_s,
            );

            let mut c_tmp = [0u64; MAX_GROUPS];
            let mut s_tmp = [0u64; MAX_GROUPS];
            unfused.execute_groupby_sum(&filter_u8, &group_u8, &val_u16, &mut c_tmp, &mut s_tmp);
            guard.sample("JIT GroupBy Unfused selection vector");
            assert_eq!((c_tmp, s_tmp), (ref_c, ref_s));

            c_tmp.fill(0);
            s_tmp.fill(0);
            interp.execute_groupby_sum(&filter_u8, &group_u8, &val_u16, &mut c_tmp, &mut s_tmp);
            assert_eq!((c_tmp, s_tmp), (ref_c, ref_s));

            c_tmp.fill(0);
            s_tmp.fill(0);
            jit.execute(&filter_u8, &group_u8, &val_u16, &mut c_tmp, &mut s_tmp);
            assert_eq!((c_tmp, s_tmp), (ref_c, ref_s));

            let mt_jit = run_groupby_mt(&filter_u8, &group_u8, &val_u16, THREADS_8T, |f, g, v, c, sm| {
                jit.execute(f, g, v, c, sm);
            });
            assert_eq!(mt_jit, (ref_c, ref_s));

            let unfused_1t =
                profile_window_rapl(session, groupby_logical_bytes, min_window_ms, 2, || {
                    let mut c = [0u64; MAX_GROUPS];
                    let mut sm = [0u64; MAX_GROUPS];
                    unfused.execute_groupby_sum(&filter_u8, &group_u8, &val_u16, &mut c, &mut sm);
                    fold_counts_sums(&c, &sm)
                });
            let interp_1t =
                profile_window_rapl(session, groupby_logical_bytes, min_window_ms, 2, || {
                    let mut c = [0u64; MAX_GROUPS];
                    let mut sm = [0u64; MAX_GROUPS];
                    interp.execute_groupby_sum(&filter_u8, &group_u8, &val_u16, &mut c, &mut sm);
                    fold_counts_sums(&c, &sm)
                });
            let jit_1t =
                profile_window_rapl(session, groupby_logical_bytes, min_window_ms, 2, || {
                    let mut c = [0u64; MAX_GROUPS];
                    let mut sm = [0u64; MAX_GROUPS];
                    jit.execute(&filter_u8, &group_u8, &val_u16, &mut c, &mut sm);
                    fold_counts_sums(&c, &sm)
                });

            let unfused_8t =
                profile_window_rapl(session, groupby_logical_bytes, min_window_ms, 2, || {
                    let (c, sm) = run_groupby_mt(
                        &filter_u8,
                        &group_u8,
                        &val_u16,
                        THREADS_8T,
                        |f, g, v, c, sm| {
                            unfused.execute_groupby_sum(f, g, v, c, sm);
                        },
                    );
                    fold_counts_sums(&c, &sm)
                });
            let interp_8t =
                profile_window_rapl(session, groupby_logical_bytes, min_window_ms, 2, || {
                    let (c, sm) = run_groupby_mt(
                        &filter_u8,
                        &group_u8,
                        &val_u16,
                        THREADS_8T,
                        |f, g, v, c, sm| {
                            interp.execute_groupby_sum(f, g, v, c, sm);
                        },
                    );
                    fold_counts_sums(&c, &sm)
                });
            let jit_8t =
                profile_window_rapl(session, groupby_logical_bytes, min_window_ms, 2, || {
                    let (c, sm) = run_groupby_mt(
                        &filter_u8,
                        &group_u8,
                        &val_u16,
                        THREADS_8T,
                        |f, g, v, c, sm| {
                            jit.execute(f, g, v, c, sm);
                        },
                    );
                    fold_counts_sums(&c, &sm)
                });

            groupby_rows.push(JitSelectivityRow {
                sel_label,
                lo,
                hi,
                unfused_1t,
                interp_1t,
                jit_1t,
                unfused_8t,
                interp_8t,
                jit_8t,
            });
        }

        // Explicitly drop all 32 MiB GroupBy columns before allocating DotI8 columns!
        drop(val_u16);
        drop(group_u8);
        drop(filter_u8);
    }

    // ========================================================================
    // Workload B: Branchless Filter(u8) + DotI8(x_u8 * w_i8)
    // ========================================================================
    let mut wx_protect_dot = 0u32;
    let mut dot_rows = Vec::with_capacity(SELECTIVITY_SPECS.len());
    {
        let mut rng = SplitMix64::new(0xF05E_2026_0002_BBBB);
        let mut filter_u8 = vec![0u8; dot_rows_len];
        let mut x_u8 = vec![0u8; dot_rows_len];
        let mut w_i8 = vec![0i8; dot_rows_len];

        for i in 0..dot_rows_len {
            let r = rng.next_u64();
            filter_u8[i] = ((r as u32) % 200) as u8;
            x_u8[i] = ((r >> 32) & 0xFF) as u8;
            w_i8[i] = ((r >> 40) & 0xFF) as i8;
        }
        guard.sample("JIT DotI8 columns allocated (32 MiB)");

        for &(sel_label, lo, hi) in &SELECTIVITY_SPECS {
            let unfused = UnfusedMaterializingBaseline::new(lo, hi);
            let interp = InterpretedFusedBaseline::from_range(lo, hi);
            let jit =
                JitFusedFilterDotI8::compile(lo, hi).expect("JitFusedFilterDotI8::compile");

            let mbi = jit
                .executable_buffer()
                .query_kernel_wx_protection()
                .expect("VirtualQuery W^X check");
            assert_eq!(mbi.protect, PAGE_EXECUTE_READ);
            assert_ne!(mbi.protect, FORBIDDEN_PAGE_EXECUTE_READWRITE);
            wx_protect_dot = mbi.protect;

            let truth = scalar_filter_dot_i8(&filter_u8, &x_u8, &w_i8, lo, hi);
            let u_res = unfused.execute_dot_i8(&filter_u8, &x_u8, &w_i8);
            guard.sample("JIT DotI8 Unfused selection vector");
            assert_eq!(u_res, truth);
            assert_eq!(interp.execute_dot_i8(&filter_u8, &x_u8, &w_i8), truth);
            assert_eq!(jit.execute(&filter_u8, &x_u8, &w_i8), truth);
            assert_eq!(
                run_dot_mt(&filter_u8, &x_u8, &w_i8, THREADS_8T, |f, x, w| {
                    jit.execute(f, x, w)
                }),
                truth
            );

            let unfused_1t =
                profile_window_rapl(session, dot_logical_bytes, min_window_ms, 2, || {
                    let r = unfused.execute_dot_i8(&filter_u8, &x_u8, &w_i8);
                    r.count ^ (r.dot as u64)
                });
            let interp_1t =
                profile_window_rapl(session, dot_logical_bytes, min_window_ms, 2, || {
                    let r = interp.execute_dot_i8(&filter_u8, &x_u8, &w_i8);
                    r.count ^ (r.dot as u64)
                });
            let jit_1t =
                profile_window_rapl(session, dot_logical_bytes, min_window_ms, 2, || {
                    let r = jit.execute(&filter_u8, &x_u8, &w_i8);
                    r.count ^ (r.dot as u64)
                });

            let unfused_8t =
                profile_window_rapl(session, dot_logical_bytes, min_window_ms, 2, || {
                    let r = run_dot_mt(&filter_u8, &x_u8, &w_i8, THREADS_8T, |f, x, w| {
                        unfused.execute_dot_i8(f, x, w)
                    });
                    r.count ^ (r.dot as u64)
                });
            let interp_8t =
                profile_window_rapl(session, dot_logical_bytes, min_window_ms, 2, || {
                    let r = run_dot_mt(&filter_u8, &x_u8, &w_i8, THREADS_8T, |f, x, w| {
                        interp.execute_dot_i8(f, x, w)
                    });
                    r.count ^ (r.dot as u64)
                });
            let jit_8t =
                profile_window_rapl(session, dot_logical_bytes, min_window_ms, 2, || {
                    let r = run_dot_mt(&filter_u8, &x_u8, &w_i8, THREADS_8T, |f, x, w| {
                        jit.execute(f, x, w)
                    });
                    r.count ^ (r.dot as u64)
                });

            dot_rows.push(JitSelectivityRow {
                sel_label,
                lo,
                hi,
                unfused_1t,
                interp_1t,
                jit_1t,
                unfused_8t,
                interp_8t,
                jit_8t,
            });
        }

        drop(w_i8);
        drop(x_u8);
        drop(filter_u8);
    }

    JitFusionReport {
        groupby_logical_bytes,
        dot_logical_bytes,
        wx_protect_groupby,
        wx_protect_dot,
        groupby_rows,
        dot_rows,
    }
}

fn print_jit_table(title: &str, logical_bytes: usize, rows: &[JitSelectivityRow]) {
    println!(
        "\n--- {title} ({:.2} MiB Logical = {:.2}x L3 Cache) ---",
        logical_bytes as f64 / MIB as f64,
        logical_bytes as f64 / (6.0 * MIB as f64)
    );
    println!(
        "  {:>4} | {:>19} | {:>19} | {:>19} | {:>13} | {:>19} | {:>19} | {:>19} | {:>13}",
        "Sel",
        "Unfused 1T(GB/s,mJ)",
        "Interp 1T(GB/s,mJ)",
        "W^X JIT 1T(GB/s,mJ)",
        "1T Speedup",
        "Unfused 8T(GB/s,mJ)",
        "Interp 8T(GB/s,mJ)",
        "W^X JIT 8T(GB/s,mJ)",
        "8T Speedup"
    );
    println!(
        "  -----+---------------------+---------------------+---------------------+---------------+---------------------+---------------------+---------------------+--------------"
    );
    for r in rows {
        let sp1_u = r.jit_1t.logical_gbps / r.unfused_1t.logical_gbps.max(1e-9);
        let sp1_i = r.jit_1t.logical_gbps / r.interp_1t.logical_gbps.max(1e-9);
        let sp8_u = r.jit_8t.logical_gbps / r.unfused_8t.logical_gbps.max(1e-9);
        let sp8_i = r.jit_8t.logical_gbps / r.interp_8t.logical_gbps.max(1e-9);
        println!(
            "  {:>4} | {:>6.2} ({:>6.2} mJ) | {:>6.2} ({:>6.2} mJ) | {:>6.2} ({:>6.2} mJ) | {:>4.2}x / {:>4.2}x | {:>6.2} ({:>6.2} mJ) | {:>6.2} ({:>6.2} mJ) | {:>6.2} ({:>6.2} mJ) | {:>4.2}x / {:>4.2}x",
            r.sel_label,
            r.unfused_1t.logical_gbps,
            r.unfused_1t.pkg_mj,
            r.interp_1t.logical_gbps,
            r.interp_1t.pkg_mj,
            r.jit_1t.logical_gbps,
            r.jit_1t.pkg_mj,
            sp1_u,
            sp1_i,
            r.unfused_8t.logical_gbps,
            r.unfused_8t.pkg_mj,
            r.interp_8t.logical_gbps,
            r.interp_8t.pkg_mj,
            r.jit_8t.logical_gbps,
            r.jit_8t.pkg_mj,
            sp8_u,
            sp8_i,
        );
    }
    println!("  (Speedup column shows `JIT vs Unfused / JIT vs Interpreted`)");
}

pub fn run() {
    println!("================================================================================");
    println!("  [CHECKBOX 2] `bench-jit-fusion` — W^X AVX2 JIT Operator Fusion (32 MiB Out-of-L3)");
    println!("  Workloads: Filter+GroupBy(64)+Sum & Branchless Filter+DotI8 | 1%, 5%, 25%, 50%");
    println!("================================================================================");
    let mut guard = SuiteMemGuard::enter("bench-jit-fusion");
    let mut session = ProfilerSession::new();

    let rep = run_jit_fusion_suite(
        &mut guard,
        &mut session,
        GROUPBY_FULL_ROWS,
        DOT_FULL_ROWS,
        65,
    );
    println!(
        "  [W^X VirtualQuery Proof] GroupBy JIT Protect = 0x{:02X} (PAGE_EXECUTE_READ) | DotI8 JIT Protect = 0x{:02X} (PAGE_EXECUTE_READ) | RWX (0x40) = FORBIDDEN",
        rep.wx_protect_groupby, rep.wx_protect_dot
    );
    print_jit_table(
        "Workload A: JitFusedFilterGroupBySum (filter_u8 + group_u8[64] + val_u16)",
        rep.groupby_logical_bytes,
        &rep.groupby_rows,
    );
    print_jit_table(
        "Workload B: JitFusedFilterDotI8 (filter_u8 + x_u8 * w_i8 via vpmaddubsw)",
        rep.dot_logical_bytes,
        &rep.dot_rows,
    );

    drop(rep);
    drop(session);
    let _ = guard.finish();
}
