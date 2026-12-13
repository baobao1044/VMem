// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use crate::{
    AlpF64Column, FastLanes1024, FsstSymbolColumn, NativeU16Column, NativeU32Column,
    NativeU8Column, VortexCascadeColumn,
};
use std::time::Instant;

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 16) as u32
    }
}

#[test]
fn test_native_narrow_columns_unsigned_boundaries_and_tails() {
    let mut rng = XorShift64::new(0x1122_3344);

    // Reject out-of-range slices cleanly
    assert!(NativeU8Column::try_from_slice(&[10, 266]).is_none());
    assert!(NativeU16Column::try_from_slice(&[10, 70_000]).is_none());

    for &len in &[0usize, 1, 15, 16, 17, 31, 32, 33, 255, 256, 257, 17_123] {
        // 1. NativeU8Column (include 0, 127, 128, 255 unsigned sign-bit boundaries)
        let src_u8: Vec<u32> = (0..len)
            .map(|i| {
                100_000
                    + match i % 5 {
                        0 => 0,
                        1 => 127,
                        2 => 128,
                        3 => 255,
                        _ => rng.next_u32() % 256,
                    }
            })
            .collect();
        let col_u8 = NativeU8Column::from_slice(&src_u8);
        assert_eq!(col_u8.to_vec(), src_u8);
        let exp_sum8: u64 = src_u8.iter().map(|&x| x as u64).sum();
        assert_eq!(col_u8.sum_u64(), exp_sum8);
        assert_eq!(col_u8.sum_u64_scalar(), exp_sum8);
        for &th in &[0, 100_000, 100_001, 100_127, 100_128, 100_255, 100_256, u32::MAX] {
            let exp_c = src_u8.iter().filter(|&&x| x >= th).count();
            assert_eq!(col_u8.count_ge(th), exp_c);
            assert_eq!(col_u8.count_ge_scalar(th), exp_c);
        }

        // 2. NativeU16Column (include 0, 32767, 32768, 65535 unsigned sign-bit boundaries + >16384 flush)
        let src_u16: Vec<u32> = (0..len)
            .map(|i| {
                500_000
                    + match i % 5 {
                        0 => 0,
                        1 => 32767,
                        2 => 32768,
                        3 => 65535,
                        _ => rng.next_u32() % 65536,
                    }
            })
            .collect();
        let col_u16 = NativeU16Column::from_slice(&src_u16);
        assert_eq!(col_u16.to_vec(), src_u16);
        let exp_sum16: u64 = src_u16.iter().map(|&x| x as u64).sum();
        assert_eq!(col_u16.sum_u64(), exp_sum16);
        assert_eq!(col_u16.sum_u64_scalar(), exp_sum16);
        for &th in &[
            0, 500_000, 500_001, 532_767, 532_768, 565_535, 565_536, u32::MAX,
        ] {
            let exp_c = src_u16.iter().filter(|&&x| x >= th).count();
            assert_eq!(col_u16.count_ge(th), exp_c);
            assert_eq!(col_u16.count_ge_scalar(th), exp_c);
        }

        // 3. NativeU32Column (include 0, i32::MAX, 2^31, u32::MAX)
        let src_u32: Vec<u32> = (0..len)
            .map(|i| match i % 5 {
                0 => 0,
                1 => 0x7FFF_FFFF,
                2 => 0x8000_0000,
                3 => u32::MAX,
                _ => rng.next_u32(),
            })
            .collect();
        let col_u32 = NativeU32Column::from_slice(&src_u32);
        assert_eq!(col_u32.to_vec(), src_u32);
        let exp_sum32: u64 = src_u32.iter().map(|&x| x as u64).sum();
        assert_eq!(col_u32.sum_u64(), exp_sum32);
        assert_eq!(col_u32.sum_u64_scalar(), exp_sum32);
        for &th in &[0, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX - 1, u32::MAX] {
            let exp_c = src_u32.iter().filter(|&&x| x >= th).count();
            assert_eq!(col_u32.count_ge(th), exp_c);
            assert_eq!(col_u32.count_ge_scalar(th), exp_c);
        }
    }
}

#[test]
fn test_fastlanes1024_all_33_bitwidths_and_pfor_exceptions() {
    let mut rng = XorShift64::new(0xFA57_1024);

    // Exhaustively test every bit-width `bw in 0..=32` (both specialized and general `vpsrlvd` paths!)
    for bw in 0u8..=32 {
        let len = 1024 + 317; // 1 full block + 1 partial tail block
        let mut data = Vec::with_capacity(len);
        for i in 0..len {
            let base = 1234u32;
            let delta = if bw == 0 {
                0
            } else if bw == 32 {
                if i % 8 == 0 {
                    0
                } else if i % 8 == 1 {
                    u32::MAX - base
                } else {
                    rng.next_u32() % (u32::MAX - base)
                }
            } else {
                let hi = (1u32 << bw) - 1;
                if i % 8 == 0 {
                    0
                } else if i % 8 == 1 {
                    hi // dense high-bit values prevent PFOR from shrinking below `bw`
                } else {
                    rng.next_u32() & hi
                }
            };
            data.push(base + delta);
        }

        let fl = FastLanes1024::from_slice(&data);
        assert_eq!(fl.block_metas()[0].bit_width, bw, "expected exact bw={}", bw);
        assert_eq!(fl.to_vec(), data, "get/to_vec mismatch at bw={}", bw);

        let exp_sum: u64 = data.iter().map(|&x| x as u64).sum();
        assert_eq!(fl.sum_u64(), exp_sum, "AVX2 sum_u64 mismatch at bw={}", bw);
        assert_eq!(
            fl.sum_u64_scalar(),
            exp_sum,
            "scalar sum_u64 mismatch at bw={}",
            bw
        );

        let mid = if bw == 0 {
            1234
        } else if bw == 32 {
            u32::MAX / 2
        } else {
            1234 + (1u32 << (bw - 1))
        };
        for &th in &[0, 1234, 1235, mid, u32::MAX] {
            let exp_c = data.iter().filter(|&&x| x >= th).count();
            assert_eq!(
                fl.count_ge(th),
                exp_c,
                "AVX2 count_ge mismatch at bw={}, th={}",
                bw,
                th
            );
            assert_eq!(
                fl.count_ge_scalar(th),
                exp_c,
                "scalar count_ge mismatch at bw={}, th={}",
                bw,
                th
            );
        }
    }

    // Skewed 8-bit / 12-bit + ~1% huge PFOR exceptions
    let n = 8192 + 519;
    let skewed: Vec<u32> = (0..n)
        .map(|_| {
            let r = rng.next_u32() % 1000;
            if r < 990 {
                5000 + (rng.next_u32() % 256)
            } else {
                5000 + 1_000_000 + (rng.next_u32() % 10_000_000)
            }
        })
        .collect();
    let fl_skew = FastLanes1024::from_slice(&skewed);
    assert!(
        fl_skew.total_exceptions() > 0,
        "Expected PFOR exceptions to be chosen on 99% 8-bit + 1% 24-bit data"
    );
    assert_eq!(fl_skew.to_vec(), skewed);
    let exp_sum: u64 = skewed.iter().map(|&x| x as u64).sum();
    assert_eq!(fl_skew.sum_u64(), exp_sum);
    for &th in &[0, 5000, 5128, 5255, 5256, 1_005_000, 5_000_000, u32::MAX] {
        let exp_c = skewed.iter().filter(|&&x| x >= th).count();
        assert_eq!(fl_skew.count_ge(th), exp_c);
        assert_eq!(fl_skew.count_ge_scalar(th), exp_c);
    }
}

#[test]
fn test_vortex_cascade_all_node_types_and_cross_competitor_agreement() {
    let mut rng = XorShift64::new(0x7087_EC55);
    let mut mixed = Vec::new();

    // Chunk 0 (1024): ConstantRun
    mixed.extend(std::iter::repeat(42_000u32).take(1024));

    // Chunk 1 (1024): RunEndEncoded (8 long runs of widely spaced values)
    for r in 0..8u32 {
        mixed.extend(std::iter::repeat(10_000 + r * 500_000).take(128));
    }

    // Chunk 2 (1024): Dict8 + BitPackCodes (12 distinct widely spaced values including u32::MAX!)
    let palette = [
        7u32,
        999,
        12_345,
        88_888,
        555_555,
        2_000_000,
        9_999_999,
        50_000_000,
        250_000_000,
        1_000_000_000,
        0x8000_0005,
        u32::MAX,
    ];
    for _ in 0..1024 {
        mixed.push(palette[(rng.next_u32() as usize) % palette.len()]);
    }

    // Chunk 3 (1024): FoR + BitPack + SparsePatches (12-bit + 0.5% outliers)
    for _ in 0..1024 {
        if rng.next_u32() % 200 == 0 {
            mixed.push(20_000 + 900_000 + (rng.next_u32() % 100_000));
        } else {
            mixed.push(20_000 + (rng.next_u32() % 4096));
        }
    }

    // Chunk 4 (333 tail): Dict8 tail chunk to verify zero-padded tail compensation on Dict8!
    for _ in 0..333 {
        mixed.push(palette[(rng.next_u32() as usize) % palette.len()]);
    }

    let vortex = VortexCascadeColumn::from_slice(&mixed);
    let counts = vortex.encoding_counts();
    assert!(counts.constant_chunks >= 1, "missing Constant chunk: {:?}", counts);
    assert!(counts.run_end_chunks >= 1, "missing RunEnd chunk: {:?}", counts);
    assert!(counts.dict_chunks >= 2, "missing Dict8 chunks: {:?}", counts);
    assert!(counts.for_bitpack_chunks >= 1, "missing FoR chunk: {:?}", counts);

    let fl = FastLanes1024::from_slice(&mixed);
    let raw = NativeU32Column::from_slice(&mixed);

    assert_eq!(vortex.to_vec(), mixed);
    assert_eq!(fl.to_vec(), mixed);

    let exp_sum = raw.sum_u64();
    assert_eq!(vortex.sum_u64(), exp_sum);
    assert_eq!(vortex.sum_u64_scalar(), exp_sum);
    assert_eq!(fl.sum_u64(), exp_sum);

    let thresholds = [
        0u32,
        7,
        8,
        10_000,
        20_000,
        22_048,
        42_000,
        42_001,
        555_555,
        2_000_000,
        0x8000_0005,
        u32::MAX - 1,
        u32::MAX,
    ];
    for &th in &thresholds {
        let exp_c = raw.count_ge(th);
        assert_eq!(vortex.count_ge(th), exp_c, "Vortex AVX2 mismatch th={}", th);
        assert_eq!(
            vortex.count_ge_scalar(th),
            exp_c,
            "Vortex scalar mismatch th={}",
            th
        );
        assert_eq!(fl.count_ge(th), exp_c, "FastLanes mismatch th={}", th);
    }
}

#[test]
fn test_competitors_benchmark_out_of_l3() {
    // 2,097,152 u32s = 8.00 MiB logical (> 6 MiB L3 cache, peak RAM < 32 MiB <= 64 MiB!)
    let n = 2_097_152usize;
    let logical_bytes = (n * 4) as f64;
    let mut rng = XorShift64::new(0xC049_E717);

    // 1. 8-bit & 16-bit benchmark data for NativeNarrow baselines
    let data_8bit: Vec<u32> = (0..n).map(|_| 10_000 + (rng.next_u32() % 250)).collect();
    let data_12bit: Vec<u32> = (0..n).map(|_| 10_000 + (rng.next_u32() % 4096)).collect();
    let data_skew_outliers: Vec<u32> = (0..n)
        .map(|i| {
            let chunk_kind = (i >> 10) % 8;
            if chunk_kind == 0 {
                // Constant chunk
                12_345
            } else if chunk_kind == 1 {
                // Run-end encoded chunk (16 runs of length 64)
                10_000 + (((i & 1023) >> 6) as u32) * 1_000
            } else if chunk_kind == 2 {
                // Low-cardinality dictionary chunk (16 status codes)
                10_000 + ((rng.next_u32() % 16) * 200)
            } else {
                // 12-bit + 0.4% >12-bit outliers
                let r = rng.next_u32() % 1000;
                if r < 996 {
                    10_000 + (rng.next_u32() % 4096)
                } else {
                    10_000 + 50_000 + (rng.next_u32() % 500_000)
                }
            }
        })
        .collect();

    let iters = 35usize;

    let col_u8 = NativeU8Column::from_slice(&data_8bit);
    let col_u16 = NativeU16Column::from_slice(&data_12bit);
    let col_u32 = NativeU32Column::from_slice(&data_skew_outliers);
    let col_fl = FastLanes1024::from_slice(&data_skew_outliers);
    let col_vx = VortexCascadeColumn::from_slice(&data_skew_outliers);

    // Cross-verify 100% bit-exact agreement on the 2M-element benchmark column!
    let truth_sum = col_u32.sum_u64();
    let truth_ge = col_u32.count_ge(13_650);
    assert_eq!(col_fl.sum_u64(), truth_sum);
    assert_eq!(col_vx.sum_u64(), truth_sum);
    assert_eq!(col_fl.count_ge(13_650), truth_ge);
    assert_eq!(col_vx.count_ge(13_650), truth_ge);

    macro_rules! bench_col {
        ($col:expr, $th:expr) => {{
            let t0 = Instant::now();
            let mut s = 0u64;
            for _ in 0..iters {
                s = s.wrapping_add(std::hint::black_box(&$col).sum_u64());
            }
            let sum_gbs = (logical_bytes * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;
            std::hint::black_box(s);

            let t1 = Instant::now();
            let mut c = 0usize;
            for _ in 0..iters {
                c += std::hint::black_box(&$col).count_ge(std::hint::black_box($th));
            }
            let ge_gbs = (logical_bytes * iters as f64) / t1.elapsed().as_secs_f64() / 1e9;
            std::hint::black_box(c);
            (sum_gbs, ge_gbs)
        }};
    }

    let (u8_sum, u8_ge) = bench_col!(col_u8, 10_200);
    let (u16_sum, u16_ge) = bench_col!(col_u16, 13_650);
    let (u32_sum, u32_ge) = bench_col!(col_u32, 13_650);
    let (fl_sum, fl_ge) = bench_col!(col_fl, 13_650);
    let (vx_sum, vx_ge) = bench_col!(col_vx, 13_650);

    println!("\n=== HyperRAM v2 Competitors (8.00 MiB logical u32 equivalent) ===");
    println!(
        "  NativeU8Column    ({:5.2} MiB, {:.2}x) : sum_u64={:7.2} GB/s | count_ge={:7.2} GB/s",
        col_u8.compressed_bytes() as f64 / 1048576.0,
        logical_bytes / col_u8.compressed_bytes() as f64,
        u8_sum,
        u8_ge
    );
    println!(
        "  NativeU16Column   ({:5.2} MiB, {:.2}x) : sum_u64={:7.2} GB/s | count_ge={:7.2} GB/s",
        col_u16.compressed_bytes() as f64 / 1048576.0,
        logical_bytes / col_u16.compressed_bytes() as f64,
        u16_sum,
        u16_ge
    );
    println!(
        "  NativeU32Column   ({:5.2} MiB, {:.2}x) : sum_u64={:7.2} GB/s | count_ge={:7.2} GB/s",
        col_u32.compressed_bytes() as f64 / 1048576.0,
        logical_bytes / col_u32.compressed_bytes() as f64,
        u32_sum,
        u32_ge
    );
    println!(
        "  FastLanes1024     ({:5.2} MiB, {:.2}x) : sum_u64={:7.2} GB/s | count_ge={:7.2} GB/s (exceptions={})",
        col_fl.compressed_bytes() as f64 / 1048576.0,
        logical_bytes / col_fl.compressed_bytes() as f64,
        fl_sum,
        fl_ge,
        col_fl.total_exceptions()
    );
    println!(
        "  VortexCascade     ({:5.2} MiB, {:.2}x) : sum_u64={:7.2} GB/s | count_ge={:7.2} GB/s ({:?})",
        col_vx.compressed_bytes() as f64 / 1048576.0,
        logical_bytes / col_vx.compressed_bytes() as f64,
        vx_sum,
        vx_ge,
        col_vx.encoding_counts()
    );
}

#[test]
fn test_alp_f64_lossless_ieee754_special_values_and_bw32() {
    // 1. Empty column edge case
    let empty = AlpF64Column::from_slice(&[]);
    assert!(empty.is_empty());
    assert_eq!(empty.sum_f64(), 0.0);
    assert_eq!(empty.count_between_f64(-10.0, 10.0), 0);
    assert_eq!(empty.filtered_sum_f64(-10.0, 10.0), (0, 0.0));

    // 2. Decimal financial/sensor values + special IEEE-754 bit patterns (-0.0, subnormal, Inf, NaN,bw=32)
    let mut rng = XorShift64::new(0xA170_2026);
    for &len in &[1usize, 17, 1023, 1024, 1025, 4321] {
        let mut raw = Vec::with_capacity(len);
        for i in 0..len {
            let v = if i % 199 == 0 {
                -0.0f64
            } else if i % 251 == 0 {
                std::f64::consts::PI * ((i as f64) + 0.123456789123)
            } else if i % 313 == 0 {
                f64::from_bits(1) // smallest positive subnormal
            } else if (i / 1024) == 2 {
                // Force full 32-bit unsigned delta >= 2^31 (`_mm_cvtepi32_pd` sign-bit boundary!)
                let u: u32 = if i % 3 == 0 {
                    0
                } else if i % 3 == 1 {
                    0xFFFF_FFF0
                } else {
                    0x8000_0123 + (rng.next_u32() & 0x3FFF_FFFF)
                };
                (u as f64) * 0.01 - 5_000_000.0
            } else {
                let cents = -25_000i64 + ((rng.next_u32() % 90_000) as i64);
                (cents as f64) * 0.01
            };
            raw.push(v);
        }

        let alp = AlpF64Column::from_slice(&raw);
        assert_eq!(alp.len(), len);
        let decoded = alp.to_vec();
        assert_eq!(decoded.len(), len);
        for i in 0..len {
            assert_eq!(
                alp.get(i).to_bits(),
                raw[i].to_bits(),
                "ALP get({i}) bit mismatch on len={len}"
            );
            assert_eq!(
                decoded[i].to_bits(),
                raw[i].to_bits(),
                "ALP AVX2 decode({i}) bit mismatch on len={len}"
            );
        }

        let exp_sum: f64 = raw.iter().copied().sum();
        let got_sum = alp.sum_f64();
        let got_sum_scalar = alp.sum_f64_scalar();
        assert!((got_sum - exp_sum).abs() <= 1e-7 * exp_sum.abs().max(1.0));
        assert!((got_sum_scalar - exp_sum).abs() <= 1e-7 * exp_sum.abs().max(1.0));

        for &(lo, hi) in &[(-100.0, 250.50), (0.0, 0.0), (10.25, -5.0), (-1e12, 1e12)] {
            let exp_cnt = raw.iter().filter(|&&v| v >= lo && v <= hi).count();
            let exp_fsum: f64 = raw.iter().copied().filter(|&v| v >= lo && v <= hi).sum();
            assert_eq!(alp.count_between_f64(lo, hi), exp_cnt);
            assert_eq!(alp.count_between_f64_scalar(lo, hi), exp_cnt);
            let (fc, fs) = alp.filtered_sum_f64(lo, hi);
            assert_eq!(fc, exp_cnt);
            assert!((fs - exp_fsum).abs() <= 1e-7 * exp_fsum.abs().max(1.0));
        }
    }

    // 3. Explicit NaN & +-Infinity lossless bit-exactness + ordered comparison exclusion
    let specials = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0,
        0.0,
        42.25,
        -19.75,
    ];
    let alp_sp = AlpF64Column::from_slice(&specials);
    for (i, &v) in specials.iter().enumerate() {
        assert_eq!(alp_sp.get(i).to_bits(), v.to_bits());
        assert_eq!(alp_sp.to_vec()[i].to_bits(), v.to_bits());
    }
    assert_eq!(alp_sp.count_between_f64(-100.0, 100.0), 4); // -0.0, 0.0, 42.25, -19.75 (NaN & +-Inf excluded)
    assert_eq!(alp_sp.count_between_f64(f64::NAN, 100.0), 0);

    // 4. High-exponent `e = 17..=18` and high-factor `f = 14 > 10` exact decimal quantization (`0` exceptions!)
    let exp18_vec: Vec<f64> = (0..1024)
        .map(|i| ((1_000_000 + i as i64) as f64) * 1e-18)
        .collect();
    let alp_e18 = AlpF64Column::from_slice(&exp18_vec);
    assert_eq!(alp_e18.block_metas()[0].exp_e, 18);
    assert_eq!(
        alp_e18.total_exceptions(),
        0,
        "18-decimal floats within 2^51 must quantize at e=18 with 0 exceptions"
    );
    for (i, &v) in exp18_vec.iter().enumerate() {
        assert_eq!(alp_e18.get(i).to_bits(), v.to_bits());
        assert_eq!(alp_e18.to_vec()[i].to_bits(), v.to_bits());
    }

    let fac14_vec: Vec<f64> = (0..1024)
        .map(|i| ((50_000 + (i as i64) * 100_000_000_000_000 - 50_000) as f64) * 1e-18)
        .collect();
    let alp_f14 = AlpF64Column::from_slice(&fac14_vec);
    assert_eq!(alp_f14.total_exceptions(), 0);
    for (i, &v) in fac14_vec.iter().enumerate() {
        assert_eq!(alp_f14.get(i).to_bits(), v.to_bits());
    }
}

#[test]
fn test_fsst_symbol_column_lossless_escapes_and_queries() {
    let empty = FsstSymbolColumn::from_strs(&[]);
    assert!(empty.is_empty());
    assert_eq!(empty.count_eq("x"), 0);
    assert_eq!(empty.count_prefix("x"), 0);
    assert!(empty.groupby_filtered_sum_u32(&[], 0).is_empty());

    // Include empty strings, multi-byte UTF-8 Vietnamese/emoji, long URLs, and >190 distinct ASCII/UTF-8 bytes
    let catalog = [
        "",
        "https://api.vmem.io/v5/infer/qwen4",
        "https://api.vmem.io/v5/embed/rabitq",
        "https://cdn.vmem.io/assets/hero.svg",
        "https://docs.vmem.io/vi/kien-truc-v5",
        "VMem đột phá vượt trần phần cứng 🚀",
        "short",
        "https://api.vmem.io/v5/kv/quest-prune?budget=0.10&gqa=8",
    ];
    let n = 3_111usize;
    let mut rows = Vec::with_capacity(n);
    let mut vals = Vec::with_capacity(n);
    let mut rng = XorShift64::new(0xF557_2020);
    for i in 0..n {
        if i % 377 == 0 {
            // Diverse byte patterns exercising `0xFF` escape paths
            rows.push(format!("custom://{i:06x}/Δ-{}-Ω", (i * 73) % 997));
        } else {
            rows.push(catalog[(rng.next_u32() as usize) % catalog.len()].to_owned());
        }
        vals.push((rng.next_u32() % 1000) + 1);
    }

    let fsst = FsstSymbolColumn::from_strings(&rows);
    assert_eq!(fsst.len(), n);
    assert_eq!(fsst.to_strings(), rows);
    for i in (0..n).step_by(97) {
        assert_eq!(fsst.get_string(i), rows[i]);
    }
    assert!(
        fsst.compression_ratio() > 1.8,
        "Expected FSST compression > 1.8x on URL corpus, got {:.2}x",
        fsst.compression_ratio()
    );

    for needle in [
        "",
        "https://api.vmem.io/v5/infer/qwen4",
        "VMem đột phá vượt trần phần cứng 🚀",
        "non_existent_url_xyz",
    ] {
        let exp = rows.iter().filter(|s| s.as_str() == needle).count() as u64;
        assert_eq!(fsst.count_eq(needle), exp, "FSST count_eq mismatch for `{needle}`");
    }

    for prefix in ["", "https://api.vmem.io/", "https://", "custom://", "zzz://"] {
        let exp = rows.iter().filter(|s| s.starts_with(prefix)).count() as u64;
        assert_eq!(
            fsst.count_prefix(prefix),
            exp,
            "FSST count_prefix mismatch for `{prefix}`"
        );
    }

    let min_v = 500u32;
    let got_gb = fsst.groupby_filtered_sum_u32(&vals, min_v);
    let mut truth_map = std::collections::BTreeMap::<String, (u64, u64)>::new();
    for (s, &v) in rows.iter().zip(&vals) {
        if v >= min_v {
            let e = truth_map.entry(s.clone()).or_insert((0, 0));
            e.0 += 1;
            e.1 += v as u64;
        }
    }
    let exp_gb: Vec<(String, u64, u64)> = truth_map
        .into_iter()
        .map(|(k, (c, sm))| (k, c, sm))
        .collect();
    assert_eq!(got_gb, exp_gb);
}

#[test]
fn test_alp_and_fsst_adversarial_ulp_overflow_and_block_boundaries() {
    fn next_up(x: f64) -> f64 {
        if x.is_nan() || x == f64::INFINITY {
            return x;
        }
        if x == 0.0 {
            return f64::from_bits(1);
        }
        let b = x.to_bits();
        f64::from_bits(if x > 0.0 { b + 1 } else { b - 1 })
    }
    fn next_down(x: f64) -> f64 {
        -next_up(-x)
    }

    // 1. ALP safe-integer limit `±(1i64 << 51)` + NaN payloads + subnormals + 1-ULP grid probes
    let limit = (1i64 << 51) as f64;
    let mut vals = vec![
        -limit - 1024.0,
        -limit,
        -limit + 1.0,
        limit - 1.0,
        limit,
        limit + 1024.0,
        f64::MIN,
        f64::MAX,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::from_bits(0x000F_FFFF_FFFF_FFFF),
        f64::from_bits(0x800F_FFFF_FFFF_FFFF),
        f64::from_bits(0x7FF8_0000_0000_0042),
        f64::from_bits(0xFFF8_0000_0000_0099),
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0,
        0.0,
    ];
    for i in 0..1030i64 {
        vals.push(((i - 515) as f64) * 0.01);
    }
    let col = AlpF64Column::from_slice(&vals);
    let dec = col.to_vec();
    for (i, &v) in vals.iter().enumerate() {
        assert_eq!(col.get(i).to_bits(), v.to_bits(), "get bit mismatch at {i}");
        assert_eq!(dec[i].to_bits(), v.to_bits(), "avx2 bit mismatch at {i}");
    }

    for &anchor in &[-5.15, -0.01, 0.0, 0.29, 5.14, limit - 1.0] {
        for lo in [next_down(anchor), anchor, next_up(anchor)] {
            for hi in [next_down(anchor), anchor, next_up(anchor), anchor + 1.0] {
                let exp_c = vals.iter().filter(|&&v| v >= lo && v <= hi).count();
                assert_eq!(col.count_between_f64(lo, hi), exp_c);
                assert_eq!(col.count_between_f64_scalar(lo, hi), exp_c);
                let (fc, _) = col.filtered_sum_f64(lo, hi);
                let (fcs, _) = col.filtered_sum_f64_scalar(lo, hi);
                assert_eq!(fc, exp_c);
                assert_eq!(fcs, exp_c);
            }
        }
    }

    // 1b. Periodic stride-32 `NaN`/`+-Inf` sentinels must not blind `choose_alp_exponents`
    let stride_nan_block: Vec<f64> = (0..1024)
        .map(|i| {
            if i % 32 == 0 {
                if i % 64 == 0 {
                    f64::NAN
                } else {
                    f64::INFINITY
                }
            } else {
                ((10_000 + i * 3) as f64) * 0.01
            }
        })
        .collect();
    let alp_stride = AlpF64Column::from_slice(&stride_nan_block);
    assert_eq!(
        alp_stride.total_exceptions(),
        32,
        "Expected only 32 true NaN/Inf exceptions on stride-32 sentinel block, got {}",
        alp_stride.total_exceptions()
    );
    for (i, &v) in stride_nan_block.iter().enumerate() {
        assert_eq!(alp_stride.get(i).to_bits(), v.to_bits());
    }

    // 2. FSST across block boundaries `N = 0, 1, 1023, 1024, 1025, 4095, 4096, 4097`
    for &n in &[0usize, 1, 1023, 1024, 1025, 4095, 4096, 4097] {
        let rows: Vec<String> = (0..n)
            .map(|i| match i % 6 {
                0 => String::new(),
                1 => "a".to_owned(),
                2 => format!("https://edge.vmem.io/s/{:04}/αβγ", i % 300),
                3 => "x".repeat(260),
                4 => format!("prefix-collision-{:03}", i % 17),
                _ => "🚀🔥✨UTF8-4B-tail".to_owned(),
            })
            .collect();
        let weights: Vec<u32> = (0..n).map(|i| (i as u32 * 37) % 100).collect();
        let fsst = FsstSymbolColumn::from_strings(&rows);
        assert_eq!(fsst.len(), n);
        assert_eq!(fsst.to_strings(), rows);
        for needle in ["", "a", &"x".repeat(260), "missing"] {
            let exp = rows.iter().filter(|s| s.as_str() == needle).count() as u64;
            assert_eq!(fsst.count_eq(needle), exp);
        }
        for pfx in ["", "https://edge.vmem.io/s/00", "prefix-collision-", &"x".repeat(259), "zzz"] {
            let exp = rows.iter().filter(|s| s.starts_with(pfx)).count() as u64;
            assert_eq!(fsst.count_prefix(pfx), exp);
        }
        let got_gb = fsst.groupby_filtered_sum_u32(&weights, 50);
        let mut truth = std::collections::BTreeMap::<String, (u64, u64)>::new();
        for (s, &w) in rows.iter().zip(&weights) {
            if w >= 50 {
                let e = truth.entry(s.clone()).or_insert((0, 0));
                e.0 += 1;
                e.1 += w as u64;
            }
        }
        let exp_gb: Vec<(String, u64, u64)> =
            truth.into_iter().map(|(k, (c, sm))| (k, c, sm)).collect();
        assert_eq!(got_gb, exp_gb);
    }
}
