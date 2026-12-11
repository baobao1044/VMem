// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use crate::{
    FastLanes1024, NativeU16Column, NativeU32Column, NativeU8Column, VortexCascadeColumn,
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
