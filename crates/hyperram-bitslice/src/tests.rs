// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use crate::{
    harley_seal_popcnt_planes, raw_avx2_count_between, raw_avx2_count_ge, raw_avx2_sum_u64,
    BsiColumn,
};
use std::hint::black_box;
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
        (self.next_u64() >> 32) as u32
    }
}

fn verify_bitmap_exact(data: &[u32], bitmap: &[u64], threshold: u32) {
    assert_eq!(bitmap.len(), data.len().div_ceil(64));
    for (idx, &v) in data.iter().enumerate() {
        let bit = ((bitmap[idx >> 6] >> (idx & 63)) & 1) == 1;
        assert_eq!(
            bit,
            v >= threshold,
            "bitmap mismatch at idx={idx}, val={v}, threshold={threshold}"
        );
    }
    // Verify trailing padding bits in the final u64 word are strictly 0.
    let rem = data.len() & 63;
    if rem != 0 {
        let last = *bitmap.last().unwrap();
        assert_eq!(
            last >> rem,
            0,
            "non-zero trailing padding bits in filter_ge_bitmap for len={}",
            data.len()
        );
    }
}

#[test]
fn test_empty_and_constant_blocks() {
    let empty = BsiColumn::from_slice(&[]);
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.compressed_bytes(), 0);
    assert_eq!(empty.sum_u64(), 0);
    assert_eq!(empty.count_ge(0).0, 0);
    assert_eq!(empty.count_between(0, 100).0, 0);
    assert!(empty.filter_ge_bitmap(0).is_empty());

    let constant = vec![42_000u32; 777];
    let col = BsiColumn::from_slice(&constant);
    assert_eq!(col.len(), 777);
    assert_eq!(col.total_bitplanes(), 0, "constant blocks must store 0 bitplanes");
    assert_eq!(col.sum_u64(), 777 * 42_000);
    assert_eq!(col.sum_u64_scalar(), 777 * 42_000);

    for idx in [0, 1, 63, 64, 255, 256, 512, 776] {
        assert_eq!(col.get(idx), 42_000);
    }

    let (c_eq, stats_eq) = col.count_ge(42_000);
    assert_eq!(c_eq, 777);
    assert_eq!(stats_eq.bitplanes_read, 0);

    let (c_gt, stats_gt) = col.count_ge(42_001);
    assert_eq!(c_gt, 0);
    assert_eq!(stats_gt.bitplanes_read, 0);

    verify_bitmap_exact(&constant, &col.filter_ge_bitmap(42_000), 42_000);
    verify_bitmap_exact(&constant, &col.filter_ge_bitmap(42_001), 42_001);
}

#[test]
fn test_all_bit_widths_0_to_24_and_full_u32_fuzz() {
    let mut rng = XorShift64::new(0xB51C_0100_2026_CAFE);

    // Exhaustively test bit widths k in 0..=24 (plus 28, 32) across varied non-multiple-of-256 lengths.
    let lengths = [1usize, 7, 63, 64, 65, 127, 128, 191, 192, 255, 256, 257, 511, 513, 1029];
    let mut widths: Vec<u8> = (0..=24).collect();
    widths.push(28);
    widths.push(32);

    for &k in &widths {
        let len = lengths[(k as usize) % lengths.len()];
        let base = rng.next_u32() >> 2;
        let mask: u32 = if k == 0 {
            0
        } else if k == 32 {
            u32::MAX
        } else {
            (1u32 << k) - 1
        };

        let mut data = Vec::with_capacity(len);
        for _ in 0..len {
            let delta = rng.next_u32() & mask;
            let val = if k == 32 {
                delta
            } else {
                base.saturating_add(delta)
            };
            data.push(val);
        }

        let col = BsiColumn::from_slice(&data);
        assert_eq!(col.len(), len);
        assert_eq!(col.to_vec(), data, "roundtrip mismatch for bit_width={k}");

        let expected_sum: u64 = data.iter().map(|&x| x as u64).sum();
        assert_eq!(col.sum_u64(), expected_sum, "sum_u64 mismatch for k={k}");
        assert_eq!(col.sum_u64_scalar(), expected_sum, "sum_u64_scalar mismatch for k={k}");
        assert_eq!(raw_avx2_sum_u64(&data), expected_sum);

        // Verify Harley-Seal CSA matches exact bit-plane popcount across all planes.
        let exact_popcnt: u64 = col
            .bitplanes()
            .iter()
            .map(|p| {
                (p.0[0].count_ones()
                    + p.0[1].count_ones()
                    + p.0[2].count_ones()
                    + p.0[3].count_ones()) as u64
            })
            .sum();
        assert_eq!(harley_seal_popcnt_planes(col.bitplanes()), exact_popcnt);

        // Test diverse thresholds including boundaries, powers-of-two offsets, and extremes.
        let sample_val = data[len / 2];
        let thresholds = [
            0,
            1,
            base.saturating_sub(1),
            base,
            base.saturating_add(1),
            base.saturating_add(1 << (k.min(20) / 2)),
            sample_val.saturating_sub(1),
            sample_val,
            sample_val.saturating_add(1),
            u32::MAX - 1,
            u32::MAX,
        ];

        for &th in &thresholds {
            let expected_ge = data.iter().filter(|&&x| x >= th).count();
            let (got_ge, stats_avx2) = col.count_ge(th);
            let (got_ge_scalar, stats_scalar) = col.count_ge_scalar(th);
            assert_eq!(got_ge, expected_ge, "count_ge mismatch k={k}, th={th}");
            assert_eq!(got_ge_scalar, expected_ge);
            assert_eq!(stats_avx2, stats_scalar, "AVX2 vs scalar BsiScanStats diverged");
            assert_eq!(raw_avx2_count_ge(&data, th), expected_ge);

            let (bm, bm_stats) = col.filter_ge_bitmap_with_stats(th);
            let (bm_scalar, _) = col.filter_ge_bitmap_scalar(th);
            assert_eq!(bm, bm_scalar);
            assert_eq!(bm_stats, stats_avx2);
            let bm_ones: usize = bm.iter().map(|w| w.count_ones() as usize).sum();
            assert_eq!(bm_ones, expected_ge);
            verify_bitmap_exact(&data, &bm, th);
        }

        // Test double-bounded count_between across edge ranges.
        for _ in 0..8 {
            let a = thresholds[(rng.next_u32() as usize) % thresholds.len()];
            let b = thresholds[(rng.next_u32() as usize) % thresholds.len()];
            let (lo, hi) = if rng.next_u32() & 7 == 0 {
                (a.max(b), a.min(b)) // intentionally test empty inverted lo > hi
            } else {
                (a.min(b), a.max(b))
            };

            let expected_btw = data.iter().filter(|&&x| x >= lo && x <= hi).count();
            let (got_btw, stats_btw) = col.count_between(lo, hi);
            let (got_btw_scalar, stats_btw_scalar) = col.count_between_scalar(lo, hi);
            assert_eq!(got_btw, expected_btw, "count_between mismatch k={k} [{lo}, {hi}]");
            assert_eq!(got_btw_scalar, expected_btw);
            assert_eq!(stats_btw, stats_btw_scalar);
            assert_eq!(raw_avx2_count_between(&data, lo, hi), expected_btw);
        }
    }
}

#[test]
fn test_early_exit_skips_dram_bitplanes() {
    let mut rng = XorShift64::new(0xEA21_7E81_7000_1234);
    let n = 65_536usize; // 256 blocks of 256 tuples, 16-bit uniform deltas [0..65535]
    let mut data = Vec::with_capacity(n);
    for _ in 0..n {
        data.push(10_000 + (rng.next_u32() & 0xFFFF));
    }

    let col = BsiColumn::from_slice(&data);
    assert_eq!(col.total_bitplanes(), 256 * 16);

    // 1) Arbitrary fine-grained threshold (low bits non-zero, e.g. 47_319):
    //    On 256 uniform tuples, undecided halves every bit-plane (~256 -> 128 -> ... -> 0 in ~9 planes),
    //    skipping ~40%+ of the 16 bit-planes!
    let (cnt_fine, stats_fine) = col.count_ge(47_319);
    assert_eq!(cnt_fine, raw_avx2_count_ge(&data, 47_319));
    assert!(
        stats_fine.bitplanes_read < (stats_fine.total_bitplanes * 65) / 100,
        "expected undecided==0 early exit to read <65% of bitplanes, got {}/{}",
        stats_fine.bitplanes_read,
        stats_fine.total_bitplanes
    );

    // 2) Coarse aligned threshold: build 16-bit blocks with exact [0..=65535] range so
    //    target=32768 (0x8000) decides every 16-bit block in 1 single MSB plane out of 16
    //    (256 / 4096 planes read = 93.75% DRAM bit-planes skipped!).
    let mut anchored: Vec<u32> = data.iter().map(|&x| (x - 10_000) & 0xFFFF).collect();
    for blk in anchored.chunks_mut(256) {
        blk[0] = 0;
        blk[1] = 65_535;
    }
    let col_anchored = BsiColumn::from_slice(&anchored);
    assert_eq!(col_anchored.total_bitplanes(), 256 * 16);
    let (cnt_msb, stats_msb) = col_anchored.count_ge(32_768);
    assert_eq!(cnt_msb, raw_avx2_count_ge(&anchored, 32_768));
    assert_eq!(
        stats_msb.bitplanes_read, 256,
        "threshold=0x8000 must decide every 16-bit block in exactly 1 MSB plane (256/4096 read)"
    );
    assert!(stats_msb.skipped_ratio() > 0.93);
}

#[test]
fn bench_out_of_l3_bsi_throughput() {
    // 8,388,608 x u32 = 32.0 MiB logical -> 12.50 MiB compressed (> 2.08x larger than 6 MiB L3!),
    // while keeping peak simultaneous RAM <= 44.5 MiB (strictly <= 64 MiB guard!).
    const N: usize = 8 * 1024 * 1024;
    const PASSES: usize = 12;

    let mut rng = XorShift64::new(0x5EED_10B5_1000_2026);
    let mut raw = Vec::with_capacity(N);
    // 12-bit dynamic range (0..4095) + slowly drifting block base -> k = 12 bit-planes (1.50 B/elem payload).
    for i in 0..N {
        let base = ((i >> 8) as u32) * 4;
        raw.push(base + (rng.next_u32() & 0x0FFF));
    }

    let col = BsiColumn::from_slice(&raw);
    let logical_bytes = (N * core::mem::size_of::<u32>()) as f64;
    let compressed_bytes = col.compressed_bytes() as f64;

    // Correctness check before timing
    let ref_sum = raw_avx2_sum_u64(&raw);
    assert_eq!(col.sum_u64(), ref_sum);

    // Threshold in active range across blocks AND an entire-column local-delta filter
    let mid_base = ((N >> 9) as u32) * 4;
    let thresh_selective = mid_base + 3072; // prunes ~50% blocks via zone-map + MSB early exit on active blocks
    // Also build a uniform-base 12-bit dataset benchmark without block-metadata pruning so pure bit-plane
    // AVX2 boolean algebra + MSB early exit is measured across 100% of blocks!
    for v in raw.iter_mut() {
        *v &= 0x0FFF;
    }
    let col_uniform = BsiColumn::from_slice(&raw);
    let ref_uniform_sum = raw_avx2_sum_u64(&raw);
    let ref_uniform_ge = raw_avx2_count_ge(&raw, 3000);
    let ref_uniform_btw = raw_avx2_count_between(&raw, 1024, 3072);

    assert_eq!(col_uniform.sum_u64(), ref_uniform_sum);
    assert_eq!(col_uniform.count_ge(3000).0, ref_uniform_ge);
    assert_eq!(col_uniform.count_between(1024, 3072).0, ref_uniform_btw);
    assert_eq!(col.count_ge(thresh_selective).0, col.count_ge_scalar(thresh_selective).0);
    drop(col); // Keep peak RAM low!

    // Warmup
    black_box(raw_avx2_sum_u64(black_box(&raw)));
    black_box(col_uniform.sum_u64());
    black_box(col_uniform.count_ge(3000));

    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..PASSES {
        acc ^= raw_avx2_sum_u64(black_box(&raw));
    }
    let dt_raw_sum = t0.elapsed().as_secs_f64();
    black_box(acc);

    let t0 = Instant::now();
    let mut acc_cnt = 0usize;
    for _ in 0..PASSES {
        acc_cnt ^= raw_avx2_count_ge(black_box(&raw), black_box(3000));
    }
    let dt_raw_ge = t0.elapsed().as_secs_f64();
    black_box(acc_cnt);

    // Drop raw 16 MiB Vec before timing compressed BSI scans so peak RAM stays minimal (~6.3 MiB)!
    drop(raw);

    let t0 = Instant::now();
    let mut bsi_acc = 0u64;
    for _ in 0..PASSES {
        bsi_acc ^= col_uniform.sum_u64();
    }
    let dt_bsi_sum = t0.elapsed().as_secs_f64();
    black_box(bsi_acc);

    let t0 = Instant::now();
    let mut bsi_ge_acc = 0usize;
    let mut last_stats_ge = Default::default();
    for _ in 0..PASSES {
        let (c, st) = col_uniform.count_ge(black_box(3000));
        bsi_ge_acc ^= c;
        last_stats_ge = st;
    }
    let dt_bsi_ge = t0.elapsed().as_secs_f64();
    black_box(bsi_ge_acc);

    let t0 = Instant::now();
    let mut bsi_btw_acc = 0usize;
    let mut last_stats_btw = Default::default();
    for _ in 0..PASSES {
        let (c, st) = col_uniform.count_between(black_box(1024), black_box(3072));
        bsi_btw_acc ^= c;
        last_stats_btw = st;
    }
    let dt_bsi_btw = t0.elapsed().as_secs_f64();
    black_box(bsi_btw_acc);

    let total_logical_gb = (logical_bytes * PASSES as f64) / 1e9;
    let total_comp_gb = (compressed_bytes * PASSES as f64) / 1e9;
    let read_ge_gb = ((last_stats_ge.bitplanes_read * 32 + col_uniform.num_blocks() * 16) as f64
        * PASSES as f64)
        / 1e9;
    let read_btw_gb = ((last_stats_btw.bitplanes_read * 32 + col_uniform.num_blocks() * 16) as f64
        * PASSES as f64)
        / 1e9;

    println!(
        "\n=== HyperRAM v2 `BsiColumn` (12-bit, 32.0 MiB Logical -> {:.2} MiB Compressed = 2.08x L3, {} Passes) ===",
        compressed_bytes / (1024.0 * 1024.0),
        PASSES
    );
    println!(
        "  Raw u32 AVX2 sum_u64     : {:6.2} GB/s logical",
        total_logical_gb / dt_raw_sum
    );
    println!(
        "  Raw u32 AVX2 count_ge    : {:6.2} GB/s logical",
        total_logical_gb / dt_raw_ge
    );
    println!(
        "  BsiColumn sum_u64        : {:6.2} GB/s effective logical | {:6.2} GB/s physical DRAM",
        total_logical_gb / dt_bsi_sum,
        total_comp_gb / dt_bsi_sum
    );
    println!(
        "  BsiColumn count_ge(3000) : {:6.2} GB/s effective logical | {:6.2} GB/s actual planes ({}/{} planes read = {:.1}% DRAM skipped!)",
        total_logical_gb / dt_bsi_ge,
        read_ge_gb / dt_bsi_ge,
        last_stats_ge.bitplanes_read,
        last_stats_ge.total_bitplanes,
        last_stats_ge.skipped_ratio() * 100.0
    );
    println!(
        "  BsiColumn count_between  : {:6.2} GB/s effective logical | {:6.2} GB/s actual planes ({}/{} planes read = {:.1}% DRAM skipped!)",
        total_logical_gb / dt_bsi_btw,
        read_btw_gb / dt_bsi_btw,
        last_stats_btw.bitplanes_read,
        last_stats_btw.total_bitplanes,
        last_stats_btw.skipped_ratio() * 100.0
    );
}
