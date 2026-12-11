// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::hint::black_box;
use std::time::Instant;

use crate::{
    byte_plane::BytePlanePage,
    fast_page_hash64,
    for_pack::{self, raw_avx2_count_ge, raw_avx2_sum_u64, SimdForArray},
    is_zero_page,
    page_ops,
    pages_equal,
};

/// Deterministic SplitMix64 PRNG (zero external crate dependencies).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    #[inline]
    fn next_i32(&mut self) -> i32 {
        self.next_u32() as i32
    }
}

#[test]
fn test_simd_for_all_bit_widths_0_to_32_bit_exact() {
    let mut rng = Rng::new(0x2026_1211_CAFE_BEEF);
    // 2 full 256-element blocks + 37-element tail block = 549 elements
    let total_len = 256 * 2 + 37;

    let mut weights = Vec::with_capacity(total_len);
    for i in 0..total_len {
        let w = match i % 7 {
            0 => i32::MIN,
            1 => i32::MAX,
            2 => 0,
            3 => -1,
            4 => 1,
            _ => rng.next_i32(),
        };
        weights.push(w);
    }

    for bw in 0u8..=32 {
        let max_delta: u32 = match bw {
            0 => 0,
            32 => u32::MAX,
            b => (1u32 << b) - 1,
        };

        let mut data = vec![0u32; total_len];

        // Block 0: low base (1_000 when possible, 0 for bw == 32)
        let base0: u32 = if bw == 32 { 0 } else { 1_000u32.min(u32::MAX - max_delta) };
        data[0] = base0;
        data[1] = base0 + max_delta;
        for slot in &mut data[2..256] {
            let d = if max_delta == 0 {
                0
            } else if bw == 32 {
                rng.next_u32()
            } else {
                rng.next_u32() & max_delta
            };
            *slot = base0 + d;
        }

        // Block 1: maximum possible u32 base (`u32::MAX - max_delta`) to exercise bit 31 (`>= 2^31`)
        let base1: u32 = u32::MAX - max_delta;
        data[256] = base1;
        data[257] = base1 + max_delta;
        for slot in &mut data[258..512] {
            let d = if max_delta == 0 {
                0
            } else if bw == 32 {
                rng.next_u32()
            } else {
                rng.next_u32() & max_delta
            };
            *slot = base1 + d;
        }

        // Block 2 (tail of 37 elements): mid-range base
        let base2: u32 = (u32::MAX - max_delta) / 2;
        data[512] = base2;
        data[513] = base2 + max_delta;
        for slot in &mut data[514..total_len] {
            let d = if max_delta == 0 {
                0
            } else if bw == 32 {
                rng.next_u32()
            } else {
                rng.next_u32() & max_delta
            };
            *slot = base2 + d;
        }

        let arr = SimdForArray::from_slice(&data);
        assert_eq!(arr.len(), total_len);
        assert_eq!(arr.logical_bytes(), total_len * 4);

        // 1. Roundtrip to_vec() (AVX2 + scalar)
        assert_eq!(arr.to_vec(), data, "to_vec mismatch at bw={}", bw);
        let mut scalar_decoded = vec![0u32; total_len];
        arr.decode_all_scalar(&mut scalar_decoded);
        assert_eq!(scalar_decoded, data, "decode_all_scalar mismatch at bw={}", bw);

        // 2. O(1) get(idx) at every index
        for (idx, &expected) in data.iter().enumerate() {
            assert_eq!(
                arr.get(idx),
                expected,
                "get({}) mismatch at bw={}",
                idx,
                bw
            );
        }

        // 3. sum_u64() (AVX2 vs scalar vs raw baseline vs reference)
        let ref_sum: u64 = data
            .iter()
            .fold(0u64, |acc, &v| acc.wrapping_add(v as u64));
        assert_eq!(arr.sum_u64(), ref_sum, "sum_u64 mismatch at bw={}", bw);
        assert_eq!(
            arr.sum_u64_scalar(),
            ref_sum,
            "sum_u64_scalar mismatch at bw={}",
            bw
        );
        assert_eq!(
            raw_avx2_sum_u64(&data),
            ref_sum,
            "raw_avx2_sum_u64 mismatch at bw={}",
            bw
        );
        assert_eq!(
            for_pack::raw_scalar_sum_u64(&data),
            ref_sum,
            "raw_scalar_sum_u64 mismatch at bw={}",
            bw
        );

        // 4. dot_i64() (AVX2 vs scalar vs reference, including u32::MAX * i32::MIN!)
        let ref_dot: i64 = data.iter().zip(&weights).fold(0i64, |acc, (&v, &w)| {
            acc.wrapping_add((v as i64).wrapping_mul(w as i64))
        });
        assert_eq!(
            arr.dot_i64(&weights),
            ref_dot,
            "dot_i64 mismatch at bw={}",
            bw
        );
        assert_eq!(
            arr.dot_i64_scalar(&weights),
            ref_dot,
            "dot_i64_scalar mismatch at bw={}",
            bw
        );

        // 5. count_ge() across boundary & interior thresholds
        let thresholds = [
            0,
            1,
            base0.saturating_sub(1),
            base0,
            base0.saturating_add(1),
            base0.saturating_add(max_delta / 2),
            base0.saturating_add(max_delta),
            base0.saturating_add(max_delta).saturating_add(1),
            base2,
            base2.saturating_add(max_delta / 3),
            0x7FFF_FFFF,
            0x8000_0000,
            base1,
            base1.saturating_add(max_delta / 2),
            u32::MAX - 1,
            u32::MAX,
        ];
        for &th in &thresholds {
            let ref_cnt = data.iter().filter(|&&v| v >= th).count();
            assert_eq!(
                arr.count_ge(th),
                ref_cnt,
                "count_ge({}) mismatch at bw={}",
                th,
                bw
            );
            assert_eq!(
                arr.count_ge_scalar(th),
                ref_cnt,
                "count_ge_scalar({}) mismatch at bw={}",
                th,
                bw
            );
            assert_eq!(
                raw_avx2_count_ge(&data, th),
                ref_cnt,
                "raw_avx2_count_ge({}) mismatch at bw={}",
                th,
                bw
            );
            assert_eq!(
                for_pack::raw_scalar_count_ge(&data, th),
                ref_cnt,
                "raw_scalar_count_ge({}) mismatch at bw={}",
                th,
                bw
            );
        }
    }
}

#[test]
fn test_simd_for_mixed_widths_and_irregular_lengths() {
    // Empty array checks
    let empty = SimdForArray::from_slice(&[]);
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.logical_bytes(), 0);
    assert_eq!(empty.compressed_bytes(), 0);
    assert!(empty.to_vec().is_empty());
    assert_eq!(empty.sum_u64(), 0);
    assert_eq!(empty.dot_i64(&[]), 0);
    assert_eq!(empty.count_ge(0), 0);
    assert_eq!(empty.count_ge(10), 0);

    // Heterogeneous blocks mixing dedicated widths (0, 4, 8, 12, 16, 32) and odd widths (3, 7, 19, 31)
    let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
    let block_widths = [0u8, 4, 8, 12, 16, 32, 1, 3, 7, 11, 19, 25, 31];
    let mut mixed = Vec::new();
    for (bi, &bw) in block_widths.iter().enumerate() {
        let max_d = match bw {
            0 => 0,
            32 => u32::MAX,
            b => (1u32 << b) - 1,
        };
        let base = if bw == 32 { 0 } else { (bi as u32) * 10_000 };
        for i in 0..256 {
            let d = if i == 0 {
                0
            } else if i == 1 || max_d == 0 {
                max_d
            } else if bw == 32 {
                rng.next_u32()
            } else {
                rng.next_u32() & max_d
            };
            mixed.push(base + d);
        }
    }
    // Append 73 tail elements
    for i in 0..73u32 {
        mixed.push(500_000 + (i & 15));
    }

    let arr = SimdForArray::from_slice(&mixed);
    assert_eq!(arr.to_vec(), mixed);
    assert_eq!(arr.sum_u64(), raw_avx2_sum_u64(&mixed));
    assert_eq!(arr.sum_u64(), arr.sum_u64_scalar());

    let weights: Vec<i32> = (0..mixed.len()).map(|_| rng.next_i32()).collect();
    assert_eq!(arr.dot_i64(&weights), arr.dot_i64_scalar(&weights));

    for &len in &[1usize, 7, 8, 9, 31, 32, 33, 255, 256, 257] {
        let sub = &mixed[..len];
        let sub_arr = SimdForArray::from_slice(sub);
        assert_eq!(sub_arr.to_vec(), sub);
        assert_eq!(sub_arr.sum_u64(), raw_avx2_sum_u64(sub));
        assert_eq!(sub_arr.count_ge(25_000), raw_avx2_count_ge(sub, 25_000));
    }
}

#[test]
fn test_byte_plane_page_roundtrip_elision_and_o1_read_u32() {
    let mut rng = Rng::new(0xB17E_91A4_E000_0001);

    // 1. All-zero page (4 constant planes -> 0 payload bytes, 5 compressed bytes)
    let zero_page = [0u8; 4096];
    verify_byte_plane_case(&zero_page, 4, 5);

    // 2. Non-zero constant u32 fill (0xDEAD_BEEF x 1024 -> 4 constant planes, 0 payload bytes!)
    let mut const_u32_page = [0u8; 4096];
    for w in 0..1024 {
        const_u32_page[w * 4..w * 4 + 4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    }
    verify_byte_plane_case(&const_u32_page, 4, 5);

    // 3. 3 constant planes (only byte 0 varies: e.g., 0x4201_0000 + (w & 0xFF))
    let mut one_raw_plane = [0u8; 4096];
    for w in 0..1024 {
        let val = 0x4201_0000u32 | ((w as u32) & 0xFF);
        one_raw_plane[w * 4..w * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    verify_byte_plane_case(&one_raw_plane, 3, 5 + 1024);

    // 4. 2 constant planes (16-bit counter + constant upper 16 bits 0xABCD)
    let mut two_raw_planes = [0u8; 4096];
    for w in 0..1024 {
        let val = 0xABCD_0000u32 | ((w as u32).wrapping_mul(37) & 0xFFFF);
        two_raw_planes[w * 4..w * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    verify_byte_plane_case(&two_raw_planes, 2, 5 + 2048);

    // 5. 1 constant plane (24-bit varying values with constant MSB 0x7F)
    let mut three_raw_planes = [0u8; 4096];
    for w in 0..1024 {
        let val = 0x7F00_0000u32 | (rng.next_u32() & 0x00FF_FFFF);
        three_raw_planes[w * 4..w * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    verify_byte_plane_case(&three_raw_planes, 1, 5 + 3072);

    // 6. 0 constant planes (full 32-bit pseudo-random page)
    let mut four_raw_planes = [0u8; 4096];
    for w in 0..1024 {
        four_raw_planes[w * 4..w * 4 + 4].copy_from_slice(&rng.next_u32().to_le_bytes());
    }
    verify_byte_plane_case(&four_raw_planes, 0, 5 + 4096);

    // 7. Boundary check: single differing byte at word 1023 for each plane 0..4 individually
    for p in 0..4 {
        let mut boundary_page = const_u32_page;
        boundary_page[1023 * 4 + p] ^= 0x01;
        verify_byte_plane_case(&boundary_page, 3, 5 + 1024);
    }
}

fn verify_byte_plane_case(
    page: &[u8; 4096],
    expected_elided: usize,
    expected_compressed_bytes: usize,
) {
    let bp = BytePlanePage::encode(page);
    let bp_scalar = BytePlanePage::encode_scalar(page);
    assert_eq!(bp, bp_scalar, "AVX2 vs scalar BytePlanePage::encode mismatch");
    assert_eq!(bp.elided_planes(), expected_elided);
    assert_eq!(bp.compressed_bytes(), expected_compressed_bytes);
    assert_eq!(bp.payload_bytes(), expected_compressed_bytes - 5);

    // Full-page decode (AVX2 and scalar)
    let decoded = bp.decode();
    assert_eq!(&decoded, page, "BytePlanePage::decode mismatch");

    let mut decoded_scalar = [0u8; 4096];
    bp.decode_into_scalar(&mut decoded_scalar);
    assert_eq!(&decoded_scalar, page, "BytePlanePage::decode_into_scalar mismatch");

    // O(1) read_u32 across all 1024 words without full-page decode
    for w in 0..1024 {
        let expected_u32 = u32::from_le_bytes([
            page[w * 4],
            page[w * 4 + 1],
            page[w * 4 + 2],
            page[w * 4 + 3],
        ]);
        assert_eq!(
            bp.read_u32(w),
            expected_u32,
            "BytePlanePage::read_u32({}) mismatch",
            w
        );
    }
}

#[test]
fn test_avx2_page_primitives() {
    let mut rng = Rng::new(0xFA57_9A6E_8A58_0064);

    // 1. is_zero_page across all 4096 byte positions
    let mut page = [0u8; 4096];
    assert!(is_zero_page(&page));
    assert!(page_ops::is_zero_page_scalar(&page));

    for pos in 0..4096 {
        let bit = 1u8 << (pos & 7);
        page[pos] = bit;
        assert!(!is_zero_page(&page), "is_zero_page missed non-zero byte at {}", pos);
        assert_eq!(is_zero_page(&page), page_ops::is_zero_page_scalar(&page));
        page[pos] = 0;
    }
    assert!(is_zero_page(&page));

    // 2. pages_equal across every 32-byte YMM slot and boundary byte
    let mut page_a = [0u8; 4096];
    for b in &mut page_a {
        *b = rng.next_u32() as u8;
    }
    let mut page_b = page_a;
    assert!(pages_equal(&page_a, &page_a));
    assert!(pages_equal(&page_a, &page_b));
    assert!(page_ops::pages_equal_scalar(&page_a, &page_b));

    for pos in (0..4096).step_by(13).chain([0, 31, 32, 127, 128, 4094, 4095]) {
        page_b[pos] ^= 0x80;
        assert!(
            !pages_equal(&page_a, &page_b),
            "pages_equal missed bit flip at {}",
            pos
        );
        assert_eq!(
            pages_equal(&page_a, &page_b),
            page_ops::pages_equal_scalar(&page_a, &page_b)
        );
        page_b[pos] ^= 0x80;
    }
    assert!(pages_equal(&page_a, &page_b));

    // 3. fast_page_hash64: AVX2 == Scalar bit-exactness + avalanche quality
    let h_zero = fast_page_hash64(&page);
    assert_eq!(h_zero, page_ops::fast_page_hash64_scalar(&page));

    let h_a = fast_page_hash64(&page_a);
    assert_eq!(h_a, page_ops::fast_page_hash64_scalar(&page_a));
    assert_ne!(h_zero, h_a);

    let mut total_hamming: u32 = 0;
    let probes = 128usize;
    for k in 0..probes {
        let pos = (k * 31 + 7) & 4095;
        let bit = 1u8 << (k & 7);
        page_b[pos] ^= bit;
        let h_flipped = fast_page_hash64(&page_b);
        assert_eq!(
            h_flipped,
            page_ops::fast_page_hash64_scalar(&page_b),
            "AVX2 vs scalar hash mismatch at probe {}",
            k
        );
        assert_ne!(h_flipped, h_a, "hash collision on single-bit flip at {}", pos);
        total_hamming += (h_flipped ^ h_a).count_ones();
        page_b[pos] ^= bit;
    }
    let avg_hamming = (total_hamming as f64) / (probes as f64);
    assert!(
        (26.0..=38.0).contains(&avg_hamming),
        "expected ~32-bit avalanche Hamming distance, got {:.2}",
        avg_hamming
    );

    // Swapping two 8-byte lanes must change the hash (lane-order sensitivity)
    page_b.swap(0, 8);
    if page_b != page_a {
        assert_ne!(fast_page_hash64(&page_b), h_a);
    }
}

#[test]
fn bench_out_of_l3_64mb_simd_for_vs_raw_avx2() {
    // 16,777,216 x u32 = 67,108,864 bytes (64.00 MiB > 10.6x the 6 MB L3 cache on i5-8250U!).
    // Peak memory safety: we allocate `raw` (64 MiB) ONCE, and scope each `SimdForArray`
    // (8.8 MiB .. 32.8 MiB) inside `{ ... }` so it is dropped before the next width is constructed.
    // Peak simultaneous heap allocation is strictly <= 96.81 MiB (well below the 128 MB budget!).
    const NUM_ELEMS: usize = 16_777_216;
    const LOGICAL_BYTES: usize = NUM_ELEMS * std::mem::size_of::<u32>();

    #[cfg(debug_assertions)]
    const ITERS: usize = 2;
    #[cfg(not(debug_assertions))]
    const ITERS: usize = 24;

    let mut raw: Vec<u32> = vec![0u32; NUM_ELEMS];

    println!(
        "\n================================================================================"
    );
    println!(
        "HyperRAM Layer 1 (hyperram_simd) Out-of-L3-Cache 64 MiB AVX2 Bandwidth Benchmark"
    );
    println!(
        "Elements: {} x u32 ({:.2} MiB / {:.3} MB, >10.6x 6 MiB L3) | Passes: {} | AVX2: {}",
        NUM_ELEMS,
        (LOGICAL_BYTES as f64) / (1024.0 * 1024.0),
        (LOGICAL_BYTES as f64) / 1e6,
        ITERS,
        cfg!(any(target_arch = "x86", target_arch = "x86_64"))
            && std::is_x86_feature_detected!("avx2")
    );
    println!(
        "--------------------------------------------------------------------------------"
    );

    for &bw in &[4u8, 8, 12, 16] {
        let mask: u32 = (1u32 << bw) - 1;
        // Fill in-place with realistic per-256-block Frame-of-Reference bases + `bw`-bit deltas
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15 ^ (bw as u64);
        for (b_idx, chunk) in raw.chunks_mut(256).enumerate() {
            let base = ((b_idx as u32).wrapping_mul(1_009)) & 0x3FFF_FFFF;
            chunk[0] = base;
            chunk[1] = base + mask;
            for slot in &mut chunk[2..] {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let d = ((state >> 32) as u32) & mask;
                *slot = base + d;
            }
        }

        // Warmup & measure fair raw AVX2 baseline on the exact 64 MiB buffer
        let expected_sum = raw_avx2_sum_u64(black_box(&raw));
        let mut raw_acc = 0u64;
        let t_raw = Instant::now();
        for _ in 0..ITERS {
            raw_acc = raw_acc.wrapping_add(black_box(raw_avx2_sum_u64(black_box(&raw))));
        }
        let raw_secs = t_raw.elapsed().as_secs_f64();
        black_box(raw_acc);

        // Build compressed SimdForArray (scoped so it drops immediately after this width!)
        let simd_arr = SimdForArray::from_slice(&raw);
        let comp_bytes = simd_arr.compressed_bytes();
        let cr = (LOGICAL_BYTES as f64) / (comp_bytes as f64);

        // Verify bit-exact sum before timing
        let warm_simd = simd_arr.sum_u64();
        assert_eq!(warm_simd, expected_sum, "64 MiB sum mismatch at bw={}", bw);

        let mut simd_acc = 0u64;
        let t_simd = Instant::now();
        for _ in 0..ITERS {
            simd_acc = simd_acc.wrapping_add(black_box(black_box(&simd_arr).sum_u64()));
        }
        let simd_secs = t_simd.elapsed().as_secs_f64();
        assert_eq!(simd_acc, raw_acc);

        let total_logical_bytes = (LOGICAL_BYTES as f64) * (ITERS as f64);
        let total_phys_bytes = (comp_bytes as f64) * (ITERS as f64);

        let raw_gbs = total_logical_bytes / 1e9 / raw_secs;
        let raw_gibs = total_logical_bytes / (1024.0 * 1024.0 * 1024.0) / raw_secs;
        let simd_logical_gbs = total_logical_bytes / 1e9 / simd_secs;
        let simd_logical_gibs = total_logical_bytes / (1024.0 * 1024.0 * 1024.0) / simd_secs;
        let simd_phys_gbs = total_phys_bytes / 1e9 / simd_secs;
        let speedup = simd_logical_gbs / raw_gbs;

        println!(
            "bw={:2}-bit | Compressed: {:5.2} MiB ({:.2}x CR) | raw_avx2_sum_u64: {:6.2} GB/s ({:5.2} GiB/s) | SimdForArray::sum_u64: {:6.2} GB/s ({:5.2} GiB/s, phys DRAM {:5.2} GB/s) | Speedup: {:.2}x",
            bw,
            (comp_bytes as f64) / (1024.0 * 1024.0),
            cr,
            raw_gbs,
            raw_gibs,
            simd_logical_gbs,
            simd_logical_gibs,
            simd_phys_gbs,
            speedup
        );

        #[cfg(not(debug_assertions))]
        if bw <= 8 {
            assert!(
                simd_logical_gbs > raw_gbs,
                "Expected in-register SimdForArray::sum_u64 ({:.2} GB/s) to beat raw_avx2_sum_u64 ({:.2} GB/s) at bw={}",
                simd_logical_gbs,
                raw_gbs,
                bw
            );
        }

        drop(simd_arr);
    }
    println!(
        "================================================================================\n"
    );
}
