// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Master HyperRAM v1.1 + v2 Verification, Competitor Duel, Adaptive Cost-Model & Applications Crate.

pub mod adaptive_sim;
pub mod apps;
pub mod common;
pub mod duel_competitors;
pub mod verify_v11;

#[cfg(test)]
mod tests {
    use crate::common::{SplitMix64, TempDirGuard};
    use hyperram_adaptive::{
        AdaptiveBlockController, CodecKind, DataProfile, HardwareCostParams, WorkloadWindow,
    };
    use hyperram_algebra::{Fp32VectorStore, QuantizedVectorStore, SplitPlanePfor};
    use hyperram_bitslice::BsiColumn;
    use hyperram_competitors::{
        FastLanes1024, NativeU16Column, NativeU32Column, NativeU8Column, VortexCascadeColumn,
    };
    use hyperram_jit::{
        FusedExprSpecU8, JitFusedExprU8, JitSplitPlaneFilterSum, JitSplitPlaneQuery,
        SplitPlane8_4Blocks,
    };
    use hyperram_pool::bdi::PAGE_SIZE;
    use hyperram_pool::VirtualRamPool;
    use hyperram_prefetch::{chase_amac_prefetched, chase_serial_dependent, CompactBdiArena};
    use hyperram_simd::SimdForArray;

    #[test]
    fn test_temp_dir_guard_cleans_up_on_drop() {
        let probe_path = std::env::temp_dir().join("hyperram_v2_unit_test_guard");
        {
            let guard = TempDirGuard::new(&probe_path).expect("create temp dir");
            let file_path = guard.path().join("dummy.bin");
            std::fs::write(&file_path, b"hello").expect("write dummy");
            assert!(file_path.exists());
        }
        assert!(
            !probe_path.exists(),
            "TempDirGuard must delete directory on drop"
        );
    }

    #[test]
    fn test_all_competitors_and_jit_bit_exact_12bit() {
        let n = 16_384usize;
        let mut raw = Vec::with_capacity(n);
        let mut rng = SplitMix64::new(0x1234_5678_9ABC);
        let mut expected_sum = 0u64;
        let thresh = 103_500u32;
        let mut expected_cnt = 0u64;
        let mut expected_fsum = 0u64;
        for _ in 0..n {
            let v = 100_000u32 + (rng.next_u32() & 0x0FFF);
            expected_sum += v as u64;
            if v >= thresh {
                expected_cnt += 1;
                expected_fsum += v as u64;
            }
            raw.push(v);
        }

        assert!(NativeU8Column::try_from_slice(&raw).is_none());
        let u16_col = NativeU16Column::from_slice(&raw);
        let u32_col = NativeU32Column::from_slice(&raw);
        let simd_v1 = SimdForArray::from_slice(&raw);
        let fl = FastLanes1024::from_slice(&raw);
        let bsi = BsiColumn::from_slice(&raw);
        let vortex = VortexCascadeColumn::from_slice(&raw);
        let sp = SplitPlanePfor::from_slice(&raw);
        let sp_blocks = SplitPlane8_4Blocks::from_u32_with_base(&raw, 100_000);
        let jit = JitSplitPlaneFilterSum::compile(JitSplitPlaneQuery::for_absolute_range(
            100_000, thresh, 104_095, 1, 0,
        ))
        .expect("JIT compile");

        assert_eq!(u16_col.sum_u64(), expected_sum);
        assert_eq!(u32_col.sum_u64(), expected_sum);
        assert_eq!(simd_v1.sum_u64(), expected_sum);
        assert_eq!(fl.sum_u64(), expected_sum);
        assert_eq!(bsi.sum_u64(), expected_sum);
        assert_eq!(vortex.sum_u64(), expected_sum);
        assert_eq!(sp.sum_u64(), expected_sum);

        assert_eq!(u16_col.count_ge(thresh) as u64, expected_cnt);
        assert_eq!(u32_col.count_ge(thresh) as u64, expected_cnt);
        assert_eq!(simd_v1.count_ge(thresh) as u64, expected_cnt);
        assert_eq!(fl.count_ge(thresh) as u64, expected_cnt);
        assert_eq!(bsi.count_ge(thresh).0 as u64, expected_cnt);
        assert_eq!(vortex.count_ge(thresh) as u64, expected_cnt);
        assert_eq!(sp.count_ge(thresh).0 as u64, expected_cnt);

        let jres = jit.execute(&sp_blocks);
        assert_eq!(jres.count, expected_cnt);
        assert_eq!(jres.transformed_sum, expected_fsum);
    }

    #[test]
    fn test_jit_fused_expr_u8_matches_native_u8() {
        let n = 8192usize;
        let mut raw = Vec::with_capacity(n);
        let mut rng = SplitMix64::new(0x8888_7777);
        let mut expected_cnt = 0u64;
        for _ in 0..n {
            let v = rng.next_u32() & 0xFF;
            if v >= 200 {
                expected_cnt += 1;
            }
            raw.push(v);
        }
        let u8_col = NativeU8Column::from_slice(&raw);
        let jit = JitFusedExprU8::compile(FusedExprSpecU8 {
            lo: 200,
            hi: 255,
            bit_mask: 0,
            bit_pat: 0,
        })
        .expect("JitFusedExprU8 compile");

        assert_eq!(u8_col.count_ge(200) as u64, expected_cnt);
        assert_eq!(jit.execute(u8_col.as_bytes()).count, expected_cnt);
        assert_eq!(jit.execute_count(u8_col.as_bytes()), expected_cnt);
    }

    #[test]
    fn test_amac_pointer_chasing_bit_exact_with_pool() {
        let mut pool = VirtualRamPool::new();
        for p in 0..256usize {
            let mut page = [0u8; PAGE_SIZE];
            for w in 0..(PAGE_SIZE / 8) {
                let val = 0x1000_0000_0000_0000u64 + ((p * 512 + w) as u64);
                page[w * 8..(w + 1) * 8].copy_from_slice(&val.to_le_bytes());
            }
            pool.alloc_page(&page);
        }
        let arena = CompactBdiArena::from_pool(&pool);
        let starts: Vec<usize> = (0..64).map(|i| i * 97).collect();
        let (chk_serial, _) = chase_serial_dependent(&pool, &starts, 16);
        let (chk_amac, _) = chase_amac_prefetched::<8>(&arena, &starts, 16);
        assert_eq!(chk_serial, chk_amac);
    }

    #[test]
    fn test_adaptive_ski_rental_pingpong_and_emergency_eviction() {
        let hw = HardwareCostParams::calibrate();
        let sample: Vec<u32> = (0..65_536).map(|i| 100_000 + (i & 0x0FFF)).collect();
        let profile = DataProfile::from_slice(&sample);
        let mut ctrl = AdaptiveBlockController::with_defaults(hw, profile, CodecKind::RawU32);

        // Adversarial alternating ping-pong (1 scan / 64 writes) should not thrash
        for e in 0..20 {
            let win = if e % 2 == 0 {
                WorkloadWindow {
                    full_scans: 0,
                    selective_filters: 0,
                    avg_selectivity: 0.5,
                    random_point_reads: 0,
                    random_writes: 64,
                    ram_pressure_ratio: 0.5,
                }
            } else {
                WorkloadWindow {
                    full_scans: 1,
                    selective_filters: 0,
                    avg_selectivity: 1.0,
                    random_point_reads: 0,
                    random_writes: 0,
                    ram_pressure_ratio: 0.5,
                }
            };
            ctrl.observe_epoch(&win);
        }
        assert!(
            ctrl.migrations_count() <= 2,
            "Ski-Rental hysteresis must prevent ping-pong thrashing, got {}",
            ctrl.migrations_count()
        );

        // Emergency pressure > 0.90 must spill immediately to FlashStreamCold
        let dec = ctrl.observe_epoch(&WorkloadWindow {
            full_scans: 1,
            selective_filters: 1,
            avg_selectivity: 0.1,
            random_point_reads: 10,
            random_writes: 10,
            ram_pressure_ratio: 0.95,
        });
        assert!(dec.emergency_eviction);
        assert_eq!(ctrl.current_codec(), CodecKind::FlashStreamCold);
    }

    #[test]
    fn test_quantized_vector_store_recall_and_pruning() {
        let n = 512usize;
        let dim = 128usize;
        let mut vecs = Vec::with_capacity(n * dim);
        let mut rng = SplitMix64::new(0xABCD_EF01);
        for v in 0..n {
            let c = (v % 16) as f32 * 0.2;
            for d in 0..dim {
                let r = ((rng.next_u32() & 0xFFFF) as f32 / 32768.0) - 1.0;
                vecs.push(if d < 8 { c + r * 0.2 } else { r * 0.3 });
            }
        }
        let query: Vec<f32> = vecs[0..dim].to_vec();
        let fp32 = Fp32VectorStore::from_f32(&vecs, n, dim);
        let q12 = QuantizedVectorStore::from_f32_split_12bit(&vecs, n, dim);
        let top_fp32 = fp32.top_k(&query, 5);
        let top_q12 = q12.top_k_pruned_12bit(&query, 5, 32);
        assert_eq!(top_fp32[0].0, 0);
        assert_eq!(top_q12[0].0, 0);
    }
}
