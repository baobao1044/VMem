// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `vmem_gguf` — Zero-Dependency Pure-`std` Rust GGUF v2/v3 Reader, `AMAC` + `BdiPage` PLE Engram
//! SSD Accelerator, and Zero-CUDA Multi-Vendor OpenCL 1.2 LLM Inference Engine.

pub mod cats_swiglu;
pub mod dequant;
pub mod engram;
pub mod gguf;
pub mod iq_grids;
pub mod mla_deltanet;
pub mod opencl_llm;
pub mod qwen4_driver;
pub mod radix_cow_kv;
pub mod sota_bench;
pub mod sub2bit;
pub mod tokenizer;

pub use cats_swiglu::{
    bench_cats_sparse_swiglu_ffn, calibrate_cats_threshold, cpu_swiglu_fp32_reference,
    transpose_w_down_col_major, CatsSwiGluBenchRow, CpuCatsSwiGluFfn, GpuCatsSwiGluFfn,
    CATS_SWIGLU_OPENCL_SOURCE,
};

pub use dequant::{
    bf16_to_f32, compress_bf16_dfloat11, compress_f32_exp_plane_lossless, decode_bf16_bytes_slice,
    decode_f16_bytes_slice, decode_iq4_nl_slice, decode_iq4_nl_slice_scalar,
    decompress_bf16_dfloat11, decompress_f32_exp_plane_lossless, dequantize_gguf_bytes,
    e8m0_to_fp32_half, encode_f32, encode_iq4_nl, encode_mxfp4, encode_q8_0, encode_tq1_0,
    encode_tq2_0, f16_to_f32, f32_to_bf16, f32_to_f16, quantize_f32_to_gguf_q8_1,
    stream_transcode_matrix_to_hypervram, vec_dot_gguf_q8_1, vec_dot_q8_0_q8_1_kulisch_i64,
    GgufQ8_1Block, KVALUES_IQ4NL,
};
pub use engram::{EngramAccelerator, EngramLookupMetrics, PleConfig};
pub use gguf::{
    estimate_q4_kv_compute_headroom_mib, find_tensor_across_shards, open_gguf_shards,
    read_exact_at, solve_knapsack_moe_placement, solve_three_tier_split,
    solve_three_tier_split_with_options, GgmlType, GgufBuilder, GgufFile, GgufTensorInfo,
    GgufValue, ThreeTierPlacementPlan, DEFAULT_Q4_KV_COMPUTE_HEADROOM_MIB,
};
pub use mla_deltanet::{
    bench_mla_and_deltanet_vs_mha, cpu_gated_deltanet_chunk_avx2,
    cpu_gated_deltanet_explicit_matrix_reference, cpu_mla_absorbed_fp32,
    cpu_mla_absorbed_quantized_flash, mla_unabsorbed_fp32_reference, AbsorbedMlaProjections,
    GatedDeltaNetConfig, GpuGatedDeltaNetEngine, GpuMlaExecutor, MlaConfig, MlaDeltaNetBenchRow,
    MlaLatentQuant, QuantizedMlaLatentCache, MLA_AND_DELTANET_OPENCL_SOURCE,
    MLA_MAX_TOTAL_LATENT_DIM,
};
pub use opencl_llm::{
    bench_real_gguf_tensor_opencl, cpu_gemv_int4_kulisch_i64, draft_suffix_continuation,
    synthesize_demo_moe_engram_gguf, CompressedTokenEmbedding, CpuFp32ReferenceLlm,
    DeterministicKulischActivation, GenerationReport, MoELlmConfig, OpenClLlmRuntime,
    OpenClMoELlm, RealGgufTensorBenchReport, TieredLinearInt4, TriEngineLinearInt4,
    LLM_GRAPH_OPENCL_SOURCE,
};
pub use qwen4_driver::{
    build_anti_belady_repack_override, build_anti_belady_tier2_override,
    build_decode_lookahead_ple_window, classify_shard1_tier_ranges, decode_http_chunked_body,
    detect_supported_speculative_args, detect_supported_speculative_args_for_ncmoe,
    ensure_linux_engram_shield_so, extract_openai_json_prompts, extract_sse_delta_content,
    fadvise_dontneed_range, is_cpu_repack_supported, parse_llama_cli_tps,
    parse_speculative_args_from_help, prewarm_cpu_resident_spans, proxy_http_with_engram_prestage,
    reclaim_gpu_only_pagecache, run_qwen4_with_vmem, select_optimal_mtp_draft_fanout,
    serve_qwen4_with_vmem, Qwen4VmemRunReport, TierByteRanges,
};
pub use radix_cow_kv::{
    FlashStreamSpillReport, ForkedAgentKvSession, GpuRadixKvMover, KvBlockGeometry,
    RadixCowKvCache, RadixCowStats, RADIX_KV_OPENCL_SOURCE,
};
pub use sota_bench::{
    bench_radix_cow_3tier_prefill, run_and_print_sota_ai_benchmarks, RadixCowBenchRow,
    SotaAiOverthrowReport,
};
pub use sub2bit::{
    bench_sub2bit_vs_int4_and_fp32, concat_tmac_matrices, cpu_gemm_sub2bit_batch_avx2,
    cpu_gemv_sub2bit_avx2, extract_tq1_0_trits_exact, extract_tq2_0_trits_exact,
    pack_256_trits_to_raw_tq1_0, pack_5trits_split23, stream_gguf_to_cpu_tmac_matrix,
    CoalescedSub2BitTensor, CpuSub2BitMatrix, GpuSub2BitExecutor, GpuSub2BitMoESlab,
    Sub2BitBenchRow, Sub2BitKind, VramSub2BitWeights, SUB2BIT_OPENCL_SOURCE,
};
pub use tokenizer::GgufBpeTokenizer;

#[cfg(test)]
mod tests {
    use super::*;
    use hyperram_vram::{cosine_similarity, list_opencl_gpus, max_abs_error};
    use std::path::PathBuf;

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn temp_gguf_path(tag: &str) -> TempFileGuard {
        let pid = std::process::id();
        let p = std::env::temp_dir().join(format!("vmem_gguf_test_{tag}_{pid}.gguf"));
        TempFileGuard(p)
    }

    #[test]
    fn test_01_all_10_gguf_block_dequantizers_and_avx2_iq4_nl_parity() {
        // 1. AVX2 vs scalar IQ4_NL bit-exact parity
        let mut src = Vec::with_capacity(256);
        for i in 0..256 {
            src.push(((i as f32) - 128.0) * 0.03125);
        }
        let iq4_bytes = encode_iq4_nl(&src);
        let mut out_avx2 = vec![0.0f32; 256];
        let mut out_scalar = vec![0.0f32; 256];
        decode_iq4_nl_slice(&iq4_bytes, &mut out_avx2);
        decode_iq4_nl_slice_scalar(&iq4_bytes, &mut out_scalar);
        assert_eq!(max_abs_error(&out_avx2, &out_scalar), 0.0);
        assert!(cosine_similarity(&out_avx2, &src) > 0.996);

        // 2. Q8_0 roundtrip fidelity
        let q8_bytes = encode_q8_0(&src);
        let mut out_q8 = vec![0.0f32; 256];
        dequantize_gguf_bytes(GgmlType::Q8_0, &q8_bytes, &mut out_q8).unwrap();
        assert!(cosine_similarity(&out_q8, &src) > 0.9999);

        // 3. F16, BF16, Q4_0, IQ4_XS, Q4_K, Q5_K, Q6_K valid block decoding
        let d_half = f32_to_f16(0.25).to_le_bytes();
        let mut blk_q4_0 = [0u8; 18];
        blk_q4_0[0..2].copy_from_slice(&d_half);
        blk_q4_0[2..18].fill(0xA5);
        let mut o32 = [0.0f32; 32];
        dequantize_gguf_bytes(GgmlType::Q4_0, &blk_q4_0, &mut o32).unwrap();
        assert!((o32[0] - (-0.75)).abs() < 1e-6); // (5 - 8) * 0.25 = -0.75
        assert!((o32[16] - 0.50).abs() < 1e-6); // (10 - 8) * 0.25 = +0.50

        let mut blk_iq4xs = [0u8; 136];
        blk_iq4xs[0..2].copy_from_slice(&d_half);
        blk_iq4xs[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes()); // ls_hi = 2 << 4 = 32
        blk_iq4xs[4..8].fill(0x11); // ls_lo = 1 -> ls = 33 - 32 = +1 -> dl = 0.25
        blk_iq4xs[8..136].fill(0xF0); // lo=0 (-127), hi=15 (+113)
        let mut o256 = [0.0f32; 256];
        dequantize_gguf_bytes(GgmlType::Iq4Xs, &blk_iq4xs, &mut o256).unwrap();
        assert!((o256[0] - (-127.0 * 0.25)).abs() < 1e-5);
        assert!((o256[16] - (113.0 * 0.25)).abs() < 1e-5);

        for (gt, bsz) in [(GgmlType::Q4K, 144), (GgmlType::Q5K, 176), (GgmlType::Q6K, 210)] {
            let mut raw = vec![0x22u8; bsz];
            if gt == GgmlType::Q6K {
                raw[208..210].copy_from_slice(&d_half);
            } else {
                raw[0..2].copy_from_slice(&d_half);
                raw[2..4].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
            }
            dequantize_gguf_bytes(gt, &raw, &mut o256).unwrap();
            assert!(o256.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn test_02_engram_accelerator_bit_exact_dedup_coalesce_and_bdi_cache() {
        let guard = temp_gguf_path("engram");
        synthesize_demo_moe_engram_gguf(&guard.0, 128, 1, 2, 8192).unwrap();
        let gguf = GgufFile::open(&guard.0).unwrap();
        let eng_info = gguf.tensor("per_layer_token_embd.weight").unwrap();

        let mut acc = EngramAccelerator::new(core::slice::from_ref(&gguf), eng_info, 4096, 256).unwrap();
        // Realistic Zipfian prompt with repeated 2-grams / 3-grams
        let mut prompt = Vec::with_capacity(256);
        let motif = [3u32, 7, 11, 15, 3, 7, 11, 19, 23, 3, 7, 11, 15, 42, 7, 11];
        for i in 0..256 {
            prompt.push(motif[i % motif.len()] ^ ((i / 64) as u32));
        }

        let (ref_vecs, m_naive) = acc.lookup_batch_naive_serial(&gguf, &prompt).unwrap();
        let (acc_vecs, m_cold) = acc.lookup_batch_accelerated(&gguf, &prompt, 4).unwrap();

        assert_eq!(
            max_abs_error(&ref_vecs, &acc_vecs),
            0.0,
            "EngramAccelerator must be 100% bit-exact with serial pread reference"
        );
        assert!(
            m_cold.unique_rows_requested < m_naive.total_head_lookups,
            "Expected n-gram deduplication: {} < {}",
            m_cold.unique_rows_requested,
            m_naive.total_head_lookups
        );
        assert!(
            m_cold.coalesced_io_syscalls * 4 < m_naive.coalesced_io_syscalls,
            "Expected >= 4x fewer I/O syscalls via LBA coalescing: {} vs {}",
            m_cold.coalesced_io_syscalls,
            m_naive.coalesced_io_syscalls
        );

        // Second turn warm lookup must hit 100% AMAC Hot Slab with 0 disk I/O syscalls!
        let (warm_vecs, m_warm) = acc.lookup_batch_accelerated(&gguf, &prompt, 4).unwrap();
        assert_eq!(max_abs_error(&ref_vecs, &warm_vecs), 0.0);
        assert_eq!(m_warm.coalesced_io_syscalls, 0);
        assert_eq!(m_warm.hot_cache_hits, m_warm.unique_rows_requested);
    }

    #[test]
    fn test_03_zero_cuda_opencl_moe_engram_llm_forward_and_3tier_ncmoe() {
        let guard = temp_gguf_path("moe_opencl");
        synthesize_demo_moe_engram_gguf(&guard.0, 128, 2, 4, 2048).unwrap();
        let gguf = GgufFile::open(&guard.0).unwrap();

        let prompt = [2u32, 5, 9, 5, 9];
        let mut cpu_ref = CpuFp32ReferenceLlm::load(&gguf).unwrap();
        let ref_logits = cpu_ref.forward_sequence(&gguf, &prompt).unwrap();

        // Always test CPU AVX2 path + 3-tier split (n_cpu_moe = 1)
        let mut cpu_int4_llm = OpenClMoELlm::load(&gguf, None, 1).unwrap();
        let rep_cpu = cpu_int4_llm.generate_greedy(&gguf, &prompt, 4).unwrap();
        assert_eq!(rep_cpu.generated_tokens.len(), 4);

        // Verify prompt-end logits vs exact FP32 reference (`gen_len = 0`)
        let rep_prefill_only = cpu_int4_llm.generate_greedy(&gguf, &prompt, 0).unwrap();
        let cos_cpu = cosine_similarity(&rep_prefill_only.last_logits, &ref_logits);
        assert!(
            cos_cpu > 0.990,
            "Expected high logit cosine similarity vs FP32 reference, got {cos_cpu}"
        );

        // Test on every live OpenCL GPU discovered (`NVIDIA Tesla T4`, `AMD Radeon 520`, `Intel UHD 620`)!
        let gpus = list_opencl_gpus();
        for gpu in &gpus {
            let mut gpu_llm = OpenClMoELlm::load(&gguf, Some(gpu), 1).unwrap();
            let (vram_b, cram_b) = gpu_llm.memory_footprint_bytes();
            assert!(vram_b > 0 && cram_b > 0, "Expected 3-tier split across VRAM and CPU RAM");

            let rep_gpu_p = gpu_llm.generate_greedy(&gguf, &prompt, 0).unwrap();
            let cos_gpu = cosine_similarity(&rep_gpu_p.last_logits, &ref_logits);
            let parity_gpu_vs_avx2 =
                cosine_similarity(&rep_gpu_p.last_logits, &rep_prefill_only.last_logits);
            println!(
                "[Zero-CUDA OpenCL LLM on `{}`] VRAM={} KiB, CPU_MoE={} KiB | Cosine vs FP32={:.6} | Parity vs AVX2={:.6}",
                gpu.device_name,
                vram_b / 1024,
                cram_b / 1024,
                cos_gpu,
                parity_gpu_vs_avx2
            );
            assert!(cos_gpu > 0.990, "GPU `{}` logit cosine {cos_gpu} <= 0.990", gpu.device_name);
            assert!(
                parity_gpu_vs_avx2 > 0.99985,
                "GPU `{}` vs CPU AVX2 parity {parity_gpu_vs_avx2}",
                gpu.device_name
            );
        }
    }

    #[test]
    fn test_04_exact_qwen4_ple_hash_and_tier_range_classifier() {
        let ple = PleConfig {
            embd_dim: 128,
            total_rows: 160_003_584,
            ngram_size: 3,
            heads_per_ngram: 2,
            eos_token_id: 248_044,
            multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            head_offsets: vec![0, 10_000_019, 20_000_098, 30_000_201],
            head_vocab_sizes: vec![10_000_019, 10_000_079, 10_000_103, 10_000_121],
            exact_qwen4_hash: true,
        };
        let toks = [100u32, 248_044, 500];
        let mut rows = [0u64; 4];
        // At pos=2 (tok=500), prev is EOS (248044) -> window cuts so ctx = [500, 248044, 248044]!
        ple.hash_token_heads(&toks, 2, &mut rows);
        let m2 = 500u64.wrapping_mul(ple.multipliers[0]) ^ 248_044u64.wrapping_mul(ple.multipliers[1]);
        let m3 = m2 ^ 248_044u64.wrapping_mul(ple.multipliers[2]);
        assert_eq!(rows[0], (m2 % 10_000_019) + 0);
        assert_eq!(rows[1], (m2 % 10_000_079) + 10_000_019);
        assert_eq!(rows[2], (m3 % 10_000_103) + 20_000_098);
        assert_eq!(rows[3], (m3 % 10_000_121) + 30_000_201);

        // Verify TierByteRanges page-boundary safety & tps parser
        let guard = temp_gguf_path("tier_cls");
        synthesize_demo_moe_engram_gguf(&guard.0, 256, 2, 4, 4096).unwrap();
        let gguf = GgufFile::open(&guard.0).unwrap();
        let tr = classify_shard1_tier_ranges(&gguf, 1);
        assert!(tr.cpu_resident_total_bytes > 0);
        for &(gs, glen) in &tr.gpu_only_spans {
            assert_eq!(gs % 4096, 0);
            assert_eq!(glen % 4096, 0);
        }
        let (pt, gt) = parse_llama_cli_tps("[ Prompt: 34.7 t/s | Generation: 35.0 t/s ]");
        assert_eq!(pt, Some(34.7));
        assert_eq!(gt, Some(35.0));

        // Verify calibrated 3-tier solver separates `token_embd.weight` onto Tier-2 CPU RAM
        let plan = solve_three_tier_split(
            core::slice::from_ref(&gguf),
            14_912.0,
            DEFAULT_Q4_KV_COMPUTE_HEADROOM_MIB,
            11_000.0,
        );
        assert!(plan.cpu_fixed_input_gib > 0.0);
        assert!(plan.fits_without_oom);

        // Verify dynamic long-context KV headroom scaling & OpenAI JSON prompt extractor
        let hr_2k = estimate_q4_kv_compute_headroom_mib(core::slice::from_ref(&gguf), 2048);
        let hr_32k = estimate_q4_kv_compute_headroom_mib(core::slice::from_ref(&gguf), 32_768);
        assert_eq!(hr_2k, DEFAULT_Q4_KV_COMPUTE_HEADROOM_MIB);
        assert!(hr_32k > hr_2k + 500.0);

        let sample_json = r#"{"model":"qwen4","messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Hello \"VMem\"!\nExplain MoE."}]}"#;
        let extracted = extract_openai_json_prompts(sample_json);
        assert!(extracted.contains("Be concise."));
        assert!(extracted.contains("Hello \"VMem\"!\nExplain MoE."));

        #[cfg(target_os = "linux")]
        {
            let so = ensure_linux_engram_shield_so()
                .expect("Pure-Rust Linux THP+Engram LD_PRELOAD shield v4 must compile via rustc");
            assert!(so.exists());
        }
    }

    #[test]
    fn test_f16_exhaustive_all_65536_bit_patterns_and_ties() {
        // 1. Every single finite 16-bit IEEE-754 binary16 value (all 63,488 values: ±0, all 2,046 subnormals,
        //    and all 61,440 normals) MUST round-trip bit-exactly through `f16 -> f32 -> f16`!
        let mut finite_tested = 0usize;
        for bits in 0u16..=u16::MAX {
            let exp = (bits >> 10) & 0x1F;
            let f = f16_to_f32(bits);
            let rt = f32_to_f16(f);
            if exp != 0x1F {
                finite_tested += 1;
                assert_eq!(
                    rt, bits,
                    "Finite f16 {bits:#06x} failed round-trip: f32={f:e} -> {rt:#06x}"
                );
            } else if (bits & 0x03FF) == 0 {
                // ±Inf must preserve sign & Inf exponent
                assert!(f.is_infinite());
                assert_eq!(rt, bits);
            } else {
                // NaN must remain NaN with quiet NaN payload non-zero
                assert!(f.is_nan());
                assert_eq!(rt & 0x7C00, 0x7C00);
                assert_ne!(rt & 0x03FF, 0);
            }
        }
        assert_eq!(finite_tested, 63_488);

        // 2. Subnormal ties-to-even boundary checks (`2^-25` -> 0x0000 even, `3 * 2^-25` -> 0x0002 even)
        let half_ulp = f32::from_bits(102u32 << 23); // 2^-25
        assert_eq!(f32_to_f16(half_ulp), 0x0000);
        assert_eq!(f32_to_f16(f32::from_bits((102u32 << 23) | 1)), 0x0001);
        assert_eq!(f32_to_f16(3.0 * half_ulp), 0x0002);
        // Max subnormal -> min normal rounding transition (`0x03FF` -> `0x0400`)
        let near_min_normal = f16_to_f32(0x03FF) + 0.5 * (f16_to_f32(0x0400) - f16_to_f32(0x03FF));
        assert_eq!(f32_to_f16(near_min_normal), 0x0400);
    }

    #[test]
    fn test_solve_three_tier_split_heterogeneous_moe_blocks_exact_no_oom() {
        let guard = temp_gguf_path("hetero_moe");
        synthesize_demo_moe_engram_gguf(&guard.0, 128, 1, 2, 64).unwrap();
        let mut gguf = GgufFile::open(&guard.0).unwrap();

        let mib: u64 = 1024 * 1024;
        // Exact reproducer from external audit: blk.0 = 100 MiB, blk.1 = 900 MiB, VRAM budget = 600 MiB!
        gguf.file_size = 1000 * mib;
        gguf.tensors = vec![
            GgufTensorInfo {
                name: "blk.0.ffn_gate_exps.weight".to_string(),
                dims: vec![1024, 1024],
                ggml_type: GgmlType::F32,
                rel_offset: 0,
                abs_offset: 4096,
                byte_len: 100 * mib,
            },
            GgufTensorInfo {
                name: "blk.1.ffn_gate_exps.weight".to_string(),
                dims: vec![1024, 1024],
                ggml_type: GgmlType::F32,
                rel_offset: 100 * mib,
                abs_offset: 4096 + 100 * mib,
                byte_len: 900 * mib,
            },
        ];

        // With 600 MiB VRAM & 1200 MiB RAM: ncmoe=1 would leave blk.1 (900 MiB > 600 MiB) on GPU!
        // Exact solver MUST choose ncmoe = 2 (0 MiB GPU, 1000 MiB CPU, fits_without_oom = true).
        let plan = solve_three_tier_split(core::slice::from_ref(&gguf), 600.0, 0.0, 1200.0);
        assert_eq!(plan.recommended_ncmoe, 2);
        let classified = classify_shard1_tier_ranges(&gguf, plan.recommended_ncmoe);
        let predicted_gpu_mib = plan.predicted_vram_weights_gib * 1024.0;
        let classified_gpu_mib = classified.gpu_only_total_bytes as f64 / (mib as f64);
        assert!((predicted_gpu_mib - 0.0).abs() < 1e-6);
        assert!((classified_gpu_mib - 0.0).abs() < 1e-6);
        assert!(plan.fits_without_oom);

        // If RAM budget is only 800 MiB (< 1000 MiB spilled), fits_without_oom MUST be false!
        let plan_oom = solve_three_tier_split(core::slice::from_ref(&gguf), 600.0, 0.0, 800.0);
        assert_eq!(plan_oom.recommended_ncmoe, 2);
        assert!(!plan_oom.fits_without_oom);

        // Reverse order: blk.0 = 900 MiB, blk.1 = 100 MiB -> ncmoe = 1 leaves blk.1 (100 MiB <= 600 MiB) on GPU!
        gguf.tensors[0].byte_len = 900 * mib;
        gguf.tensors[1].rel_offset = 900 * mib;
        gguf.tensors[1].abs_offset = 4096 + 900 * mib;
        gguf.tensors[1].byte_len = 100 * mib;
        let plan_rev = solve_three_tier_split(core::slice::from_ref(&gguf), 600.0, 0.0, 1200.0);
        assert_eq!(plan_rev.recommended_ncmoe, 1);
        let cls_rev = classify_shard1_tier_ranges(&gguf, plan_rev.recommended_ncmoe);
        assert!((plan_rev.predicted_vram_weights_gib * 1024.0 - 100.0).abs() < 1e-6);
        assert!((cls_rev.gpu_only_total_bytes as f64 / (mib as f64) - 100.0).abs() < 1.0);
        assert!(plan_rev.fits_without_oom);
    }

    #[test]
    fn test_07_lossless_speculative_decode_exact_parity_and_anti_belady_repack() {
        // 1. Verify multi-order (`4->3->2->1`-gram) suffix drafter & periodic cycle continuation
        let hist = [3u32, 7, 11, 15, 3, 7, 11];
        let drafts = draft_suffix_continuation(&hist, 15, 6);
        assert_eq!(drafts, vec![3, 7, 11, 15, 3, 7]);
        // Novel token never seen in history -> 0 wasted verification drafts
        assert!(draft_suffix_continuation(&hist, 999, 6).is_empty());

        // 2. Verify 100.000% mathematically lossless greedy parity (`generate_greedy_speculative` == `generate_greedy`)
        //    across both CPU AVX2 and every live OpenCL GPU (`Radeon 520` + `UHD 620`), including KV rollback!
        let guard = temp_gguf_path("spec_parity");
        synthesize_demo_moe_engram_gguf(&guard.0, 128, 2, 4, 2048).unwrap();
        let gguf = GgufFile::open(&guard.0).unwrap();
        let prompt = [2u32, 5, 9, 13, 5, 9, 13, 2, 5, 9];

        let mut cpu_llm = OpenClMoELlm::load(&gguf, None, 1).unwrap();
        let rep_std = cpu_llm.generate_greedy(&gguf, &prompt, 16).unwrap();
        let rep_spec = cpu_llm.generate_greedy_speculative(&gguf, &prompt, 16, 6).unwrap();
        assert_eq!(
            rep_spec.generated_tokens, rep_std.generated_tokens,
            "CPU AVX2 speculative decoding must produce 100% identical token IDs"
        );
        assert!(
            cosine_similarity(&rep_spec.last_logits, &rep_std.last_logits) > 0.99999,
            "CPU AVX2 final logits must match after speculative KV-cache rollbacks"
        );

        // Also test a long 28-token generation over a 64-vocab model where periodic attractor cycles trigger `accepted_drafts > 0`
        let rep_std28 = cpu_llm.generate_greedy(&gguf, &prompt, 28).unwrap();
        let rep_spec28 = cpu_llm.generate_greedy_speculative(&gguf, &prompt, 28, 6).unwrap();
        assert_eq!(rep_spec28.generated_tokens, rep_std28.generated_tokens);

        for gpu in &list_opencl_gpus() {
            let mut gpu_llm = OpenClMoELlm::load(&gguf, Some(gpu), 1).unwrap();
            let g_std = gpu_llm.generate_greedy(&gguf, &prompt, 16).unwrap();
            let g_spec = gpu_llm.generate_greedy_speculative(&gguf, &prompt, 16, 6).unwrap();
            assert_eq!(
                g_spec.generated_tokens, g_std.generated_tokens,
                "OpenCL GPU `{}` speculative decoding must produce 100% identical token IDs",
                gpu.device_name
            );
            let cos_g = cosine_similarity(&g_spec.last_logits, &g_std.last_logits);
            assert!(
                cos_g > 0.99999,
                "OpenCL GPU `{}` final logits mismatch after speculative KV rollback: cos={cos_g}",
                gpu.device_name
            );
        }

        // 3. Verify Anti-Belady `CPU_REPACK` prefix solver for 3-tier Overcommit models
        let mut fake = GgufFile::open(&guard.0).unwrap();
        let mib = 1024 * 1024u64;
        fake.tensors = (0..4usize)
            .map(|b| GgufTensorInfo {
                name: format!("blk.{b}.ffn_gate_exps.weight"),
                dims: vec![1024, 1024],
                ggml_type: GgmlType::Q4K,
                rel_offset: (b as u64) * 300 * mib,
                abs_offset: 4096 + (b as u64) * 300 * mib,
                byte_len: 300 * mib,
            })
            .collect();
        // 1000 MiB RAM budget * 0.72 = 720 MiB cap -> fits blk.0 (300) + blk.1 (300) = 600 MiB (`k_pin = 2`)
        let (ot_regex, pinned_b, k_pin) =
            build_anti_belady_repack_override(&fake, 4, 1000.0).expect("Q4_K supports CPU_REPACK");
        assert_eq!(k_pin, 2);
        assert_eq!(pinned_b, 600 * mib);
        assert_eq!(ot_regex, "^blk\\.(0|1)\\..*_exps\\.=CPU_REPACK");

        // `IQ2_XXS` has no `ggml-cpu` repack kernel -> must safely return `None`
        fake.tensors[1].ggml_type = GgmlType::Iq2Xxs;
        assert!(build_anti_belady_repack_override(&fake, 4, 1000.0).is_none());

        // 4. Verify `b13171` `--help` parser never emits deprecated `--draft-max` ("has been removed")
        let b13171_help = "\
  --spec-type none,draft-mtp,ngram-simple,ngram-mod,ngram-cache\n\
  --spec-ngram-simple-size-n N  ngram size N\n\
  --spec-ngram-simple-size-m N  ngram size M\n\
  --draft, --draft-n, --draft-max N  the argument has been removed. use --spec-draft-n-max\n";
        let sp = parse_speculative_args_from_help(b13171_help, 4);
        assert!(!sp.iter().any(|a| a == "--draft-max"));
        assert!(sp.iter().any(|a| a == "--spec-type"));
    }

    #[test]
    fn test_08_all_26_ggml_type_dequantizers_f16c_q8_1_dot_and_dfloat11_lossless() {
        // 1. Hardware F16C `_mm256_cvtph_ps` vs software `f16_to_f32` exhaustive 63,488 finite + ±Inf parity
        //    plus tail boundary lengths (`0`, `1`, `7`, `15`).
        let mut all_f16_bytes = Vec::with_capacity(63_490 * 2);
        let mut expected_f32 = Vec::with_capacity(63_490);
        for bits in 0u16..=u16::MAX {
            let exp = (bits >> 10) & 0x1F;
            let mant = bits & 0x03FF;
            if exp != 0x1F || mant == 0 {
                all_f16_bytes.extend_from_slice(&bits.to_le_bytes());
                expected_f32.push(f16_to_f32(bits));
            }
        }
        let mut hw_f32 = vec![0.0f32; expected_f32.len()];
        decode_f16_bytes_slice(&all_f16_bytes, &mut hw_f32);
        for i in 0..expected_f32.len() {
            assert_eq!(
                hw_f32[i].to_bits(),
                expected_f32[i].to_bits(),
                "F16C mismatch at idx {i}"
            );
        }
        for tail_len in [0usize, 1, 7, 15] {
            let mut out_t = vec![0.0f32; tail_len];
            decode_f16_bytes_slice(&all_f16_bytes[..tail_len * 2], &mut out_t);
            assert_eq!(out_t, expected_f32[..tail_len]);
            let mut out_bf = vec![0.0f32; tail_len];
            decode_bf16_bytes_slice(&all_f16_bytes[..tail_len * 2], &mut out_bf);
            for j in 0..tail_len {
                let b16 = u16::from_le_bytes([all_f16_bytes[j * 2], all_f16_bytes[j * 2 + 1]]);
                if !out_bf[j].is_nan() {
                    assert_eq!(out_bf[j].to_bits(), bf16_to_f32(b16).to_bits());
                }
            }
        }

        // 2. Exact closed-form block verification across ALL 26 `GgmlType`s!
        let d_half = f32_to_f16(0.5).to_le_bytes();
        let m_half = f32_to_f16(-0.25).to_le_bytes();

        // Q4_1 (20 B / 32): d=0.5, m=-0.25, q=0x32 -> lo=2 -> 0.75, hi=3 -> 1.25
        let mut blk_q4_1 = [0u8; 20];
        blk_q4_1[0..2].copy_from_slice(&d_half);
        blk_q4_1[2..4].copy_from_slice(&m_half);
        blk_q4_1[4..20].fill(0x32);
        let mut o32 = [0.0f32; 32];
        dequantize_gguf_bytes(GgmlType::Q4_1, &blk_q4_1, &mut o32).unwrap();
        assert!((o32[0] - 0.75).abs() < 1e-6);
        assert!((o32[16] - 1.25).abs() < 1e-6);

        // Q5_0 (22 B / 32): d=0.5, qh=0xFFFF_FFFF (5th bit = 16), qs=0x10 -> lo=(0+16-16)*0.5=0.0, hi=(1+16-16)*0.5=0.5
        let mut blk_q5_0 = [0u8; 22];
        blk_q5_0[0..2].copy_from_slice(&d_half);
        blk_q5_0[2..6].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        blk_q5_0[6..22].fill(0x10);
        dequantize_gguf_bytes(GgmlType::Q5_0, &blk_q5_0, &mut o32).unwrap();
        assert!((o32[0] - 0.0).abs() < 1e-6);
        assert!((o32[16] - 0.5).abs() < 1e-6);

        // Q5_1 (24 B / 32): d=0.5, m=-0.25, qh=0xFFFF_FFFF, qs=0x10 -> lo=16*0.5-0.25=7.75, hi=17*0.5-0.25=8.25
        let mut blk_q5_1 = [0u8; 24];
        blk_q5_1[0..2].copy_from_slice(&d_half);
        blk_q5_1[2..4].copy_from_slice(&m_half);
        blk_q5_1[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        blk_q5_1[8..24].fill(0x10);
        dequantize_gguf_bytes(GgmlType::Q5_1, &blk_q5_1, &mut o32).unwrap();
        assert!((o32[0] - 7.75).abs() < 1e-6);
        assert!((o32[16] - 8.25).abs() < 1e-6);

        // MXFP4 E2M1 + E8M0 (17 B / 32) roundtrip & exact grid check
        let mut src32 = [0.0f32; 32];
        for i in 0..32 {
            src32[i] = ((i as f32) - 16.0) * 0.25;
        }
        let mxfp4_raw = encode_mxfp4(&src32);
        dequantize_gguf_bytes(GgmlType::Mxfp4, &mxfp4_raw, &mut o32).unwrap();
        assert!(cosine_similarity(&src32, &o32) > 0.990);

        // Ternary 1.58-bit TQ1_0 (54 B / 256) & TQ2_0 (66 B / 256) exact {-0.5, 0.0, +0.5} roundtrip!
        let mut tern256 = [0.0f32; 256];
        for i in 0..256 {
            tern256[i] = match i % 3 {
                0 => -0.5,
                1 => 0.0,
                _ => 0.5,
            };
        }
        let tq1_raw = encode_tq1_0(&tern256);
        let tq2_raw = encode_tq2_0(&tern256);
        let mut o256_a = [0.0f32; 256];
        let mut o256_b = [0.0f32; 256];
        dequantize_gguf_bytes(GgmlType::Tq1_0, &tq1_raw, &mut o256_a).unwrap();
        dequantize_gguf_bytes(GgmlType::Tq2_0, &tq2_raw, &mut o256_b).unwrap();
        assert_eq!(max_abs_error(&tern256, &o256_a), 0.0);
        assert_eq!(max_abs_error(&tern256, &o256_b), 0.0);

        // Exhaustive check across ALL 26 supported `GgmlType`s + `vec_dot_gguf_q8_1` accuracy!
        let all_26 = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::Bf16,
            GgmlType::I32,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Mxfp4,
            GgmlType::Iq4Nl,
            GgmlType::Iq4Xs,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Tq1_0,
            GgmlType::Tq2_0,
            GgmlType::Iq1S,
            GgmlType::Iq1M,
            GgmlType::Iq2Xxs,
            GgmlType::Iq2Xs,
            GgmlType::Iq2S,
            GgmlType::Iq3Xxs,
            GgmlType::Iq3S,
        ];
        let mut x256 = [0.0f32; 256];
        for i in 0..256 {
            x256[i] = ((i as f32) - 120.0) * 0.0125;
        }
        let x_q8_1 = quantize_f32_to_gguf_q8_1(&x256);

        for &gt in &all_26 {
            let (be, bb) = gt.block_geometry().expect("All 26 types must have geometry");
            let n_blks = 256 / be;
            let mut raw = vec![0x15u8; n_blks * bb];
            // Place valid finite `f16` (`0.25`) scales in block headers/trailers so no NaN `f16` pattern occurs
            let h025 = f32_to_f16(0.25).to_le_bytes();
            let h0125 = f32_to_f16(0.125).to_le_bytes();
            for b in 0..n_blks {
                let s = &mut raw[b * bb..(b + 1) * bb];
                match gt {
                    GgmlType::F32 => {
                        s.copy_from_slice(&0.5f32.to_le_bytes());
                    }
                    GgmlType::I32 => {
                        s.copy_from_slice(&7i32.to_le_bytes());
                    }
                    GgmlType::F16 => {
                        s.copy_from_slice(&h025);
                    }
                    GgmlType::Bf16 => {
                        s.copy_from_slice(&f32_to_bf16(0.25).to_le_bytes());
                    }
                    GgmlType::Q2K => {
                        s[80..82].copy_from_slice(&h025);
                        s[82..84].copy_from_slice(&h0125);
                    }
                    GgmlType::Q3K => {
                        s[108..110].copy_from_slice(&h025);
                    }
                    GgmlType::Q6K => {
                        s[208..210].copy_from_slice(&h025);
                    }
                    GgmlType::Tq1_0 => {
                        s.copy_from_slice(&tq1_raw);
                    }
                    GgmlType::Tq2_0 => {
                        s.copy_from_slice(&tq2_raw);
                    }
                    GgmlType::Iq1S => {
                        s[0..2].copy_from_slice(&h025);
                        // Ensure 11-bit `IQ1S_GRID` index <= 2047 (`qh[h] & 7 <= 7` is always <= 2047!)
                    }
                    GgmlType::Iq1M => {
                        // Zero out top exponent bits in `scales[0..4]` so reconstructed f16 scale is finite
                        for sc in &mut s[48..56] {
                            *sc = 0x24;
                        }
                    }
                    GgmlType::Iq2S => {
                        s[0..2].copy_from_slice(&h025);
                    }
                    GgmlType::Q4K | GgmlType::Q5K => {
                        s[0..2].copy_from_slice(&h025);
                        s[2..4].copy_from_slice(&h0125);
                    }
                    GgmlType::Q4_1 | GgmlType::Q5_1 => {
                        s[0..2].copy_from_slice(&h025);
                        s[2..4].copy_from_slice(&h0125);
                    }
                    GgmlType::Mxfp4 => {
                        s[0] = 127;
                    }
                    _ => {
                        s[0..2].copy_from_slice(&h025);
                    }
                }
            }
            let mut deq = [0.0f32; 256];
            dequantize_gguf_bytes(gt, &raw, &mut deq).unwrap();
            assert!(
                deq.iter().all(|v| v.is_finite()),
                "Non-finite output for {:?}",
                gt
            );

            // Verify `vec_dot_gguf_q8_1` against BOTH exact `Q8_1`-dequantized `x` AND raw `FP32` `x256`!
            let dot_q8 = vec_dot_gguf_q8_1(gt, &raw, &x_q8_1).unwrap();
            let mut dot_q8_exact = 0.0f32;
            let mut norm_w_sq = 0.0f32;
            let mut norm_x_sq = 0.0f32;
            for b in 0..8 {
                let xb = &x_q8_1[b];
                for j in 0..32 {
                    let w = deq[b * 32 + j];
                    let x_hat = (xb.qs[j] as f32) * xb.d;
                    dot_q8_exact += w * x_hat;
                    norm_w_sq += w * w;
                    norm_x_sq += x256[b * 32 + j] * x256[b * 32 + j];
                }
            }
            let dot_fp32_ref: f32 = deq.iter().zip(x256.iter()).map(|(&w, &x)| w * x).sum();
            let exact_tol = 1e-4 * dot_q8_exact.abs().max(1.0);
            assert!(
                (dot_q8 - dot_q8_exact).abs() <= exact_tol,
                "vec_dot_gguf_q8_1 kernel error for {:?}: got {dot_q8} vs exact Q8_1 {dot_q8_exact}",
                gt
            );
            let denom = (norm_w_sq.sqrt() * norm_x_sq.sqrt()).max(1.0);
            assert!(
                (dot_q8 - dot_fp32_ref).abs() / denom < 0.01,
                "vec_dot_gguf_q8_1 normalized error vs FP32 too high for {:?}: q8={dot_q8}, fp32={dot_fp32_ref}",
                gt
            );
        }

        // Error path checks: wrong byte length & unsupported Unknown(u32)
        assert!(dequantize_gguf_bytes(GgmlType::Iq1S, &[0u8; 49], &mut o256_a).is_err());
        assert!(dequantize_gguf_bytes(GgmlType::Unknown(999), &[0u8; 292], &mut o256_a).is_err());

        // 3. Lossless `DFloat11` (~10.9 bpw) & `DF32` Exponent-Plane Roundtrip (including empty, subnormals, Inf, NaN)
        let mut bf16_weights = Vec::with_capacity(4096);
        let mut f32_weights = Vec::with_capacity(4096);
        for i in 0..4090 {
            let v = (((i * 73 + 19) % 1021) as f32 - 510.0) * 0.00095;
            bf16_weights.push(f32_to_bf16(v));
            f32_weights.push(v);
        }
        // Edge-case IEEE-754 values: +0, -0, subnormal, +Inf, -Inf, quiet NaN
        for special in [
            0.0f32,
            -0.0f32,
            f32::from_bits(0x0000_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7FC0_1234),
        ] {
            bf16_weights.push((special.to_bits() >> 16) as u16);
            f32_weights.push(special);
        }

        let df11 = compress_bf16_dfloat11(&bf16_weights);
        let bpw = (df11.len() as f64 * 8.0) / (bf16_weights.len() as f64);
        assert!(bpw < 11.3, "Expected DFloat11 < 11.3 bpw, got {bpw:.2}");
        let mut rt_bf16 = vec![0u16; bf16_weights.len()];
        decompress_bf16_dfloat11(&df11, &mut rt_bf16).unwrap();
        assert_eq!(rt_bf16, bf16_weights, "DFloat11 must be 100% bit-exact");

        let df32 = compress_f32_exp_plane_lossless(&f32_weights);
        let mut rt_f32 = vec![0.0f32; f32_weights.len()];
        decompress_f32_exp_plane_lossless(&df32, &mut rt_f32).unwrap();
        for i in 0..f32_weights.len() {
            assert_eq!(rt_f32[i].to_bits(), f32_weights[i].to_bits());
        }

        // Empty slice & corrupt header error paths
        let empty_df11 = compress_bf16_dfloat11(&[]);
        let mut empty_out: [u16; 0] = [];
        decompress_bf16_dfloat11(&empty_df11, &mut empty_out).unwrap();
        assert!(decompress_bf16_dfloat11(b"BAD!", &mut rt_bf16).is_err());
    }

    #[test]
    fn test_09_engram_s3fifo_72b_no_page_amplification_warm2bit_and_pagecache_prestager() {
        // Build a 128-dim IQ4_NL PLE Engram GGUF (`128 / 32 * 18 = 72 bytes/row`, matching Qwen4-35B-A3B!)
        let guard = temp_gguf_path("engram_72b_s3fifo");
        let ple_dim = 128usize;
        let rows = 32_768usize;
        let mut rng = 0x55AA_1234_99FF_0011u64;
        let mut raw_f32 = Vec::with_capacity(rows * ple_dim);
        for _ in 0..(rows * ple_dim) {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            raw_f32.push((((rng & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.05);
        }
        let mut b = GgufBuilder::new();
        b.add_str("general.architecture", "qwen4exp");
        b.add_u32("qwen4exp.ple.ngram_size", 3);
        b.add_u32("qwen4exp.ple.heads_per_ngram", 2);
        b.add_tensor(
            "per_layer_token_embd.weight",
            vec![ple_dim as u64, rows as u64],
            GgmlType::Iq4Nl,
            encode_iq4_nl(&raw_f32),
        );
        b.write_to_file(&guard.0).unwrap();
        let gguf = GgufFile::open(&guard.0).unwrap();
        let eng_info = gguf.tensor("per_layer_token_embd.weight").unwrap();

        // 1. Prove ZERO 4,096 B page amplification on isolated 72 B row misses!
        let mut acc = EngramAccelerator::new(core::slice::from_ref(&gguf), eng_info, 32, 0).unwrap();
        assert_eq!(acc.row_bytes, 72);
        assert!((acc.row_density_vs_4k_page() - (4096.0 / 72.0)).abs() < 1e-6);
        acc.coalesce_gap_bytes = 0;

        let toks = [11u32, 29, 53];
        let (ref_v, _) = acc.lookup_batch_naive_serial(&gguf, &toks).unwrap();
        let (cold_v, m_cold) = acc.lookup_batch_accelerated(&gguf, &toks, 4).unwrap();
        assert_eq!(max_abs_error(&ref_v, &cold_v), 0.0);
        // Every isolated 72 B miss reads `72 B` (unless two rows happen to be literally adjacent), NEVER `4,096 B`!
        assert_eq!(
            m_cold.physical_bytes_read,
            m_cold.unique_rows_requested * 72,
            "Expected exact 72 B/row reads without 4 KiB page inflation"
        );

        // 2. S3-FIFO + TinyLFU Scan-Resistance Proof:
        //    Touch `toks` a second time so its rows get `freq >= 1` in Small, then flood with `200` one-hit-wonder
        //    tokens (`>> max_hot_rows = 32`); when Small evicts, `toks` promotes to `Main` while one-hit scan
        //    rows are evicted to Ghost without polluting `Main`!
        let _ = acc.lookup_batch_accelerated(&gguf, &toks, 4).unwrap();
        for scan_chunk in 0..25u32 {
            let scan_toks = [
                1000 + scan_chunk * 7,
                2000 + scan_chunk * 11,
                3000 + scan_chunk * 13,
            ];
            let _ = acc.lookup_batch_accelerated(&gguf, &scan_toks, 2).unwrap();
        }
        let (after_scan_v, m_after_scan) = acc.lookup_batch_accelerated(&gguf, &toks, 4).unwrap();
        assert_eq!(max_abs_error(&ref_v, &after_scan_v), 0.0);
        assert_eq!(
            m_after_scan.hot_cache_hits, m_after_scan.unique_rows_requested,
            "S3-FIFO Main queue must protect hot 72 B rows from one-hit-wonder scan floods!"
        );

        // 3. Optional 2-Bit Warm Eviction Tier (`36 B/row`) Hit Proof
        let mut acc_warm =
            EngramAccelerator::new(core::slice::from_ref(&gguf), eng_info, 8, 0).unwrap();
        acc_warm.enable_warm_2bit_compression(512);
        let _ = acc_warm.lookup_batch_accelerated(&gguf, &toks, 2).unwrap();
        // Force eviction from tiny 8-row hot slab into 512-row 2-bit warm slab
        for k in 0..16u32 {
            let push_toks = [500 + k * 3, 600 + k * 5];
            let _ = acc_warm.lookup_batch_accelerated(&gguf, &push_toks, 2).unwrap();
        }
        let (warm_v, m_w2) = acc_warm.lookup_batch_accelerated(&gguf, &toks, 2).unwrap();
        assert_eq!(m_w2.coalesced_io_syscalls, 0, "Evicted rows must hit in 2-bit warm slab with 0 disk I/O");
        assert!(cosine_similarity(&ref_v, &warm_v) > 0.90);

        // 4. Zero-RAM OS PageCache Pre-Stager (`prestage_os_pagecache_only`) including 4 KiB straddling rows
        assert_eq!(acc.prestage_os_pagecache_only(&gguf, &[], 4).unwrap(), 0);
        let long_toks: Vec<u32> = (0..128u32).map(|i| i * 17 + 3).collect();
        let touched_pages = acc.prestage_os_pagecache_only(&gguf, &long_toks, 8).unwrap();
        assert!(touched_pages > 0);
    }

    #[test]
    fn test_10_mtp_coupled_solver_knapsack_iq4xs_tier2_override_and_bpe_sse_lookahead() {
        let guard = temp_gguf_path("mtp_knapsack");
        synthesize_demo_moe_engram_gguf(&guard.0, 128, 1, 2, 64).unwrap();
        let mut fake = GgufFile::open(&guard.0).unwrap();
        let mib = 1024 * 1024u64;

        // 1. `Iq4Xs` supports `CPU_REPACK`; `Iq2Xxs` / `Iq2S` / `Tq1_0` fall back to `=CPU` via `build_anti_belady_tier2_override`
        assert!(is_cpu_repack_supported(GgmlType::Iq4Xs));
        fake.tensors = (0..3usize)
            .map(|b| GgufTensorInfo {
                name: format!("blk.{b}.ffn_gate_exps.weight"),
                dims: vec![1024, 1024],
                ggml_type: GgmlType::Iq4Xs,
                rel_offset: (b as u64) * 200 * mib,
                abs_offset: 4096 + (b as u64) * 200 * mib,
                byte_len: 200 * mib,
            })
            .collect();
        let (ot_iq4xs, _, k_iq4xs) =
            build_anti_belady_repack_override(&fake, 3, 700.0).expect("IQ4_XS must support CPU_REPACK");
        assert_eq!(k_iq4xs, 2);
        assert_eq!(ot_iq4xs, "^blk\\.(0|1)\\..*_exps\\.=CPU_REPACK");

        for non_repack_ty in [GgmlType::Iq2Xxs, GgmlType::Iq2S, GgmlType::Tq1_0] {
            fake.tensors[0].ggml_type = non_repack_ty;
            assert!(build_anti_belady_repack_override(&fake, 3, 700.0).is_none());
            let (ot_cpu_fb, _, k_fb) = build_anti_belady_tier2_override(&fake, 3, 700.0)
                .expect("Tier-2 override must emit =CPU fallback on non-repackable quants");
            assert_eq!(k_fb, 2);
            assert_eq!(ot_cpu_fb, "^blk\\.(0|1)\\..*_exps\\.=CPU");
        }

        // 2. 0-1 Knapsack heterogeneous MoE placement vs prefix `-ncmoe`:
        //    Blocks `[500, 200, 500, 200]` MiB with `450` MiB VRAM budget:
        //    - Contiguous prefix `-ncmoe` can only keep `blk.3` (`200` MiB) on GPU (`ncmoe = 3`).
        //    - 0-1 Knapsack keeps BOTH `blk.1` (`200`) + `blk.3` (`200`) = `400` MiB on GPU (`+200` MiB extra VRAM)!
        let sizes = [500 * mib, 200 * mib, 500 * mib, 200 * mib];
        let mut fake_knap = GgufFile::open(&guard.0).unwrap();
        fake_knap.metadata.insert(
            "qwen4exp.block_count".to_string(),
            GgufValue::U64(4),
        );
        fake_knap.tensors = sizes
            .iter()
            .enumerate()
            .map(|(b, &sz)| GgufTensorInfo {
                name: format!("blk.{b}.ffn_gate_exps.weight"),
                dims: vec![1024, 1024],
                ggml_type: GgmlType::Q4K,
                rel_offset: (b as u64) * 512 * mib,
                abs_offset: 4096 + (b as u64) * 512 * mib,
                byte_len: sz,
            })
            .collect();
        fake_knap.file_size = 2048 * mib;

        let plan_knap =
            solve_three_tier_split_with_options(core::slice::from_ref(&fake_knap), 450.0, 0.0, 2000.0, false);
        assert_eq!(plan_knap.recommended_ncmoe, 3);
        assert_eq!(
            plan_knap.knapsack_cpu_moe_override.as_deref(),
            Some("^blk\\.(0|2)\\..*_exps\\.=CPU")
        );
        assert!((plan_knap.knapsack_extra_vram_moe_mib - 200.0).abs() < 1e-5);

        // 3. Coupled MTP (`blk.40` = `90 MiB` non-MoE + `364 MiB` MoE = `454 MiB`) OOM-prevention solver:
        let mut fake_mtp = GgufFile::open(&guard.0).unwrap();
        fake_mtp
            .metadata
            .insert("qwen4exp.block_count".to_string(), GgufValue::U64(40));
        let mut mtp_tensors = Vec::new();
        for b in 0..40usize {
            mtp_tensors.push(GgufTensorInfo {
                name: format!("blk.{b}.ffn_gate_exps.weight"),
                dims: vec![1024, 1024],
                ggml_type: GgmlType::Q4K,
                rel_offset: 0,
                abs_offset: 4096,
                byte_len: 400 * mib,
            });
        }
        // Extra MTP head `blk.40` (with `.eh_proj.` marker matching real Qwen4-35B-A3B GGUF):
        // 90 MiB non-MoE (`eh_proj` + `attn_q`) + 364 MiB routed MoE = 454 MiB
        mtp_tensors.push(GgufTensorInfo {
            name: "blk.40.eh_proj.weight".to_string(),
            dims: vec![1024, 1024],
            ggml_type: GgmlType::Q8_0,
            rel_offset: 0,
            abs_offset: 4096,
            byte_len: 10 * mib,
        });
        mtp_tensors.push(GgufTensorInfo {
            name: "blk.40.attn_q.weight".to_string(),
            dims: vec![1024, 1024],
            ggml_type: GgmlType::Q8_0,
            rel_offset: 0,
            abs_offset: 4096,
            byte_len: 80 * mib,
        });
        mtp_tensors.push(GgufTensorInfo {
            name: "blk.40.ffn_gate_exps.weight".to_string(),
            dims: vec![1024, 1024],
            ggml_type: GgmlType::Q4K,
            rel_offset: 0,
            abs_offset: 4096,
            byte_len: 364 * mib,
        });
        fake_mtp.tensors = mtp_tensors;
        fake_mtp.file_size = 17_000 * mib;

        // With 12,150 MiB VRAM budget (`0` headroom):
        // - Without MTP (`include_mtp = false`): `blk.40` skipped -> 30 x 400 = 12,000 MiB fits (`ncmoe = 10`).
        // - With MTP (`include_mtp = true`): `blk.40` active non-MoE (`90 MiB`) leaves `12,060 MiB` for MoE!
        //   Pinning `blk.40` MoE (`364 MiB`, `Q4_K`) to CPU via `^blk\.40\..*_exps\.=CPU_REPACK` keeps all 30 main MoE blocks
        //   (`12,000 <= 12,060 MiB`) on GPU WITHOUT CUDA OOM!
        let p_no_mtp =
            solve_three_tier_split_with_options(core::slice::from_ref(&fake_mtp), 12_150.0, 0.0, 12_000.0, false);
        let p_with_mtp =
            solve_three_tier_split_with_options(core::slice::from_ref(&fake_mtp), 12_150.0, 0.0, 12_000.0, true);
        assert_eq!(p_no_mtp.recommended_ncmoe, 10);
        assert!(p_with_mtp.mtp_head_included);
        assert_eq!(
            p_with_mtp.mtp_cpu_moe_override.as_deref(),
            Some("^blk\\.40\\..*_exps\\.=CPU_REPACK")
        );
        assert!(p_with_mtp.fits_without_oom);

        // 4. Analytical Sparse-MoE MTP draft fanout breakeven selector & `--spec-type draft-mtp` CLI parser
        let b_all_gpu = select_optimal_mtp_draft_fanout(256, 8, 0, 40, 0.78);
        let b_heavy_cpu = select_optimal_mtp_draft_fanout(256, 8, 28, 40, 0.78);
        assert!((1..=3).contains(&b_all_gpu) && (1..=3).contains(&b_heavy_cpu));
        assert!(
            b_all_gpu >= b_heavy_cpu,
            "Higher GPU MoE residency should allow >= draft fanout ({b_all_gpu} vs {b_heavy_cpu})"
        );
        let mtp_help = "\
  --spec-type none,draft-mtp,ngram-simple,ngram-mod\n\
  --spec-draft-n-max N  max draft tokens\n\
  --spec-draft-n-min N  min draft tokens\n";
        let mtp_args = parse_speculative_args_from_help(mtp_help, 2);
        assert_eq!(
            mtp_args,
            vec!["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"]
        );

        // 5. Embedded GGUF BPE Tokenizer + SSE delta parser + decode-time lookahead window
        let demo_gguf = GgufFile::open(&guard.0).unwrap();
        let bpe = GgufBpeTokenizer::from_gguf(&demo_gguf).expect("Demo GGUF embeds BPE tokenizer");
        assert_eq!(bpe.encode("", true), Vec::<u32>::new());
        let ids = bpe.encode("<|im_start|>hello<|im_end|>", true);
        assert_eq!(ids.first().copied(), Some(1));
        assert_eq!(ids.last().copied(), Some(2));
        let decoded = bpe.decode(&ids);
        assert_eq!(decoded, "<|im_start|>hello<|im_end|>");

        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"VMem!\\n\"}}]}\n\ndata: [DONE]\n";
        assert_eq!(extract_sse_delta_content(sse), "Hello VMem!\n");

        let mut uni = std::collections::HashMap::new();
        uni.insert(9u32, vec![13u32, 21u32]);
        let mut bi = std::collections::HashMap::new();
        bi.insert((5u32, 9u32), vec![13u32]);
        let win = build_decode_lookahead_ple_window(&[2, 5, 9, 13, 2, 5], 9, &uni, &bi, 248_044);
        assert!(win.contains(&13) && win.contains(&21));
    }

    #[test]
    fn test_11_on_device_graph_multi_arch_shexp_qknorm_tri_engine_and_kulisch_determinism() {
        // 1. Multi-Shard (`shard1` + `shard2`) + Hybrid Dense (Layer 0, separate `attn_gate`) &
        //    Sparse MoE + Shared Expert `_shexp` + `ffn_gate_inp_shexp` (Layer 1, per-head interleaved
        //    `2 * q_dim` `attn_q` gate) + QK-RMSNorm + Dynamic `rope.freq_base = 500_000.0` + Tied `output.weight`!
        let pid = std::process::id();
        let sh1_path = TempFileGuard(
            std::env::temp_dir().join(format!("vmem_v5_hybrid_{pid}-00001-of-00002.gguf")),
        );
        let sh2_path = TempFileGuard(
            std::env::temp_dir().join(format!("vmem_v5_hybrid_{pid}-00002-of-00002.gguf")),
        );

        let d_model = 128usize;
        let n_q_heads = 2usize;
        let n_kv_heads = 1usize;
        let head_dim = 64usize;
        let q_dim = n_q_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let ffn_dim = 128usize;
        let shexp_dim = 64usize;
        let n_experts = 4usize;
        let vocab_size = 64usize;

        let mut rng = 0x2026_0505_CAFE_BEEFu64;
        let mut gen_v = |n: usize, sc: f32| -> Vec<f32> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                v.push((((rng & 0xFFFF) as f32) / 32768.0 - 1.0) * sc);
            }
            v
        };

        let mut b1 = GgufBuilder::new();
        b1.add_str("general.architecture", "qwen3next");
        b1.add_u32("qwen3next.block_count", 2);
        b1.add_u32("qwen3next.embedding_length", d_model as u32);
        b1.add_u32("qwen3next.attention.head_count", n_q_heads as u32);
        b1.add_u32("qwen3next.attention.head_count_kv", n_kv_heads as u32);
        b1.add_u32("qwen3next.attention.key_length", head_dim as u32);
        b1.add_u32("qwen3next.expert_feed_forward_length", ffn_dim as u32);
        b1.add_u32("qwen3next.expert_shared_feed_forward_length", shexp_dim as u32);
        b1.add_u32("qwen3next.expert_count", n_experts as u32);
        b1.add_u32("qwen3next.expert_used_count", 2);
        b1.add_f32("qwen3next.rope.freq_base", 500_000.0);
        b1.add_f32("qwen3next.attention.layer_norm_rms_epsilon", 1e-6);

        b1.add_tensor(
            "token_embd.weight",
            vec![d_model as u64, vocab_size as u64],
            GgmlType::Q8_0,
            encode_q8_0(&gen_v(vocab_size * d_model, 0.25)),
        );
        let qn0: Vec<f32> = (0..head_dim).map(|i| 0.42 + 0.06 * ((i % 5) as f32)).collect();
        let kn0: Vec<f32> = (0..head_dim).map(|i| 0.45 + 0.05 * ((i % 4) as f32)).collect();
        // Layer 0 in Shard 1: Pure Dense FFN + Separate `attn_gate` + 1D `[head_dim]` QK-RMSNorm
        b1.add_tensor("blk.0.attn_norm.weight", vec![d_model as u64], GgmlType::F32, encode_f32(&vec![1.05; d_model]));
        b1.add_tensor("blk.0.attn_q_norm.weight", vec![head_dim as u64], GgmlType::F32, encode_f32(&qn0));
        b1.add_tensor("blk.0.attn_k_norm.weight", vec![head_dim as u64], GgmlType::F32, encode_f32(&kn0));
        b1.add_tensor("blk.0.attn_q.weight", vec![d_model as u64, q_dim as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(q_dim * d_model, 0.09)));
        b1.add_tensor("blk.0.attn_gate.weight", vec![d_model as u64, q_dim as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(q_dim * d_model, 0.12)));
        b1.add_tensor("blk.0.attn_k.weight", vec![d_model as u64, kv_dim as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(kv_dim * d_model, 0.09)));
        b1.add_tensor("blk.0.attn_v.weight", vec![d_model as u64, kv_dim as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(kv_dim * d_model, 0.09)));
        b1.add_tensor("blk.0.attn_output.weight", vec![q_dim as u64, d_model as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(d_model * q_dim, 0.08)));
        b1.add_tensor("blk.0.ffn_norm.weight", vec![d_model as u64], GgmlType::F32, encode_f32(&vec![1.0; d_model]));
        b1.add_tensor("blk.0.ffn_gate.weight", vec![d_model as u64, ffn_dim as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(ffn_dim * d_model, 0.08)));
        b1.add_tensor("blk.0.ffn_up.weight", vec![d_model as u64, ffn_dim as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(ffn_dim * d_model, 0.08)));
        b1.add_tensor("blk.0.ffn_down.weight", vec![ffn_dim as u64, d_model as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(d_model * ffn_dim, 0.08)));
        b1.write_to_file(&sh1_path.0).unwrap();

        // Layer 1 + `output_norm` in Shard 2 (note: `output.weight` omitted to test tied `token_embd.weight`!):
        // Per-head interleaved `2 * q_dim` `attn_q` gate + QK-RMSNorm + Sparse MoE + `_shexp` + `ffn_gate_inp_shexp`!
        let qn1: Vec<f32> = (0..head_dim).map(|i| 0.48 + 0.04 * ((i % 7) as f32)).collect();
        let kn1: Vec<f32> = (0..head_dim).map(|i| 0.44 + 0.05 * ((i % 6) as f32)).collect();
        let mut b2 = GgufBuilder::new();
        b2.add_str("general.architecture", "qwen3next");
        b2.add_tensor("blk.1.attn_norm.weight", vec![d_model as u64], GgmlType::F32, encode_f32(&vec![0.98; d_model]));
        b2.add_tensor("blk.1.attn_q_norm.weight", vec![head_dim as u64], GgmlType::F32, encode_f32(&qn1));
        b2.add_tensor("blk.1.attn_k_norm.weight", vec![head_dim as u64], GgmlType::F32, encode_f32(&kn1));
        b2.add_tensor("blk.1.attn_q.weight", vec![d_model as u64, (2 * q_dim) as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(2 * q_dim * d_model, 0.09)));
        b2.add_tensor("blk.1.attn_k.weight", vec![d_model as u64, kv_dim as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(kv_dim * d_model, 0.09)));
        b2.add_tensor("blk.1.attn_v.weight", vec![d_model as u64, kv_dim as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(kv_dim * d_model, 0.09)));
        b2.add_tensor("blk.1.attn_output.weight", vec![q_dim as u64, d_model as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(d_model * q_dim, 0.08)));
        b2.add_tensor("blk.1.ffn_norm.weight", vec![d_model as u64], GgmlType::F32, encode_f32(&vec![1.01; d_model]));
        let mut router1 = gen_v(n_experts * d_model, 0.12);
        for e in 0..n_experts {
            for c in 0..16 {
                router1[e * d_model + e * 16 + c] += 1.0;
            }
        }
        b2.add_tensor("blk.1.ffn_gate_inp.weight", vec![d_model as u64, n_experts as u64], GgmlType::F32, encode_f32(&router1));
        b2.add_tensor("blk.1.ffn_gate_exps.weight", vec![d_model as u64, ffn_dim as u64, n_experts as u64], GgmlType::Iq4Nl, encode_iq4_nl(&gen_v(n_experts * ffn_dim * d_model, 0.08)));
        b2.add_tensor("blk.1.ffn_up_exps.weight", vec![d_model as u64, ffn_dim as u64, n_experts as u64], GgmlType::Iq4Nl, encode_iq4_nl(&gen_v(n_experts * ffn_dim * d_model, 0.08)));
        b2.add_tensor("blk.1.ffn_down_exps.weight", vec![ffn_dim as u64, d_model as u64, n_experts as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(n_experts * d_model * ffn_dim, 0.08)));
        b2.add_tensor("blk.1.ffn_gate_shexp.weight", vec![d_model as u64, shexp_dim as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(shexp_dim * d_model, 0.09)));
        b2.add_tensor("blk.1.ffn_up_shexp.weight", vec![d_model as u64, shexp_dim as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(shexp_dim * d_model, 0.09)));
        b2.add_tensor("blk.1.ffn_down_shexp.weight", vec![shexp_dim as u64, d_model as u64], GgmlType::Q8_0, encode_q8_0(&gen_v(d_model * shexp_dim, 0.08)));
        b2.add_tensor("blk.1.ffn_gate_inp_shexp.weight", vec![d_model as u64], GgmlType::F32, encode_f32(&gen_v(d_model, 0.25)));
        b2.add_tensor("output_norm.weight", vec![d_model as u64], GgmlType::F32, encode_f32(&vec![1.0; d_model]));
        b2.write_to_file(&sh2_path.0).unwrap();

        let shards = open_gguf_shards(&sh1_path.0).unwrap();
        assert_eq!(shards.len(), 2);

        let prompt = [3u32, 11, 19, 27, 35];
        let mut ref_hybrid = CpuFp32ReferenceLlm::load_shards(&shards).unwrap();
        let ref_logits = ref_hybrid.forward_sequence_shards(&shards, &prompt).unwrap();

        let mut cpu_hybrid = OpenClMoELlm::load_shards(&shards, None, 0).unwrap();
        assert!(cpu_hybrid.cfg.has_shared_expert);
        assert!(cpu_hybrid.cfg.has_qkv_gate);
        assert!(cpu_hybrid.cfg.has_qk_norm);
        assert!(cpu_hybrid.compressed_token_embd_bytes() < cpu_hybrid.fp32_equiv_token_embd_bytes());
        let cpu_rep0 = cpu_hybrid.generate_greedy_shards(&shards, &prompt, 0).unwrap();
        assert!(
            cosine_similarity(&cpu_rep0.last_logits, &ref_logits) > 0.990,
            "CPU multi-arch hybrid cosine {} <= 0.990",
            cosine_similarity(&cpu_rep0.last_logits, &ref_logits)
        );
        let cpu_gen6 = cpu_hybrid.generate_greedy_shards(&shards, &prompt, 6).unwrap();

        let gpus = list_opencl_gpus();
        for gpu in &gpus {
            let mut gpu_hybrid = OpenClMoELlm::load_shards(&shards, Some(gpu), 0).unwrap();
            // Layer 0 is Dense (`0` MoE buffers), Layer 1 is MoE (`3` contiguous slab buffers!)
            assert_eq!(gpu_hybrid.gpu_expert_cl_mem_count(), 3);
            assert_eq!(gpu_hybrid.host_kv_ram_bytes(), 0, "GPU KV-cache must NOT duplicate KV in Host RAM!");

            let gpu_rep0 = gpu_hybrid.generate_greedy_shards(&shards, &prompt, 0).unwrap();
            let cos_vs_ref = cosine_similarity(&gpu_rep0.last_logits, &ref_logits);
            let cos_vs_cpu = cosine_similarity(&gpu_rep0.last_logits, &cpu_rep0.last_logits);
            assert!(cos_vs_ref > 0.990, "GPU `{}` hybrid cos vs FP32 = {cos_vs_ref}", gpu.device_name);
            assert!(cos_vs_cpu > 0.9998, "GPU `{}` hybrid cos vs CPU = {cos_vs_cpu}", gpu.device_name);

            // Prove ZERO KV DMA writes and SINGLE 4-byte (`1` u32) blocking PCIe readback per intermediate decode token!
            let gpu_gen6 = gpu_hybrid.generate_greedy_shards(&shards, &prompt, 6).unwrap();
            assert_eq!(gpu_gen6.generated_tokens, cpu_gen6.generated_tokens);
            assert_eq!(gpu_hybrid.last_gpu_kv_dma_writes, 0);
            assert_eq!(gpu_hybrid.last_gpu_blocking_readbacks, 1);
            assert_eq!(gpu_hybrid.last_gpu_readback_bytes, 4);

            // Prove pure on-GPU `kv_copy_grow_kernel` (> 256 tokens grows capacity 256 -> 512 with 0 Host RAM!)
            let long_prompt: Vec<u32> = (0..264u32).map(|i| (i * 7 + 1) % 64).collect();
            let rep_long = gpu_hybrid.generate_greedy_shards(&shards, &long_prompt, 2).unwrap();
            assert_eq!(rep_long.generated_tokens.len(), 2);
            assert_eq!(gpu_hybrid.host_kv_ram_bytes(), 0);

            // Dynamic SwiGLU gate-threshold sparsity execution
            gpu_hybrid.set_swiglu_gate_threshold(0.02);
            let rep_sparse = gpu_hybrid.generate_greedy_shards(&shards, &prompt, 0).unwrap();
            assert!(cosine_similarity(&rep_sparse.last_logits, &gpu_rep0.last_logits) > 0.985);
        }

        // 2. Tri-Engine (`dGPU + iGPU + CPU`) Simultaneous Execution & 0-ULP Cross-Vendor Kulisch `i64` Determinism!
        let m = 128usize;
        let k = 256usize;
        let w_f32 = gen_v(m * k, 0.45);
        let x_f32 = gen_v(k, 0.80);
        let w_q4 = hyperram_vram::Group32Int4Tensor::quantize(&w_f32, k);
        let mut y_cpu_ref = vec![0.0f32; m];
        let cpu_lin = TieredLinearInt4::from_q4(None, w_q4.clone(), m, k, true).unwrap();
        cpu_lin.forward(None, &x_f32, &mut y_cpu_ref).unwrap();

        let mut y_cpu_kulisch = vec![0.0f32; m];
        cpu_lin
            .forward_deterministic_kulisch(None, &x_f32, &mut y_cpu_kulisch)
            .unwrap();
        assert!(cosine_similarity(&y_cpu_kulisch, &y_cpu_ref) > 0.9995);

        for gpu in &gpus {
            let mut rt = OpenClLlmRuntime::new(gpu, m.max(k)).unwrap();
            let gpu_lin = TieredLinearInt4::from_q4(Some(&rt), w_q4.clone(), m, k, false).unwrap();
            let mut y_gpu_kulisch = vec![0.0f32; m];
            gpu_lin
                .forward_deterministic_kulisch(Some(&mut rt), &x_f32, &mut y_gpu_kulisch)
                .unwrap();

            // 0-ULP BIT-FOR-BIT IDENTITY across CPU AVX2, AMD Radeon 520, and Intel UHD 620!
            for r in 0..m {
                assert_eq!(
                    y_gpu_kulisch[r].to_bits(),
                    y_cpu_kulisch[r].to_bits(),
                    "0-ULP Kulisch determinism violated on `{}` at row {r}: gpu={} vs cpu={}",
                    gpu.device_name,
                    y_gpu_kulisch[r],
                    y_cpu_kulisch[r]
                );
            }
        }

        if gpus.len() >= 2 {
            let mut dgpu_rt = OpenClLlmRuntime::new(&gpus[0], m.max(k)).unwrap();
            let mut igpu_rt = OpenClLlmRuntime::new(&gpus[1], m.max(k)).unwrap();
            let tri = TriEngineLinearInt4::from_q4_partitioned(
                &w_q4,
                m,
                k,
                Some(&dgpu_rt),
                Some(&igpu_rt),
                0.50,
                0.25,
            )
            .unwrap();
            assert!(tri.m_dgpu > 0 && tri.m_igpu > 0 && tri.m_cpu > 0);
            let mut y_tri = vec![0.0f32; m];
            tri.forward(Some(&mut dgpu_rt), Some(&mut igpu_rt), &x_f32, &mut y_tri)
                .unwrap();
            assert!(cosine_similarity(&y_tri, &y_cpu_ref) > 0.9999);

            // Full Tri-Engine LLM (`blk.0` CPU + `blk.1` iGPU UMA 3-Slab + Attention/LM-Head dGPU VRAM)!
            let guard_tri = temp_gguf_path("tri_engine_llm");
            synthesize_demo_moe_engram_gguf(&guard_tri.0, 128, 3, 4, 512).unwrap();
            let tri_gguf = GgufFile::open(&guard_tri.0).unwrap();
            let mut tri_llm = OpenClMoELlm::load_tri_engine(
                core::slice::from_ref(&tri_gguf),
                Some(&gpus[0]),
                Some(&gpus[1]),
                1,
                1,
            )
            .unwrap();
            let mut dgpu_llm = OpenClMoELlm::load(&tri_gguf, Some(&gpus[0]), 0).unwrap();
            let mut std_llm = OpenClMoELlm::load(&tri_gguf, None, 3).unwrap();
            let p_tri = tri_llm.generate_greedy(&tri_gguf, &prompt, 0).unwrap();
            let p_dgpu = dgpu_llm.generate_greedy(&tri_gguf, &prompt, 0).unwrap();
            let p_std = std_llm.generate_greedy(&tri_gguf, &prompt, 0).unwrap();
            assert!(
                cosine_similarity(&p_tri.last_logits, &p_std.last_logits) > 0.9995,
                "Tri-Engine vs CPU AVX2 prefill parity {} <= 0.9995",
                cosine_similarity(&p_tri.last_logits, &p_std.last_logits)
            );
            assert!(
                cosine_similarity(&p_tri.last_logits, &p_dgpu.last_logits) > 0.9995,
                "Tri-Engine vs single-dGPU prefill parity {} <= 0.9995",
                cosine_similarity(&p_tri.last_logits, &p_dgpu.last_logits)
            );
            let gen_tri = tri_llm.generate_greedy(&tri_gguf, &prompt, 8).unwrap();
            let spec_tri = tri_llm
                .generate_greedy_speculative(&tri_gguf, &prompt, 8, 4)
                .unwrap();
            assert_eq!(spec_tri.generated_tokens, gen_tri.generated_tokens);
            assert!(cosine_similarity(&spec_tri.last_logits, &gen_tri.last_logits) > 0.99999);
        }
    }

    #[test]
    fn test_12_adversarial_review_regressions_and_closed_form_quants() {
        use crate::iq_grids::{
            IQ1S_DELTA, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
            KMASK_IQ2XS, KSIGNS_IQ2XS,
        };
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream};
        use std::sync::Arc;
        use std::time::Duration;

        // ====================================================================
        // 1. Regression: AVX2 `dot_iq4_nl_q8_1_avx2` `vpmaddubsw` i16 overflow!
        // ====================================================================
        let mut iq4_pos = [0u8; 18];
        iq4_pos[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        iq4_pos[2..18].fill(0xFF); // all 32 nibbles = 15 -> KVALUES_IQ4NL[15] = +113

        let q8_pos = quantize_f32_to_gguf_q8_1(&[1.0f32; 32]);
        let dot_pos = vec_dot_gguf_q8_1(GgmlType::Iq4Nl, &iq4_pos, &q8_pos).unwrap();
        assert!(
            (dot_pos - 3616.0).abs() < 1e-2,
            "IQ4_NL +113 saturation bug: expected 3616.0, got {dot_pos}"
        );

        let q8_neg = quantize_f32_to_gguf_q8_1(&[-1.0f32; 32]);
        let dot_neg = vec_dot_gguf_q8_1(GgmlType::Iq4Nl, &iq4_pos, &q8_neg).unwrap();
        assert!(
            (dot_neg + 3616.0).abs() < 1e-2,
            "IQ4_NL -1.0 saturation bug: expected -3616.0, got {dot_neg}"
        );

        // Extreme `i8::MIN = -128` x `KVALUES_IQ4NL[0] = -127` boundary (`32 * -127 * -128 = 520192`)
        let mut iq4_min = [0u8; 18];
        iq4_min[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        iq4_min[2..18].fill(0x00); // all nibbles = 0 -> -127
        let q8_i8_min = [GgufQ8_1Block {
            qs: [-128i8; 32],
            d: 1.0,
            sum: -32.0 * 128.0,
        }];
        let dot_i8_min = vec_dot_gguf_q8_1(GgmlType::Iq4Nl, &iq4_min, &q8_i8_min).unwrap();
        assert!(
            (dot_i8_min - 520_192.0).abs() < 1e-2,
            "IQ4_NL i8::MIN boundary failed: expected 520192.0, got {dot_i8_min}"
        );

        // ====================================================================
        // 2. Closed-Form Exact `libggml` Math on Q2_K, Q3_K, IQ1_S/M, IQ2_*, IQ3_*
        // ====================================================================
        let mut out256 = [0.0f32; 256];

        // 2a. Q2_K (`84 B`, 256 elems): d = 2.0 (`0x4000`), min = 0.5 (`0x3800`),
        //     scales[0] = 0x23 (`sc=3, m=2 -> dl0=6.0, ml0=1.0`), qs[0] = 0b11_10_01_00 = 0xE4
        let mut q2k = [0u8; 84];
        q2k[0] = 0x23;
        q2k[1] = 0x15; // sc=5, m=1 -> dl1=10.0, ml1=0.5
        q2k[16] = 0xE4; // shift 0->0, shift 2->1, shift 4->2, shift 6->3
        q2k[16 + 16] = 0x03; // q[16] & 3 == 3
        q2k[80..82].copy_from_slice(&0x4000u16.to_le_bytes());
        q2k[82..84].copy_from_slice(&0x3800u16.to_le_bytes());
        dequantize_gguf_bytes(GgmlType::Q2K, &q2k, &mut out256).unwrap();
        assert_eq!(out256[0], 6.0 * 0.0 - 1.0); // -1.0
        assert_eq!(out256[16], 10.0 * 3.0 - 0.5); // 29.5

        // 2b. Q3_K (`110 B`, 256 elems): d_all = 0.5 (`0x3800`), scales[0] = 35 (`dl0 = 0.5*(35-32) = 1.5`)
        //     `scales[0] = (a0 & 0x0F) | (((tmp >> 0) & 0x03) << 4)`: for 35 (`0x23`), low nibble=3, top2=2
        let mut q3k = [0u8; 110];
        q3k[0] = 0x00; // hm[0] bit 0 = 0 -> subtract 4
        q3k[1] = 0x01; // hm[1] bit 0 = 1 -> subtract 0
        q3k[32] = 0x03; // qs[0] & 3 = 3 -> qv = 3 - 4 = -1
        q3k[33] = 0x02; // qs[1] & 3 = 2 -> qv = 2 - 0 = +2
        q3k[96] = 0x03; // a0 byte 0 low nibble = 3
        q3k[104] = 0x02; // tmp byte 0 bits 0..1 = 2 -> (2 << 4) | 3 = 35
        q3k[108..110].copy_from_slice(&0x3800u16.to_le_bytes()); // d_all = 0.5
        dequantize_gguf_bytes(GgmlType::Q3K, &q3k, &mut out256).unwrap();
        assert_eq!(out256[0], -1.5);
        assert_eq!(out256[1], 3.0);

        // 2c. IQ1_S (`50 B`): d = 1.0 (`0x3C00`), ib=0: qh_ib = 0xA001 -> sign delta neg (`0x8000`),
        //     scale bits `(qh_ib >> 12) & 7 = 2 -> dl = 1.0 * (2*2 + 1) = 5.0`, l=0 high bits = 1 (`g_idx = 0x105`)
        let mut iq1s = [0u8; 50];
        iq1s[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        iq1s[2] = 0x05;
        iq1s[34..36].copy_from_slice(&0xA001u16.to_le_bytes());
        dequantize_gguf_bytes(GgmlType::Iq1S, &iq1s, &mut out256).unwrap();
        let g1s = IQ1S_GRID[0x105].to_le_bytes();
        for j in 0..8 {
            assert_eq!(out256[j], 5.0 * ((g1s[j] as i8 as f32) - IQ1S_DELTA));
        }

        // 2d. IQ1_M (`56 B`): embedded `scale_u16 = 0x3C00` (`d = 1.0`), `sc[0]` low 3 bits = 3 (`dl1 = 7.0`),
        //     `qh[0] = 0x09` -> `idx[0] = qs[0] | ((0x09 << 8) & 0x700) = 0x102`, `delta[0] = -IQ1S_DELTA` (`0x08` set)
        let mut iq1m = [0u8; 56];
        iq1m[0] = 0x02;
        iq1m[32] = 0x09;
        let sc0: u16 = 3; // top nibble 0 (bits 0..3 of 0x3C00 = 0), low 3 bits = 3
        let sc1: u16 = 0x0 << 12; // bits 4..7 of 0x3C00 = 0
        let sc2: u16 = 0xC << 12; // bits 8..11 of 0x3C00 = 0xC
        let sc3: u16 = 0x3 << 12; // bits 12..15 of 0x3C00 = 0x3
        iq1m[48..50].copy_from_slice(&sc0.to_le_bytes());
        iq1m[50..52].copy_from_slice(&sc1.to_le_bytes());
        iq1m[52..54].copy_from_slice(&sc2.to_le_bytes());
        iq1m[54..56].copy_from_slice(&sc3.to_le_bytes());
        dequantize_gguf_bytes(GgmlType::Iq1M, &iq1m, &mut out256).unwrap();
        let g1m = IQ1S_GRID[0x102].to_le_bytes();
        for j in 0..8 {
            assert_eq!(out256[j], 7.0 * ((g1m[j] as i8 as f32) - IQ1S_DELTA));
        }

        // 2e. IQ2_XXS (`66 B`): d = 2.0 (`0x4000`), aux8[0] = 3, aux1 = (3 << 28) | 1 -> db = 2*(0.5+3)*0.25 = 1.75
        let mut iq2xxs = [0u8; 66];
        iq2xxs[0..2].copy_from_slice(&0x4000u16.to_le_bytes());
        iq2xxs[2] = 3;
        iq2xxs[6..10].copy_from_slice(&((3u32 << 28) | 1u32).to_le_bytes());
        dequantize_gguf_bytes(GgmlType::Iq2Xxs, &iq2xxs, &mut out256).unwrap();
        let g2xxs = IQ2XXS_GRID[3].to_le_bytes();
        let sg_1 = KSIGNS_IQ2XS[1];
        for j in 0..8 {
            let s = if (sg_1 & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
            assert_eq!(out256[j], 1.75 * (g2xxs[j] as f32) * s);
        }

        // 2f. IQ2_XS (`74 B`): d = 2.0 (`0x4000`), q16 = (5 << 9) | 260, scales[0] = 0x13 (`db0 = 2*(0.5+3)*0.25 = 1.75`)
        let mut iq2xs = [0u8; 74];
        iq2xs[0..2].copy_from_slice(&0x4000u16.to_le_bytes());
        iq2xs[2..4].copy_from_slice(&((5u16 << 9) | 260u16).to_le_bytes());
        iq2xs[66] = 0x13;
        dequantize_gguf_bytes(GgmlType::Iq2Xs, &iq2xs, &mut out256).unwrap();
        let g2xs = IQ2XS_GRID[260].to_le_bytes();
        let sg_5 = KSIGNS_IQ2XS[5];
        for j in 0..8 {
            let s = if (sg_5 & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
            assert_eq!(out256[j], 1.75 * (g2xs[j] as f32) * s);
        }

        // 2g. IQ2_S (`82 B`): d = 2.0 (`0x4000`), qs[0] = 0x11, qh[0] = 0x02 (`(0x02 << 8) & 0x300 = 0x200 -> g_idx = 0x211`),
        //     signs[0] = 0b1010_0101 (`0xA5`), scales[0] = 0x03 (`db0 = 1.75`)
        let mut iq2s = [0u8; 82];
        iq2s[0..2].copy_from_slice(&0x4000u16.to_le_bytes());
        iq2s[2] = 0x11;
        iq2s[34] = 0xA5;
        iq2s[66] = 0x02;
        iq2s[74] = 0x03;
        dequantize_gguf_bytes(GgmlType::Iq2S, &iq2s, &mut out256).unwrap();
        let g2s = IQ2S_GRID[0x211].to_le_bytes();
        for j in 0..8 {
            let s = if (0xA5 & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
            assert_eq!(out256[j], 1.75 * (g2s[j] as f32) * s);
        }

        // 2h. IQ3_XXS (`98 B`): d = 1.0 (`0x3C00`), qs[0]=4, qs[1]=9, aux32 = (3 << 28) | 2 (`db = 1*(0.5+3)*0.5 = 1.75`)
        let mut iq3xxs = [0u8; 98];
        iq3xxs[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        iq3xxs[2] = 4;
        iq3xxs[3] = 9;
        iq3xxs[66..70].copy_from_slice(&((3u32 << 28) | 2u32).to_le_bytes());
        dequantize_gguf_bytes(GgmlType::Iq3Xxs, &iq3xxs, &mut out256).unwrap();
        let g3x_a = IQ3XXS_GRID[4].to_le_bytes();
        let g3x_b = IQ3XXS_GRID[9].to_le_bytes();
        let sg_2 = KSIGNS_IQ2XS[2];
        for j in 0..4 {
            let s0 = if (sg_2 & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
            let s1 = if (sg_2 & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
            assert_eq!(out256[j], 1.75 * (g3x_a[j] as f32) * s0);
            assert_eq!(out256[j + 4], 1.75 * (g3x_b[j] as f32) * s1);
        }

        // 2i. IQ3_S (`110 B`): d = 0.5 (`0x3800`), qs[0]=7, qs[1]=12, qh[0]=0x03 (`l=0`: bit0->256, bit1->256),
        //     signs[0]=0x5A, scales[0]=0x02 (`db1 = 0.5 * (1 + 2*2) = 2.5`)
        let mut iq3s = [0u8; 110];
        iq3s[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        iq3s[2] = 7;
        iq3s[3] = 12;
        iq3s[66] = 0x03;
        iq3s[74] = 0x5A;
        iq3s[106] = 0x02;
        dequantize_gguf_bytes(GgmlType::Iq3S, &iq3s, &mut out256).unwrap();
        let g3s_a = IQ3S_GRID[256 + 7].to_le_bytes();
        let g3s_b = IQ3S_GRID[256 + 12].to_le_bytes();
        for j in 0..4 {
            let s0 = if (0x5A & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
            let s1 = if (0x5A & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
            assert_eq!(out256[j], 2.5 * (g3s_a[j] as f32) * s0);
            assert_eq!(out256[j + 4], 2.5 * (g3s_b[j] as f32) * s1);
        }

        // ====================================================================
        // 3. Regression: `OpenClMoELlm` 0-ULP Kulisch `i64` Mode across `GpuSlab3`
        //    (dGPU + iGPU + Tri-Engine + CPU) & Mode-Toggle KV Capacity Sync!
        // ====================================================================
        let gpus = list_opencl_gpus();
        let guard_k = temp_gguf_path("kulisch_moe_slab_parity");
        synthesize_demo_moe_engram_gguf(&guard_k.0, 128, 3, 4, 256).unwrap();
        let k_gguf = GgufFile::open(&guard_k.0).unwrap();
        let prompt_k: Vec<u32> = vec![3, 11, 19, 27, 5, 13];

        let mut cpu_k = OpenClMoELlm::load(&k_gguf, None, 3).unwrap();
        cpu_k.set_deterministic_kulisch_mode(true);
        let rep_cpu_k = cpu_k.generate_greedy(&k_gguf, &prompt_k, 4).unwrap();

        for gpu in &gpus {
            // `ncmoe = 0` forces ALL 3 MoE layers into `LayerMoEStorage::GpuSlab3`!
            let mut gpu_k = OpenClMoELlm::load(&k_gguf, Some(gpu), 0).unwrap();
            let rep_fast0 = gpu_k.generate_greedy(&k_gguf, &prompt_k, 0).unwrap();

            gpu_k.set_deterministic_kulisch_mode(true);
            let rep_gpu_k0 = gpu_k.generate_greedy(&k_gguf, &prompt_k, 0).unwrap();
            assert!(
                cosine_similarity(&rep_gpu_k0.last_logits, &rep_fast0.last_logits) > 0.995,
                "Kulisch prefill diverged from fast GPU on `{}`: cosine vs fast GPU = {}",
                gpu.device_name,
                cosine_similarity(&rep_gpu_k0.last_logits, &rep_fast0.last_logits)
            );

            let rep_gpu_k = gpu_k.generate_greedy(&k_gguf, &prompt_k, 4).unwrap();
            assert_eq!(
                rep_gpu_k.generated_tokens, rep_cpu_k.generated_tokens,
                "0-ULP token mismatch on `{}`",
                gpu.device_name
            );
            for i in 0..rep_cpu_k.last_logits.len() {
                assert_eq!(
                    rep_gpu_k.last_logits[i].to_bits(),
                    rep_cpu_k.last_logits[i].to_bits(),
                    "0-ULP full-MoE Kulisch bit mismatch on `{}` at logit {i}: gpu={} vs cpu={}",
                    gpu.device_name,
                    rep_gpu_k.last_logits[i],
                    rep_cpu_k.last_logits[i]
                );
            }

            // Mode-toggle KV capacity sync regression: grow host KV > 256 in Kulisch mode,
            // then switch back to GPU mode (`host_kv_ram_bytes() == 0`) and run > 256 tokens!
            let long_p: Vec<u32> = (0..264).map(|i| ((i * 7 + 1) % 64) as u32).collect();
            let _ = gpu_k.generate_greedy(&k_gguf, &long_p, 0).unwrap();
            gpu_k.set_deterministic_kulisch_mode(false);
            assert_eq!(gpu_k.host_kv_ram_bytes(), 0);
            let rep_after_toggle = gpu_k.generate_greedy(&k_gguf, &long_p, 2).unwrap();
            assert_eq!(rep_after_toggle.generated_tokens.len(), 2);
            assert!(rep_after_toggle.last_logits.iter().all(|v| v.is_finite()));
        }

        if gpus.len() >= 2 {
            // Tri-Engine (`blk.0` CPU + `blk.1` iGPU Slab3 + `blk.2` dGPU Slab3) 0-ULP Kulisch parity!
            let mut tri_k = OpenClMoELlm::load_tri_engine(
                core::slice::from_ref(&k_gguf),
                Some(&gpus[0]),
                Some(&gpus[1]),
                1,
                1,
            )
            .unwrap();
            tri_k.set_deterministic_kulisch_mode(true);
            let rep_tri_k = tri_k.generate_greedy(&k_gguf, &prompt_k, 4).unwrap();
            assert_eq!(rep_tri_k.generated_tokens, rep_cpu_k.generated_tokens);
            for i in 0..rep_cpu_k.last_logits.len() {
                assert_eq!(
                    rep_tri_k.last_logits[i].to_bits(),
                    rep_cpu_k.last_logits[i].to_bits(),
                    "0-ULP Tri-Engine Kulisch bit mismatch at logit {i}"
                );
            }
        }

        // ====================================================================
        // 4. Regression: Kernel Bounds Validation & `top_k = 20 > 16` GPU MoE Router!
        // ====================================================================
        // 4a. Reject unaligned `d_model = 48`
        {
            let g_bad = temp_gguf_path("bad_dmodel_48");
            let mut b = GgufBuilder::new();
            b.add_str("general.architecture", "vmem_moe");
            b.add_u32("vmem_moe.embedding_length", 48);
            b.add_u32("vmem_moe.block_count", 1);
            b.add_u32("vmem_moe.attention.head_count", 1);
            b.add_u32("vmem_moe.attention.head_count_kv", 1);
            b.add_u32("vmem_moe.attention.key_length", 48);
            b.add_tensor(
                "token_embd.weight",
                vec![48, 16],
                GgmlType::F32,
                vec![0u8; 48 * 16 * 4],
            );
            b.write_to_file(&g_bad.0).unwrap();
            let f_bad = GgufFile::open(&g_bad.0).unwrap();
            assert!(OpenClMoELlm::load(&f_bad, None, 1).is_err());
        }

        if let Some(gpu0) = gpus.first() {
            // 4b. Reject `n_experts = 1025 > 1024`, `n_experts_used = 33 > 32`, and `head_dim = 512 > 256` on GPU
            for (tag, n_exp, topk, hdim) in [
                ("bad_exp_1025", 1025u32, 4u32, 32u32),
                ("bad_topk_33", 64u32, 33u32, 32u32),
                ("bad_hdim_512", 4u32, 2u32, 512u32),
            ] {
                let g_lim = temp_gguf_path(tag);
                let mut b = GgufBuilder::new();
                b.add_str("general.architecture", "vmem_moe");
                b.add_u32("vmem_moe.embedding_length", 64);
                b.add_u32("vmem_moe.block_count", 1);
                b.add_u32("vmem_moe.attention.head_count", 2);
                b.add_u32("vmem_moe.attention.head_count_kv", 2);
                b.add_u32("vmem_moe.attention.key_length", hdim);
                b.add_u32("vmem_moe.expert_count", n_exp);
                b.add_u32("vmem_moe.expert_used_count", topk);
                b.add_u32("vmem_moe.expert_feed_forward_length", 64);
                b.add_tensor(
                    "token_embd.weight",
                    vec![64, 16],
                    GgmlType::F32,
                    vec![0u8; 64 * 16 * 4],
                );
                b.write_to_file(&g_lim.0).unwrap();
                let f_lim = GgufFile::open(&g_lim.0).unwrap();
                assert!(
                    OpenClMoELlm::load(&f_lim, Some(gpu0), 0).is_err(),
                    "Expected GPU limit rejection for `{tag}`"
                );
            }

            // 4c. Succeed on GPU with `n_experts = 24, n_experts_used = 20` (`> 16` old `sel_v[16]` overflow!)
            let g_k20 = temp_gguf_path("gpu_topk_20");
            let d20 = 64usize;
            let v20 = 32usize;
            let e20 = 24usize;
            let k20 = 20usize;
            let mk_v = |len: usize, seed: usize| -> Vec<f32> {
                let mut st = 0x9E37_79B9_7F4A_7C15u64 ^ ((seed as u64 + 1) * 0xBF58_476D_1CE4_E5B9);
                let mut out = Vec::with_capacity(len);
                for _ in 0..len {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    out.push((((st & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.15);
                }
                out
            };
            let mut b20 = GgufBuilder::new();
            b20.add_str("general.architecture", "vmem_moe");
            b20.add_u32("vmem_moe.embedding_length", d20 as u32);
            b20.add_u32("vmem_moe.block_count", 1);
            b20.add_u32("vmem_moe.attention.head_count", 2);
            b20.add_u32("vmem_moe.attention.head_count_kv", 2);
            b20.add_u32("vmem_moe.attention.key_length", 32);
            b20.add_u32("vmem_moe.expert_count", e20 as u32);
            b20.add_u32("vmem_moe.expert_used_count", k20 as u32);
            b20.add_u32("vmem_moe.expert_feed_forward_length", d20 as u32);
            b20.add_tensor(
                "token_embd.weight",
                vec![d20 as u64, v20 as u64],
                GgmlType::Q8_0,
                encode_q8_0(&mk_v(v20 * d20, 1)),
            );
            b20.add_tensor(
                "output_norm.weight",
                vec![d20 as u64],
                GgmlType::F32,
                encode_f32(&vec![1.0f32; d20]),
            );
            b20.add_tensor(
                "output.weight",
                vec![d20 as u64, v20 as u64],
                GgmlType::Q8_0,
                encode_q8_0(&mk_v(v20 * d20, 2)),
            );
            b20.add_tensor(
                "blk.0.attn_norm.weight",
                vec![d20 as u64],
                GgmlType::F32,
                encode_f32(&vec![1.0f32; d20]),
            );
            for (nm, sd) in [
                ("blk.0.attn_q.weight", 3),
                ("blk.0.attn_k.weight", 4),
                ("blk.0.attn_v.weight", 5),
                ("blk.0.attn_output.weight", 6),
            ] {
                b20.add_tensor(
                    nm,
                    vec![d20 as u64, d20 as u64],
                    GgmlType::Q8_0,
                    encode_q8_0(&mk_v(d20 * d20, sd)),
                );
            }
            b20.add_tensor(
                "blk.0.ffn_norm.weight",
                vec![d20 as u64],
                GgmlType::F32,
                encode_f32(&vec![1.0f32; d20]),
            );
            b20.add_tensor(
                "blk.0.ffn_gate_inp.weight",
                vec![d20 as u64, e20 as u64],
                GgmlType::F32,
                encode_f32(&mk_v(e20 * d20, 7)),
            );
            for (nm, sd) in [
                ("blk.0.ffn_gate_exps.weight", 8),
                ("blk.0.ffn_up_exps.weight", 9),
                ("blk.0.ffn_down_exps.weight", 10),
            ] {
                b20.add_tensor(
                    nm,
                    vec![d20 as u64, d20 as u64, e20 as u64],
                    GgmlType::Q8_0,
                    encode_q8_0(&mk_v(e20 * d20 * d20, sd)),
                );
            }
            b20.write_to_file(&g_k20.0).unwrap();
            let f_k20 = GgufFile::open(&g_k20.0).unwrap();
            let mut ref20 = CpuFp32ReferenceLlm::load(&f_k20).unwrap();
            let ref20_logits = ref20
                .forward_sequence_shards(core::slice::from_ref(&f_k20), &[1, 4, 9])
                .unwrap();
            let mut cpu20 = OpenClMoELlm::load(&f_k20, None, 1).unwrap();
            let cpu20_rep = cpu20.generate_greedy(&f_k20, &[1, 4, 9], 0).unwrap();
            for gpu in &gpus {
                let mut llm20 = OpenClMoELlm::load(&f_k20, Some(gpu), 0).unwrap();
                let rep20 = llm20.generate_greedy(&f_k20, &[1, 4, 9], 0).unwrap();
                let cos_cpu = cosine_similarity(&rep20.last_logits, &cpu20_rep.last_logits);
                let cos_ref = cosine_similarity(&rep20.last_logits, &ref20_logits);
                assert!(
                    cos_cpu > 0.9995,
                    "top_k=20 GPU router vs CPU INT4 failed on `{}`: cos={cos_cpu}",
                    gpu.device_name
                );
                assert!(
                    cos_ref > 0.990,
                    "top_k=20 GPU router vs FP32 reference failed on `{}`: cos={cos_ref}",
                    gpu.device_name
                );
            }
        }

        // ====================================================================
        // 5. Regression: `serve-qwen4` HTTP Chunked Proxy, `\uXXXX` + Surrogate JSON,
        //    Split UTF-8 SSE Streaming, Unicode BPE Pre-Tokenization, & `blk.40` MTP!
        // ====================================================================
        // 5a. JSON `\uXXXX` + UTF-16 surrogate pair unescaping
        let json_req = r#"{"messages":[{"role":"user","content":"Xin ch\u00e0o \ud83d\ude80"}]}"#;
        assert_eq!(extract_openai_json_prompts(json_req), "Xin chào 🚀");
        let sse_esc = "data: {\"choices\":[{\"delta\":{\"content\":\"Vi\\u1ec7t \\ud83d\\udd25\"}}]}\n";
        assert_eq!(extract_sse_delta_content(sse_esc), "Việt 🔥");

        // 5b. HTTP chunked framing parser (`Ok(None)` incomplete, `Ok(Some)` valid, `Err` malformed)
        assert_eq!(decode_http_chunked_body(b"5\r\nhello"), Ok(None));
        assert!(decode_http_chunked_body(b"ZZZZ\r\nhello\r\n").is_err());
        let (_, dec_ch) = decode_http_chunked_body(b"5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\n\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(dec_ch, b"hello world");

        // 5c. Live loopback TCP proxy with `Transfer-Encoding: chunked` request + split 3-byte UTF-8 SSE response!
        let backend_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let backend_addr = backend_listener.local_addr().unwrap().to_string();
        let proxy_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();

        let sse_line = "data: {\"choices\":[{\"delta\":{\"content\":\"Tiếng Việt\"}}]}\n\ndata: [DONE]\n\n";
        let sse_bytes = sse_line.as_bytes().to_vec();
        // Split right inside the 3-byte UTF-8 sequence of `'ế'` (`0xE1, 0xBA, 0xBF`)!
        let split_at = sse_bytes
            .windows(3)
            .position(|w| w == [0xE1, 0xBA, 0xBF])
            .unwrap()
            + 1;

        let backend_handle = std::thread::spawn(move || -> Vec<u8> {
            let (mut sock, _) = backend_listener.accept().unwrap();
            sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut req_received = Vec::new();
            let mut buf = [0u8; 1024];
            loop {
                let n = sock.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break;
                }
                req_received.extend_from_slice(&buf[..n]);
                if req_received.windows(5).any(|w| w == b"0\r\n\r\n") {
                    break;
                }
            }
            let hdr = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            sock.write_all(hdr).unwrap();
            sock.write_all(&sse_bytes[..split_at]).unwrap();
            sock.flush().unwrap();
            std::thread::sleep(Duration::from_millis(15));
            sock.write_all(&sse_bytes[split_at..]).unwrap();
            sock.flush().unwrap();
            req_received
        });

        let sh_arc = Arc::new(vec![GgufFile::open(&guard_k.0).unwrap()]);
        let eng_idx = sh_arc[0]
            .tensors
            .iter()
            .position(|t| t.name == "per_layer_token_embd.weight")
            .unwrap();
        let acc_arc = Arc::new(
            EngramAccelerator::new(&sh_arc, &sh_arc[0].tensors[eng_idx], 8, 64).unwrap(),
        );
        let bpe_proxy = GgufBpeTokenizer::from_gguf(&sh_arc[0]).ok();
        let sh_proxy = Arc::clone(&sh_arc);
        let acc_proxy = Arc::clone(&acc_arc);
        let backend_addr_cl = backend_addr.clone();
        let proxy_handle = std::thread::spawn(move || {
            let (client_sock, _) = proxy_listener.accept().unwrap();
            client_sock
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            proxy_http_with_engram_prestage(
                client_sock,
                &backend_addr_cl,
                &sh_proxy,
                Some((0, acc_proxy)),
                bpe_proxy.as_ref(),
            )
            .unwrap();
        });

        let mut client = TcpStream::connect(proxy_addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let body_json = br#"{"messages":[{"role":"user","content":"Xin ch\u00e0o VMem"}]}"#;
        let part1 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n",
            20
        );
        client.write_all(part1.as_bytes()).unwrap();
        client.write_all(&body_json[..20]).unwrap();
        client.write_all(b"\r\n").unwrap();
        client.flush().unwrap();
        std::thread::sleep(Duration::from_millis(10));
        let rem_len = body_json.len() - 20;
        let part2 = format!("{rem_len:x}\r\n");
        client.write_all(part2.as_bytes()).unwrap();
        client.write_all(&body_json[20..]).unwrap();
        client.write_all(b"\r\n0\r\n\r\n").unwrap();
        client.flush().unwrap();

        let mut full_resp = Vec::new();
        client.read_to_end(&mut full_resp).unwrap();
        let backend_req = backend_handle.join().unwrap();
        proxy_handle.join().unwrap();

        let resp_str = String::from_utf8(full_resp).expect("Proxy corrupted UTF-8 response bytes!");
        assert!(resp_str.contains("Tiếng Việt"));
        assert!(backend_req.windows(5).any(|w| w == b"0\r\n\r\n"));

        // 5d. `GgufBpeTokenizer` whitespace-before-Unicode-word pre-tokenization (`"  é"` -> `[" ", " é"]`)
        //     UTF-8("é") = `[0xC3 ('\u{00C3}'), 0xA9 ('\u{00A9}')]`, `' '` = `'\u{0120}'` (`Ġ`)
        let merges_u = vec![
            "\u{0120} \u{00C3}".to_string(),
            "\u{0120}\u{00C3} \u{00A9}".to_string(),
            "\u{0120} \u{0120}".to_string(),
        ];
        let tok_u = GgufBpeTokenizer::from_parts(
            "gpt2",
            vec![
                "\u{0120}".to_string(),
                "\u{0120}\u{0120}".to_string(),
                "\u{00C3}".to_string(),
                "\u{00A9}".to_string(),
                "\u{0120}\u{00C3}".to_string(),
                "\u{0120}\u{00C3}\u{00A9}".to_string(),
            ],
            &merges_u,
            Vec::new(),
            &[1; 6],
            None,
            None,
            false,
        )
        .unwrap();
        // `"  é"` must split before `" é"` -> `[0 ("Ġ"), 5 ("ĠÃ©")]` rather than `[1 ("ĠĠ"), 2, 3]`!
        let ids_u = tok_u.encode("  é", false);
        assert_eq!(ids_u, vec![0, 5]);
        assert_eq!(tok_u.decode(&ids_u), "  é");

        // 5e. `solve_three_tier_split_with_options` detects trailing `blk.40` MTP layer when `block_count = 40` without `.eh_proj.`
        let mib_u64 = 1024 * 1024u64;
        let mut fake_mtp40 = GgufFile::open(&guard_k.0).unwrap();
        fake_mtp40
            .metadata
            .insert("general.architecture".to_string(), GgufValue::Str("qwen35moe".to_string()));
        fake_mtp40
            .metadata
            .insert("qwen35moe.block_count".to_string(), GgufValue::U64(40));
        fake_mtp40.tensors = vec![
            GgufTensorInfo {
                name: "blk.0.ffn_gate_exps.weight".to_string(),
                dims: vec![1024, 1024],
                ggml_type: GgmlType::Iq2Xxs,
                rel_offset: 0,
                abs_offset: 4096,
                byte_len: 200 * mib_u64,
            },
            GgufTensorInfo {
                name: "blk.40.attn_q.weight".to_string(),
                dims: vec![1024, 1024],
                ggml_type: GgmlType::Q8_0,
                rel_offset: 0,
                abs_offset: 4096,
                byte_len: 50 * mib_u64,
            },
            GgufTensorInfo {
                name: "blk.40.ffn_gate_exps.weight".to_string(),
                dims: vec![1024, 1024],
                ggml_type: GgmlType::Iq2Xxs,
                rel_offset: 0,
                abs_offset: 4096,
                byte_len: 300 * mib_u64,
            },
        ];
        fake_mtp40.file_size = 600 * mib_u64;
        let plan_mtp = solve_three_tier_split_with_options(
            core::slice::from_ref(&fake_mtp40),
            300.0,
            0.0,
            2048.0,
            true,
        );
        assert!(plan_mtp.mtp_head_included);
        assert_eq!(plan_mtp.recommended_ncmoe, 0);
        assert_eq!(
            plan_mtp.mtp_cpu_moe_override.as_deref(),
            Some("^blk\\.40\\..*_exps\\.=CPU")
        );

        // 5f. Multi-shard `generate_greedy_speculative_shards` when `per_layer_token_embd.weight` lives in Shard 2!
        let gs1 = temp_gguf_path("spec_sh1");
        let gs2 = temp_gguf_path("spec_sh2");
        {
            let d = 64usize;
            let v = 32usize;
            let ple_sub = 32usize;
            let mk = |len: usize, seed: usize| -> Vec<f32> {
                (0..len)
                    .map(|i| (((i * 61 + seed * 17 + 5) % 113) as f32 - 56.0) * 0.02)
                    .collect()
            };
            let mut s1 = GgufBuilder::new();
            s1.add_str("general.architecture", "vmem_moe");
            s1.add_u32("vmem_moe.embedding_length", d as u32);
            s1.add_u32("vmem_moe.block_count", 1);
            s1.add_u32("vmem_moe.attention.head_count", 2);
            s1.add_u32("vmem_moe.attention.head_count_kv", 2);
            s1.add_u32("vmem_moe.attention.key_length", 32);
            s1.add_u32("vmem_moe.feed_forward_length", d as u32);
            s1.add_u32("vmem_moe.embedding_length_per_layer", ple_sub as u32);
            s1.add_tensor(
                "token_embd.weight",
                vec![d as u64, v as u64],
                GgmlType::Q8_0,
                encode_q8_0(&mk(v * d, 1)),
            );
            s1.add_tensor(
                "output_norm.weight",
                vec![d as u64],
                GgmlType::F32,
                encode_f32(&vec![1.0f32; d]),
            );
            s1.add_tensor(
                "blk.0.attn_norm.weight",
                vec![d as u64],
                GgmlType::F32,
                encode_f32(&vec![1.0f32; d]),
            );
            for (nm, sd) in [
                ("blk.0.attn_q.weight", 2),
                ("blk.0.attn_k.weight", 3),
                ("blk.0.attn_v.weight", 4),
                ("blk.0.attn_output.weight", 5),
                ("blk.0.ffn_gate.weight", 6),
                ("blk.0.ffn_up.weight", 7),
                ("blk.0.ffn_down.weight", 8),
                ("per_layer_model_proj.weight", 9),
            ] {
                let k_dim = if nm == "per_layer_model_proj.weight" {
                    ple_sub
                } else {
                    d
                };
                s1.add_tensor(
                    nm,
                    vec![k_dim as u64, d as u64],
                    GgmlType::Q8_0,
                    encode_q8_0(&mk(d * k_dim, sd)),
                );
            }
            s1.add_tensor(
                "blk.0.ffn_norm.weight",
                vec![d as u64],
                GgmlType::F32,
                encode_f32(&vec![1.0f32; d]),
            );
            s1.write_to_file(&gs1.0).unwrap();

            let mut s2 = GgufBuilder::new();
            // Put `per_layer_token_embd.weight` (`IQ4_NL`) ONLY in Shard 2!
            let mut ple_raw = Vec::with_capacity(128 * 18);
            for r in 0..128 {
                let row = mk(32, 100 + r);
                ple_raw.extend_from_slice(&encode_iq4_nl(&row));
            }
            s2.add_tensor(
                "per_layer_token_embd.weight",
                vec![32, 128],
                GgmlType::Iq4Nl,
                ple_raw,
            );
            s2.write_to_file(&gs2.0).unwrap();
        }
        let sh_pair = vec![
            GgufFile::open(&gs1.0).unwrap(),
            GgufFile::open(&gs2.0).unwrap(),
        ];
        let mut sh_llm = OpenClMoELlm::load_shards(&sh_pair, gpus.first(), 0).unwrap();
        let p_rep: Vec<u32> = vec![1, 2, 3, 4, 1, 2, 3, 4];
        let g_base = sh_llm.generate_greedy_shards(&sh_pair, &p_rep, 6).unwrap();
        let g_spec = sh_llm
            .generate_greedy_speculative_shards(&sh_pair, &p_rep, 6, 3)
            .unwrap();
        assert_eq!(g_spec.generated_tokens, g_base.generated_tokens);
        assert!(cosine_similarity(&g_spec.last_logits, &g_base.last_logits) > 0.99999);
    }

    #[test]
    fn test_13_sub2bit_native_tq1_0_tq2_0_2bit_zero_transcode_cpu_gpu_and_llm_forward() {
        use hyperram_vram::opencl::{CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
        use hyperram_vram::{cpu_gemv_fp32_reference, GpuContext};

        // 1. Exhaustive 3^5 = 243 trit states through `pack_5trits_split23` + fixed-point base-3 decoder
        assert_eq!(pack_5trits_split23([0, 0, 0, 0, 0]), 0x80);
        const POW3: [u8; 5] = [1, 3, 9, 27, 81];
        for s in 0..243u32 {
            let mut trits = [0i8; 5];
            let mut tmp = s;
            for i in (0..5).rev() {
                trits[i] = ((tmp % 3) as i8) - 1;
                tmp /= 3;
            }
            let b = pack_5trits_split23(trits);
            for (k, &p3) in POW3.iter().enumerate() {
                let q = b.wrapping_mul(p3);
                let decoded = ((((q as u16) * 3) >> 8) as i8) - 1;
                assert_eq!(decoded, trits[k], "Trit mismatch for state {s} at pos {k}");
            }
        }

        // 2. Lossless 256-trit `TQ1_0` and `TQ2_0` block roundtrip
        let mut orig_trits = [0i8; 256];
        for i in 0..256 {
            orig_trits[i] = ((i * 37 + 11) % 3) as i8 - 1;
        }
        let d_bits = f32_to_f16(0.1875);
        let mut raw_tq1 = [0u8; 54];
        pack_256_trits_to_raw_tq1_0(&orig_trits, d_bits, &mut raw_tq1);
        let mut dec_trits = [0i8; 256];
        let dec_d = extract_tq1_0_trits_exact(&raw_tq1, &mut dec_trits);
        assert_eq!(dec_d, d_bits);
        assert_eq!(dec_trits, orig_trits);

        let scale_val = f16_to_f32(d_bits);
        let fp_from_trits: Vec<f32> = orig_trits.iter().map(|&t| (t as f32) * scale_val).collect();
        let raw_tq2 = encode_tq2_0(&fp_from_trits);
        let mut dec_tq2 = [0i8; 256];
        let _ = extract_tq2_0_trits_exact(raw_tq2[..66].try_into().unwrap(), &mut dec_tq2);
        assert_eq!(dec_tq2, orig_trits);

        // 3. Edge shapes (`k = 128, 256, 384`, unaligned `m = 1, 7, 19, 37`, `batch_b = 0, 1, 3`, all-zero)
        let gpus = list_opencl_gpus();
        let mut rng_s2b = 0x2026_5B2B_CAFE_BEEFu64;
        for &(m, k) in &[(1usize, 128usize), (7, 128), (19, 384), (37, 256), (65, 512)] {
            let mut w = vec![0.0f32; m * k];
            for v in &mut w {
                rng_s2b ^= rng_s2b << 13;
                rng_s2b ^= rng_s2b >> 7;
                rng_s2b ^= rng_s2b << 17;
                let u1 = (((rng_s2b & 0xFFFF) as f32) / 32768.0) - 1.0;
                let u2 = ((((rng_s2b >> 16) & 0xFFFF) as f32) / 32768.0) - 1.0;
                *v = (u1 + 0.5 * u2) * 0.25;
            }
            let x: Vec<f32> = (0..k)
                .map(|i| (((i * 41 + 7) % 157) as f32 - 78.0) * 0.02)
                .collect();

            // Exact ternary truth (`{-d, 0, +d}`) for BOTH `k % 256 == 0` (`TQ1_0`) and `k % 256 != 0` (`block_k = 128`)!
            let w_tern_ref = if k % 256 == 0 {
                let raw = encode_tq1_0(&w);
                let mut dec = vec![0.0f32; m * k];
                dequantize_gguf_bytes(GgmlType::Tq1_0, &raw, &mut dec).unwrap();
                dec
            } else {
                let mut dec = vec![0.0f32; m * k];
                for r in 0..m {
                    for blk in 0..(k / 128) {
                        let sl = &w[r * k + blk * 128..r * k + (blk + 1) * 128];
                        let dst = &mut dec[r * k + blk * 128..r * k + (blk + 1) * 128];
                        let sum_abs: f32 = sl.iter().map(|v| v.abs()).sum();
                        let thresh = 0.5 * (sum_abs / 128.0).max(1.0e-30);
                        let mut active_sum = 0.0f32;
                        let mut active_cnt = 0u32;
                        let mut tr = [0i8; 128];
                        for (c, &v) in sl.iter().enumerate() {
                            tr[c] = if v > thresh {
                                active_sum += v;
                                active_cnt += 1;
                                1
                            } else if v < -thresh {
                                active_sum -= v;
                                active_cnt += 1;
                                -1
                            } else {
                                0
                            };
                        }
                        let d_hat = f16_to_f32(f32_to_f16(if active_cnt > 0 {
                            active_sum / (active_cnt as f32)
                        } else {
                            0.0
                        }));
                        for c in 0..128 {
                            dst[c] = (tr[c] as f32) * d_hat;
                        }
                    }
                }
                dec
            };

            for kind in [Sub2BitKind::Ternary1p58, Sub2BitKind::Crumb2Bit] {
                let src_w = if kind == Sub2BitKind::Ternary1p58 {
                    &w_tern_ref
                } else {
                    &w
                };
                let y_truth = cpu_gemv_fp32_reference(src_w, &x, m, k);
                let min_cos = if kind == Sub2BitKind::Ternary1p58 {
                    0.999
                } else {
                    0.92
                };

                let cpu_mat = CpuSub2BitMatrix::quantize_f32(src_w, m, k, kind);
                let mut y_cpu = vec![0.0f32; m];
                cpu_gemv_sub2bit_avx2(&cpu_mat, &x, &mut y_cpu);
                if m == 1 {
                    if kind == Sub2BitKind::Ternary1p58 {
                        assert!(
                            (y_cpu[0] - y_truth[0]).abs() < 0.05,
                            "CPU Sub2Bit Ternary1p58 (1x{k}) scalar error too high: {} vs {}",
                            y_cpu[0],
                            y_truth[0]
                        );
                    } else {
                        // On a single scalar output (`m = 1`), 2-bit quantization noise has 1-sigma ~ 0.73;
                        // verify exact single-row tail bounds & finite fidelity (`< 2.0` = < 3 sigma) + exact GPU parity below!
                        assert!(
                            y_cpu[0].is_finite() && (y_cpu[0] - y_truth[0]).abs() < 1.5,
                            "CPU Sub2Bit Crumb2Bit (1x{k}) scalar error too high: {} vs {}",
                            y_cpu[0],
                            y_truth[0]
                        );
                    }
                } else {
                    assert!(
                        cosine_similarity(&y_cpu, &y_truth) > min_cos,
                        "CPU Sub2Bit {kind:?} ({m}x{k}) cosine too low: {}",
                        cosine_similarity(&y_cpu, &y_truth)
                    );
                }

                // Batch = 0 (empty no-op) & Batch = 3
                cpu_gemm_sub2bit_batch_avx2(&cpu_mat, &[], 0, &mut []);
                let mut x_b3 = Vec::with_capacity(3 * k);
                for b in 0..3 {
                    for &xv in &x {
                        x_b3.push(xv * (0.5 + 0.4 * (b as f32)));
                    }
                }
                let mut y_b3 = vec![0.0f32; 3 * m];
                cpu_gemm_sub2bit_batch_avx2(&cpu_mat, &x_b3, 3, &mut y_b3);
                for b in 0..3 {
                    let mut y_single = vec![0.0f32; m];
                    cpu_gemv_sub2bit_avx2(&cpu_mat, &x_b3[b * k..(b + 1) * k], &mut y_single);
                    assert!(max_abs_error(&y_b3[b * m..(b + 1) * m], &y_single) < 1e-4);
                }

                // All-zero weight & activation check (no NaN / Inf)
                let zero_cpu = CpuSub2BitMatrix::quantize_f32(&vec![0.0f32; m * k], m, k, kind);
                let mut y_z = vec![1.0f32; m];
                cpu_gemv_sub2bit_avx2(&zero_cpu, &x, &mut y_z);
                assert!(y_z.iter().all(|&v| v == 0.0));

                // GPU OpenCL parity across all live GPUs (`Radeon 520` + `Intel UHD 620`)
                let gpu_host = CoalescedSub2BitTensor::quantize_f32(src_w, m, k, kind);
                for g in &gpus {
                    let ctx = GpuContext::new_profiled(g).unwrap();
                    let vram_w = VramSub2BitWeights::upload(&ctx, &gpu_host).unwrap();
                    let mut exec = GpuSub2BitExecutor::new(&ctx, k, m).unwrap();
                    let d_x = ctx.upload_slice(CL_MEM_READ_ONLY, &x).unwrap();
                    let d_y = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, m).unwrap();
                    let _ = exec.run_profiled(&ctx, &vram_w, &d_x, &d_y).unwrap();
                    let mut y_gpu = vec![0.0f32; m];
                    ctx.read_buffer(&d_y, &mut y_gpu).unwrap();
                    if m == 1 {
                        assert!(
                            (y_gpu[0] - y_cpu[0]).abs() < 0.03,
                            "GPU `{}` Sub2Bit {kind:?} (1x{k}) CPU-vs-GPU scalar mismatch: {} vs {}",
                            g.device_name,
                            y_gpu[0],
                            y_cpu[0]
                        );
                    } else {
                        assert!(
                            cosine_similarity(&y_gpu, &y_truth) > min_cos,
                            "GPU `{}` Sub2Bit {kind:?} ({m}x{k}) cosine too low: {}",
                            g.device_name,
                            cosine_similarity(&y_gpu, &y_truth)
                        );
                    }

                    // Batched GPU dispatch (`batch_b = 0` & `batch_b = 3`) on fast queue
                    let fctx = GpuContext::new_fast(g).unwrap();
                    let fvram_w = VramSub2BitWeights::upload(&fctx, &gpu_host).unwrap();
                    let mut fexec = GpuSub2BitExecutor::new(&fctx, k, m).unwrap();
                    let fd_xb3 = fctx.upload_slice(CL_MEM_READ_ONLY, &x_b3).unwrap();
                    let fd_yb3 = fctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, 3 * m).unwrap();
                    fexec.enqueue_batch_fast(&fctx, &fvram_w, &fd_xb3, 0, &fd_yb3).unwrap();
                    fexec.ensure_capacity(&fctx, 3, m, k, fvram_w.blocks_per_row).unwrap();
                    fexec.enqueue_batch_fast(&fctx, &fvram_w, &fd_xb3, 3, &fd_yb3).unwrap();
                    fctx.finish().unwrap();
                    let mut y_gb3 = vec![0.0f32; 3 * m];
                    fctx.read_buffer(&fd_yb3, &mut y_gb3).unwrap();
                    assert!(cosine_similarity(&y_gb3, &y_b3) > 0.995);
                }
            }
        }

        // 4. `concat_rows` lossless row concatenation
        let w_a: Vec<f32> = (0..(5 * 256)).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let w_b: Vec<f32> = (0..(11 * 256)).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();
        let mut w_ab = w_a.clone();
        w_ab.extend_from_slice(&w_b);
        let ca = CoalescedSub2BitTensor::quantize_f32(&w_a, 5, 256, Sub2BitKind::Crumb2Bit);
        let cb = CoalescedSub2BitTensor::quantize_f32(&w_b, 11, 256, Sub2BitKind::Crumb2Bit);
        let cab = CoalescedSub2BitTensor::concat_rows(&[&ca, &cb]).unwrap();
        let cab_ref = CoalescedSub2BitTensor::quantize_f32(&w_ab, 16, 256, Sub2BitKind::Crumb2Bit);
        assert_eq!(cab.packed_words, cab_ref.packed_words);
        assert_eq!(cab.params_f16x2, cab_ref.params_f16x2);

        // 5. End-to-End Native `TQ1_0` GGUF MoE LLM Loading (`< 2.1 bpw` Zero-Transcode!) + Forward Parity
        let g_tq1 = temp_gguf_path("native_tq1_0_llm");
        {
            let d = 256usize;
            let v = 256usize;
            let n_exp = 2usize;
            let mut rng = 0x2026_1213_CAFE_1580u64;
            let mut mk = |len: usize, sc: f32| -> Vec<f32> {
                (0..len)
                    .map(|_| {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        (((rng & 0xFFFF) as f32) / 32768.0 - 1.0) * sc
                    })
                    .collect()
            };
            let mut b = GgufBuilder::new();
            b.add_str("general.architecture", "vmem_moe");
            b.add_u32("vmem_moe.embedding_length", d as u32);
            b.add_u32("vmem_moe.block_count", 1);
            b.add_u32("vmem_moe.attention.head_count", 4);
            b.add_u32("vmem_moe.attention.head_count_kv", 4);
            b.add_u32("vmem_moe.attention.key_length", 64);
            b.add_u32("vmem_moe.feed_forward_length", d as u32);
            b.add_u32("vmem_moe.expert_count", n_exp as u32);
            b.add_u32("vmem_moe.expert_used_count", 2);
            b.add_tensor("token_embd.weight", vec![d as u64, v as u64], GgmlType::Tq1_0, encode_tq1_0(&mk(v * d, 0.25)));
            b.add_tensor("output.weight", vec![d as u64, v as u64], GgmlType::Tq1_0, encode_tq1_0(&mk(v * d, 0.08)));
            b.add_tensor("output_norm.weight", vec![d as u64], GgmlType::F32, encode_f32(&vec![1.0f32; d]));
            b.add_tensor("blk.0.attn_norm.weight", vec![d as u64], GgmlType::F32, encode_f32(&vec![1.0f32; d]));
            b.add_tensor("blk.0.ffn_norm.weight", vec![d as u64], GgmlType::F32, encode_f32(&vec![1.0f32; d]));
            for nm in [
                "blk.0.attn_q.weight",
                "blk.0.attn_k.weight",
                "blk.0.attn_v.weight",
                "blk.0.attn_output.weight",
            ] {
                b.add_tensor(nm, vec![d as u64, d as u64], GgmlType::Tq1_0, encode_tq1_0(&mk(d * d, 0.08)));
            }
            b.add_tensor("blk.0.ffn_gate_inp.weight", vec![d as u64, n_exp as u64], GgmlType::F32, encode_f32(&mk(n_exp * d, 0.12)));
            for nm in [
                "blk.0.ffn_gate_exps.weight",
                "blk.0.ffn_up_exps.weight",
                "blk.0.ffn_down_exps.weight",
            ] {
                b.add_tensor(nm, vec![d as u64, d as u64, n_exp as u64], GgmlType::Tq1_0, encode_tq1_0(&mk(n_exp * d * d, 0.08)));
            }
            b.write_to_file(&g_tq1.0).unwrap();
        }
        let tq1_gguf = GgufFile::open(&g_tq1.0).unwrap();
        let mut ref_llm = CpuFp32ReferenceLlm::load(&tq1_gguf).unwrap();
        let ref_rep = ref_llm.forward_sequence(&tq1_gguf, &[3, 9, 15, 27]).unwrap();

        // CPU Sub-2-Bit LLM (`gpu = None` keeps all 11 256x256 linear + MoE matrices in raw 54 B/256w `CpuSub2Bit`!)
        let mut cpu_llm = OpenClMoELlm::load(&tq1_gguf, None, 1).unwrap();
        let (cpu_vram_b, cpu_moe_bytes) = cpu_llm.memory_footprint_bytes();
        assert_eq!(cpu_vram_b, 0);
        // Exact byte-for-byte proof: 11 matrices * (256 * 256 / 256 blocks) * 54 B/block = 152,064 B (vs 411,136 B in INT4 = 2.70x smaller!)
        assert_eq!(
            cpu_moe_bytes,
            11 * 256 * 54,
            "Expected exact 152,064 B raw 1.6875-bpw TQ1_0 footprint across all 11 matrices, got {} B",
            cpu_moe_bytes
        );
        let cpu_rep = cpu_llm.generate_greedy(&tq1_gguf, &[3, 9, 15, 27], 2).unwrap();
        assert_eq!(cpu_rep.generated_tokens.len(), 2);
        let cpu_rep0 = cpu_llm.generate_greedy(&tq1_gguf, &[3, 9, 15, 27], 0).unwrap();
        assert!(
            cosine_similarity(&cpu_rep0.last_logits, &ref_rep) > 0.990,
            "CPU TQ1_0 LLM cosine too low: {}",
            cosine_similarity(&cpu_rep0.last_logits, &ref_rep)
        );

        for g0 in &gpus {
            // Heterogeneous GPU (`VramSub2Bit` attention + LM head) + CPU (`CpuSub2Bit` MoE experts, `ncmoe = 1`)
            let mut gpu_llm = OpenClMoELlm::load(&tq1_gguf, Some(g0), 1).unwrap();
            let (vram_b, cram_b) = gpu_llm.memory_footprint_bytes();
            // 5 non-MoE 256x256 matrices in VramSub2Bit (~69 KiB + 3 KiB norms = ~72 KiB << ~190 KiB INT4!)
            // + 6 MoE expert 256x256 matrices in raw CpuSub2Bit = 6 * 256 * 54 = 82,944 B exact!
            assert!(
                vram_b < 90 * 1024,
                "Expected native VramSub2Bit footprint (<90 KiB) on `{}`, got {} B",
                g0.device_name,
                vram_b
            );
            assert_eq!(
                cram_b,
                6 * 256 * 54,
                "Expected exact 82,944 B raw TQ1_0 CPU MoE footprint, got {} B",
                cram_b
            );
            let gpu_rep0 = gpu_llm.generate_greedy(&tq1_gguf, &[3, 9, 15, 27], 0).unwrap();
            assert!(
                cosine_similarity(&gpu_rep0.last_logits, &ref_rep) > 0.990,
                "GPU `{}` TQ1_0 LLM cosine too low: {}",
                g0.device_name,
                cosine_similarity(&gpu_rep0.last_logits, &ref_rep)
            );
            assert!(
                cosine_similarity(&gpu_rep0.last_logits, &cpu_rep0.last_logits) > 0.998,
                "GPU `{}` vs CPU TQ1_0 LLM parity too low: {}",
                g0.device_name,
                cosine_similarity(&gpu_rep0.last_logits, &cpu_rep0.last_logits)
            );

            // 100% All-GPU (`ncmoe = 0`) Native Zero-Transcode `GpuSub2BitSlab` (`2` cl_mem handles, `0` INT4 expansion!)
            let mut gpu_all_llm = OpenClMoELlm::load(&tq1_gguf, Some(g0), 0).unwrap();
            let (vram_all, cram_all) = gpu_all_llm.memory_footprint_bytes();
            assert_eq!(cram_all, 0);
            assert_eq!(gpu_all_llm.gpu_expert_cl_mem_count(), 2);
            assert_eq!(
                vram_all,
                11 * 256 * 54,
                "Expected exact 152,064 B all-VRAM Sub2Bit footprint (`ncmoe = 0`) on `{}`, got {} B",
                g0.device_name,
                vram_all
            );
            let gpu_all_rep0 = gpu_all_llm
                .generate_greedy(&tq1_gguf, &[3, 9, 15, 27], 0)
                .unwrap();
            assert!(
                cosine_similarity(&gpu_all_rep0.last_logits, &ref_rep) > 0.990,
                "All-GPU (`ncmoe = 0`) `{}` TQ1_0 LLM cosine too low: {}",
                g0.device_name,
                cosine_similarity(&gpu_all_rep0.last_logits, &ref_rep)
            );
            assert!(
                cosine_similarity(&gpu_all_rep0.last_logits, &cpu_rep0.last_logits) > 0.998,
                "All-GPU (`ncmoe = 0`) `{}` vs CPU TQ1_0 parity too low: {}",
                g0.device_name,
                cosine_similarity(&gpu_all_rep0.last_logits, &cpu_rep0.last_logits)
            );
        }

        // 6. Verify `stream_gguf_to_cpu_tmac_matrix`, `concat_tmac_matrices` (aligned & unaligned), and `CpuTmacSub2Bit`
        let q_info = tq1_gguf.tensor("blk.0.attn_q.weight").unwrap();
        let k_info = tq1_gguf.tensor("blk.0.attn_k.weight").unwrap();
        let tmac_q = stream_gguf_to_cpu_tmac_matrix(&tq1_gguf, q_info, 0).unwrap();
        let tmac_k = stream_gguf_to_cpu_tmac_matrix(&tq1_gguf, k_info, 0).unwrap();
        let tmac_qk = concat_tmac_matrices(&[&tmac_q, &tmac_k]).unwrap();
        assert_eq!(tmac_qk.m, 512);
        let lin_tmac = TieredLinearInt4::CpuTmacSub2Bit { tmac: tmac_q };
        let x_tmac: Vec<f32> = (0..256).map(|i| ((i % 29) as f32 - 14.0) * 0.03).collect();
        let mut y_tmac = vec![0.0f32; 256];
        lin_tmac.forward(None, &x_tmac, &mut y_tmac).unwrap();
        let mut y_tmac_b2 = vec![0.0f32; 512];
        let mut x_tmac_b2 = x_tmac.clone();
        x_tmac_b2.extend_from_slice(&x_tmac);
        lin_tmac
            .forward_batch(None, &x_tmac_b2, 2, &mut y_tmac_b2)
            .unwrap();
        assert!(max_abs_error(&y_tmac, &y_tmac_b2[..256]) < 1e-5);
        // Unaligned 64-row `concat_tmac_matrices` (17 + 19 = 36 rows)
        let u1 = hyperram_vram::TmacBitSliceMatrix::quantize(
            &vec![0.25f32; 17 * 128],
            17,
            128,
            hyperram_vram::TmacBitWidth::Ternary1p58,
        );
        let u2 = hyperram_vram::TmacBitSliceMatrix::quantize(
            &vec![-0.25f32; 19 * 128],
            19,
            128,
            hyperram_vram::TmacBitWidth::Ternary1p58,
        );
        let u12 = concat_tmac_matrices(&[&u1, &u2]).unwrap();
        assert_eq!(u12.m, 36);
    }

    #[test]
    fn test_14_radix_cow_3tier_prefix_kv_exact_greedy_cow_isolation_and_fls_leaftl_spill() {
        // 1. Geometry boundary validation
        assert!(KvBlockGeometry::new(2, 4, 64, 0).is_err());
        assert!(KvBlockGeometry::new(2, 4, 64, 12).is_err());
        assert!(KvBlockGeometry::new(2, 4, 64, 18).is_err());
        assert!(KvBlockGeometry::new(2, 4, 64, 260).is_err());
        assert!(KvBlockGeometry::new(0, 4, 64, 16).is_err());
        assert!(KvBlockGeometry::new(2, 0, 64, 16).is_err());
        assert!(KvBlockGeometry::new(2, 4, 0, 16).is_err());
        assert!(KvBlockGeometry::new(2, 4, 48, 16).is_err());
        let g16 = KvBlockGeometry::new(2, 4, 64, 16).unwrap();
        assert!(g16.pages_per_block >= 1);

        // 2. End-to-end exact greedy token identity across CPU and all live OpenCL GPUs
        let gguf_guard = temp_gguf_path("radix_cow_kv");
        synthesize_demo_moe_engram_gguf(&gguf_guard.0, 128, 2, 2, 1024).unwrap();
        let gguf = GgufFile::open(&gguf_guard.0).unwrap();
        let gpus = list_opencl_gpus();

        let mut targets: Vec<Option<&hyperram_vram::GpuInfo>> = gpus.iter().map(Some).collect();
        targets.push(None);

        let shared32: Vec<u32> = (0..32u32).map(|i| (i * 7 + 3) % 59 + 2).collect();
        let p_short = vec![5u32, 11, 17, 23, 29]; // < block_tokens (16)
        let mut p_rem1 = shared32.clone();
        p_rem1.push(41); // len = 33 -> rem == 1 (`matched_nodes.pop()` guard!)
        let mut p_rem7 = shared32.clone();
        p_rem7.extend_from_slice(&[13, 19, 23, 31, 37, 43, 47]); // len = 39 -> rem == 7
        let mut p_branch_b = shared32[..16].to_vec();
        p_branch_b.extend((0..20u32).map(|i| (i * 11 + 9) % 53 + 3)); // shares block 0, diverges at block 1

        for dev in targets {
            let mut llm = OpenClMoELlm::load(&gguf, dev, 0).unwrap();
            // Use `max_vram_blocks = 2` on GPU to actively exercise Tier-1 VRAM LRU -> Tier-2 RAM promotion!
            let mut cache = llm
                .new_radix_cow_kv_cache(16, if dev.is_some() { 2 } else { 0 })
                .unwrap();

            // Empty spill before any blocks exist must return clean noop report
            let fls_guard = TempFileGuard(std::env::temp_dir().join(format!(
                "vmem_test14_radix_{}_{}.fls",
                std::process::id(),
                if dev.is_some() { "gpu" } else { "cpu" }
            )));
            let empty_spill = cache.spill_cold_pages_to_flashstream(&fls_guard.0, 4).unwrap();
            assert_eq!(empty_spill.evicted_pages, 0);

            for prompt in [&p_short, &shared32, &shared32, &p_rem1, &p_rem7, &p_branch_b] {
                let base = llm.generate_greedy(&gguf, prompt, 5).unwrap();
                let cached = llm
                    .generate_greedy_with_radix_cache(&mut cache, &gguf, prompt, 5)
                    .unwrap();
                assert_eq!(
                    cached.generated_tokens, base.generated_tokens,
                    "Radix-CoW greedy mismatch on `{}` for prompt len {}",
                    llm.device_label,
                    prompt.len()
                );
            }

            // 3. 8-Agent Exact-CoW Forking + Copy-on-Write Mutation Isolation
            let mut sessions = Vec::new();
            for aid in 0..8 {
                sessions.push(
                    cache
                        .fork_agent_session(&format!("agent-{aid}"), &shared32)
                        .unwrap(),
                );
            }
            assert!(cache.pool_stats().capacity_multiplier > 4.5);
            let p0_agent0 = sessions[0].block_page_ids[0][0];
            let p0_agent1 = sessions[1].block_page_ids[0][0];
            assert!(cache.is_page_cow_shared(p0_agent0));
            let orig_bytes = cache.peek_pool_page(p0_agent1).unwrap();

            let mutated_bytes = [0xA5u8; 4096];
            cache
                .mutate_forked_session_page(sessions[0].session_id, 0, 0, &mutated_bytes)
                .unwrap();
            assert_eq!(cache.peek_pool_page(p0_agent0).unwrap(), mutated_bytes);
            assert_eq!(
                cache.peek_pool_page(p0_agent1).unwrap(),
                orig_bytes,
                "CoW write to agent-0 must NOT corrupt sibling agent-1!"
            );

            // 4. Multi-wave Tier-3 FlashStream `.fls` LeaFTL Spill (`0` Host-RAM shadow bloat!) & Cold Restore (`WAF = 1.000`)
            let sp1 = cache.spill_cold_pages_to_flashstream(&fls_guard.0, 2).unwrap();
            assert!(sp1.evicted_pages > 0);
            assert_eq!(sp1.write_amplification_factor, 1.0);
            assert_eq!(cache.fls_shadow_ram_bytes(), 0);
            let total_pgs = cache.pool_stats().logical_pages;
            let sp2 = cache
                .spill_cold_pages_to_flashstream(&fls_guard.0, total_pgs)
                .unwrap();
            assert!(sp2.total_fls_chunks >= sp1.evicted_pages);
            assert_eq!(cache.fls_shadow_ram_bytes(), 0);

            // Cold-spilled forked session read + mutation while cold must NOT resurrect stale pre-mutation bytes!
            assert!(cache.peek_pool_page(p0_agent1).is_none());
            assert_eq!(
                cache
                    .read_forked_session_page(sessions[1].session_id, 0, 0)
                    .unwrap(),
                orig_bytes
            );
            assert!(cache.peek_pool_page(p0_agent0).is_none());
            let post_spill_mut = [0x5Au8; 4096];
            cache
                .mutate_forked_session_page(sessions[0].session_id, 0, 0, &post_spill_mut)
                .unwrap();
            // Evict everything again (compacting `.fls`) and verify `p0_agent0` restores `post_spill_mut`, NOT stale `0xA5`!
            let total_pgs2 = cache.pool_stats().logical_pages;
            let _ = cache
                .spill_cold_pages_to_flashstream(&fls_guard.0, total_pgs2)
                .unwrap();
            assert!(cache.peek_pool_page(p0_agent0).is_none());
            assert_eq!(
                cache
                    .read_forked_session_page(sessions[0].session_id, 0, 0)
                    .unwrap(),
                post_spill_mut,
                "Compacted .fls resurrected stale pre-mutation bytes for forked CoW session!"
            );

            let base_after = llm.generate_greedy(&gguf, &p_rem7, 5).unwrap();
            let restored = llm
                .generate_greedy_with_radix_cache(&mut cache, &gguf, &p_rem7, 5)
                .unwrap();
            assert_eq!(restored.generated_tokens, base_after.generated_tokens);
            assert!(cache.stats.tier3_fls_block_restores > 0);
        }

        // 5. Multi-Superblock (`> 2 MiB`, `>= 2` 2 MiB FDP superblocks) `.fls` Compaction + CoW Overlap Stress
        {
            let big_geom = KvBlockGeometry::new(4, 4, 64, 64).unwrap(); // 18 pages (72 KiB) per block
            let mut big_cache = RadixCowKvCache::new(big_geom, 0);
            let big_fls = TempFileGuard(
                std::env::temp_dir().join(format!("vmem_test14_big2m_{}.fls", std::process::id())),
            );
            let mut words = vec![0u32; big_geom.total_block_words];
            for blk_i in 0..32u32 {
                let toks: Vec<u32> = (0..64u32).map(|t| blk_i * 100 + t + 1).collect();
                for (wi, w) in words.iter_mut().enumerate() {
                    *w = blk_i
                        .wrapping_mul(0x9E37_79B9)
                        .wrapping_add((wi as u32).wrapping_mul(0x85EB_CA6B));
                }
                let nid = big_cache.get_or_create_child_node(0, &toks);
                big_cache.commit_node_payload(nid, &words, None, None);
            }
            let first_toks: Vec<u32> = (0..64u32).map(|t| t + 1).collect();
            let fork_a = big_cache.fork_agent_session("fork-a", &first_toks).unwrap();
            let fork_b = big_cache.fork_agent_session("fork-b", &first_toks).unwrap();
            let orig_b0 = big_cache.read_forked_session_page(fork_b.session_id, 0, 0).unwrap();

            // Wave 1: spill 300 pages, Wave 2: spill remaining (> 576 total 4 KiB pages > 2.25 MiB -> >= 2 superblocks!)
            let w1 = big_cache.spill_cold_pages_to_flashstream(&big_fls.0, 300).unwrap();
            assert_eq!(w1.evicted_pages, 300);
            let mut mod_a0 = [0x3Cu8; 4096];
            mod_a0[0] = 0xFE;
            big_cache
                .mutate_forked_session_page(fork_a.session_id, 0, 0, &mod_a0)
                .unwrap();
            let w2 = big_cache.spill_cold_pages_to_flashstream(&big_fls.0, 1000).unwrap();
            assert!(
                w2.superblocks_written >= 2 && w2.container_bytes > 2 * 1024 * 1024,
                "Expected multi-superblock (>2 MiB) .fls container, got {} superblocks ({} B)",
                w2.superblocks_written,
                w2.container_bytes
            );
            assert_eq!(big_cache.fls_shadow_ram_bytes(), 0);
            assert_eq!(
                big_cache.read_forked_session_page(fork_a.session_id, 0, 0).unwrap(),
                mod_a0
            );
            assert_eq!(
                big_cache.read_forked_session_page(fork_b.session_id, 0, 0).unwrap(),
                orig_b0
            );
        }
    }

    #[test]
    fn test_15_matrix_absorbed_mla_and_gated_deltanet_o1_state_cpu_gpu_parity() {
        use hyperram_vram::GpuContext;

        // 1. Config boundary checks
        assert!(MlaConfig { d_model: 0, n_heads: 4, d_nope: 64, d_rope: 0, d_v: 64, d_kv_latent: 64 }.validate().is_err());
        assert!(MlaConfig { d_model: 128, n_heads: 4, d_nope: 64, d_rope: 16, d_v: 64, d_kv_latent: 64 }.validate().is_err());
        assert!(MlaConfig { d_model: 128, n_heads: 4, d_nope: 64, d_rope: 64, d_v: 64, d_kv_latent: 544 }.validate().is_err());
        assert!(GatedDeltaNetConfig { num_heads: 0, d_k: 64, d_v: 64 }.validate().is_err());
        assert!(GatedDeltaNetConfig { num_heads: 4, d_k: 62, d_v: 64 }.validate().is_err());
        assert!(GatedDeltaNetConfig { num_heads: 4, d_k: 300, d_v: 64 }.validate().is_err());

        let gpus = list_opencl_gpus();
        let mk = |n: usize, sd: usize, sc: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((((i * 83 + sd * 31 + 13) % 211) as f32 - 105.0) / 105.0) * sc)
                .collect()
        };

        // 2. Exact algebraic identity (`mla_unabsorbed_fp32_reference == cpu_mla_absorbed_fp32`)
        //    AND CPU/GPU quantized MLA parity across BOTH `d_total = 256` (`d_c=192, d_rope=64`)
        //    AND `d_total = 576` (`d_c=512, d_rope=64` DeepSeek-V3 max boundary!) + unaligned `n_heads = 5`, `seq_len = 0, 1, 17, 131`!
        for &(nh, dc, dr, seq_len) in &[
            (5usize, 192usize, 64usize, 131usize),
            (8usize, 256usize, 64usize, 513usize),
            (4usize, 512usize, 64usize, 17usize),
        ] {
            let cfg = MlaConfig {
                d_model: 128,
                n_heads: nh,
                d_nope: 64,
                d_rope: dr,
                d_v: 64,
                d_kv_latent: dc,
            };
            let q_nope = mk(nh * 64, 1, 0.25);
            let q_rope = mk(nh * dr, 2, 0.25);
            let c_kv = mk(seq_len * dc, 3, 0.25);
            let k_rope = mk(seq_len * dr, 4, 0.25);
            let w_uk = mk(nh * 64 * dc, 5, 0.08);
            let w_uv = mk(nh * 64 * dc, 6, 0.08);
            let w_o = mk(128 * nh * 64, 7, 0.06);

            let ref_out = mla_unabsorbed_fp32_reference(
                &cfg, &q_nope, &q_rope, &c_kv, &k_rope, &w_uk, &w_uv, &w_o, seq_len,
            );
            let proj = AbsorbedMlaProjections::absorb(cfg, &w_uk, &w_uv, &w_o).unwrap();
            let abs_out = cpu_mla_absorbed_fp32(&proj, &q_nope, &q_rope, &c_kv, &k_rope, seq_len);
            let max_mag = ref_out
                .iter()
                .map(|v| v.abs())
                .fold(1.0f32, f32::max);
            let rel_err = max_abs_error(&ref_out, &abs_out) / max_mag;
            assert!(
                rel_err < 1e-5 && cosine_similarity(&ref_out, &abs_out) > 0.9999999,
                "Absorbed MLA algebraic identity relative error too high: {rel_err}"
            );

            let q_abs = proj.absorb_queries(&q_nope, &q_rope);

            // Empty `seq_len == 0` check on CPU & GPU
            let empty_cache =
                QuantizedMlaLatentCache::quantize(&[], Some(&[]), 0, dc, dr, MlaLatentQuant::Int4);
            let mut u_zero = vec![1.0f32; nh * dc];
            cpu_mla_absorbed_quantized_flash(&cfg, &q_abs, &empty_cache, &mut u_zero);
            assert!(u_zero.iter().all(|&v| v == 0.0));

            for quant in [MlaLatentQuant::Int4, MlaLatentQuant::Crumb2Bit] {
                let q_cache =
                    QuantizedMlaLatentCache::quantize(&c_kv, Some(&k_rope), seq_len, dc, dr, quant);
                let mut u_cpu = vec![0.0f32; nh * dc];
                cpu_mla_absorbed_quantized_flash(&cfg, &q_abs, &q_cache, &mut u_cpu);
                let y_cpu = proj.project_absorbed_output(&u_cpu);
                let min_c = if quant == MlaLatentQuant::Int4 { 0.995 } else { 0.94 };
                assert!(cosine_similarity(&y_cpu, &ref_out) > min_c);

                for g in &gpus {
                    let ctx = GpuContext::new_profiled(g).unwrap();
                    let exec = GpuMlaExecutor::new(&ctx).unwrap();
                    let (uz, _, bz) = exec.run_profiled(&ctx, &cfg, &q_abs, &empty_cache, 1).unwrap();
                    assert_eq!(bz, 0);
                    assert!(uz.iter().all(|&v| v == 0.0));

                    let (u_gpu, _, _) = exec.run_profiled(&ctx, &cfg, &q_abs, &q_cache, 1).unwrap();
                    assert!(
                        cosine_similarity(&u_gpu, &u_cpu) > 0.9999,
                        "GPU `{}` MLA {:?} (dt={}) mismatch vs CPU: {}",
                        g.device_name,
                        quant,
                        dc + dr,
                        cosine_similarity(&u_gpu, &u_cpu)
                    );
                }
            }
        }

        // 3. `Gated-DeltaNet` O(1)-VRAM Stateful Multi-Chunk Continuation (`d_k = 64, 128, 96`)
        for &dk in &[64usize, 128, 96] {
            let cfg = GatedDeltaNetConfig {
                num_heads: 4,
                d_k: dk,
                d_v: 48,
            };
            let t_total = 11usize;
            let t_split = 5usize;
            let init_st = mk(4 * 48 * dk, 10, 0.005);
            let q_seq = mk(t_total * 4 * dk, 11, 0.01);
            let mut k_seq = mk(t_total * 4 * dk, 12, 0.01);
            for sl in k_seq.chunks_exact_mut(dk) {
                let nrm = sl.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                for v in sl {
                    *v /= nrm;
                }
            }
            let v_seq = mk(t_total * 4 * 48, 13, 0.01);
            let a_seq = vec![0.93f32; t_total * 4];
            let b_seq = vec![0.28f32; t_total * 4];

            let mut st_ref = init_st.clone();
            let o_ref = cpu_gated_deltanet_explicit_matrix_reference(
                &cfg, &mut st_ref, &q_seq, &k_seq, &v_seq, &a_seq, &b_seq, t_total,
            );

            // 2-chunk stateful continuation on CPU AVX2
            let mut st_cpu = init_st.clone();
            let mut o_cpu = vec![0.0f32; t_total * 4 * 48];
            cpu_gated_deltanet_chunk_avx2(&cfg, &mut st_cpu, &[], &[], &[], &[], &[], 0, &mut []);
            cpu_gated_deltanet_chunk_avx2(
                &cfg,
                &mut st_cpu,
                &q_seq[..t_split * 4 * dk],
                &k_seq[..t_split * 4 * dk],
                &v_seq[..t_split * 4 * 48],
                &a_seq[..t_split * 4],
                &b_seq[..t_split * 4],
                t_split,
                &mut o_cpu[..t_split * 4 * 48],
            );
            cpu_gated_deltanet_chunk_avx2(
                &cfg,
                &mut st_cpu,
                &q_seq[t_split * 4 * dk..],
                &k_seq[t_split * 4 * dk..],
                &v_seq[t_split * 4 * 48..],
                &a_seq[t_split * 4..],
                &b_seq[t_split * 4..],
                t_total - t_split,
                &mut o_cpu[t_split * 4 * 48..],
            );
            assert!(max_abs_error(&o_cpu, &o_ref) < 1e-4);
            assert!(max_abs_error(&st_cpu, &st_ref) < 1e-4);

            for g in &gpus {
                let ctx = GpuContext::new_profiled(g).unwrap();
                let eng = GpuGatedDeltaNetEngine::new(&ctx, cfg, Some(&init_st)).unwrap();
                let vram0 = eng.state_vram_bytes();
                let (o_empty, _) = eng.run_chunk_profiled(&ctx, &[], &[], &[], &[], &[], 0).unwrap();
                assert!(o_empty.is_empty());
                let (o_g1, _) = eng
                    .run_chunk_profiled(
                        &ctx,
                        &q_seq[..t_split * 4 * dk],
                        &k_seq[..t_split * 4 * dk],
                        &v_seq[..t_split * 4 * 48],
                        &a_seq[..t_split * 4],
                        &b_seq[..t_split * 4],
                        t_split,
                    )
                    .unwrap();
                let (o_g2, _) = eng
                    .run_chunk_profiled(
                        &ctx,
                        &q_seq[t_split * 4 * dk..],
                        &k_seq[t_split * 4 * dk..],
                        &v_seq[t_split * 4 * 48..],
                        &a_seq[t_split * 4..],
                        &b_seq[t_split * 4..],
                        t_total - t_split,
                    )
                    .unwrap();
                assert_eq!(eng.state_vram_bytes(), vram0);
                let mut o_gpu = o_g1;
                o_gpu.extend_from_slice(&o_g2);
                let st_gpu = eng.read_state(&ctx).unwrap();
                assert!(max_abs_error(&o_gpu, &o_ref) < 1e-4);
                assert!(max_abs_error(&st_gpu, &st_ref) < 1e-4);
            }
        }
    }

    #[test]
    fn test_16_cats_dynamic_swiglu_sparsity_cpu_gpu_parity_and_boundaries() {
        use hyperram_vram::opencl::{CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
        use hyperram_vram::GpuContext;

        // 1. Threshold calibration edge cases (verifying `calibrate_cats_threshold` applies `SiLU` once to pre-activations!)
        assert_eq!(calibrate_cats_threshold(&[], 0.7), 0.0);
        assert_eq!(calibrate_cats_threshold(&[1.0, -2.0, 3.0], 0.0), 0.0);
        // Pre-activations `[-2.0, -0.5, 0.0, 1.0]` -> sorted `|SiLU(g)| = [0.0, 0.188770, 0.238406, 0.731059]`, idx 2 = `|SiLU(-2.0)|`
        let tau_small = calibrate_cats_threshold(&[-2.0, -0.5, 0.0, 1.0], 0.50);
        assert!(
            (tau_small - 0.23840584).abs() < 1e-4,
            "Expected |SiLU(-2.0)| ~= 0.238406, got {tau_small}"
        );
        let samples: Vec<f32> = (1..=100).map(|v| v as f32).collect();
        let tau70 = calibrate_cats_threshold(&samples, 0.70);
        assert!((70.0..=71.0).contains(&tau70));

        // 2. Boundary & unaligned FFN dimensions (`ffn_dim = 160` unaligned to 128, and `ffn_dim = 512`)
        //    across `tau = 0.0` (0% skip), `tau = calibrated 65%`, and `tau = 1e9` (100% skip -> all-zero!)
        let gpus = list_opencl_gpus();
        for &(dm, fh) in &[(256usize, 160usize), (256, 512)] {
            let mk = |n: usize, sd: usize| -> Vec<f32> {
                (0..n)
                    .map(|i| (((i * 67 + sd * 23 + 9) % 193) as f32 - 96.0) * 0.012)
                    .collect()
            };
            let mut wg = mk(fh * dm, 1);
            for r in 0..fh {
                let mult = if (r.wrapping_mul(2_654_435_761) % 100) < 30 {
                    2.6f32
                } else {
                    0.25f32
                };
                for c in 0..dm {
                    wg[r * dm + c] *= mult;
                }
            }
            let wu = mk(fh * dm, 2);
            let wd = mk(dm * fh, 3);
            let x = mk(dm, 4);

            let y_fp32 = cpu_swiglu_fp32_reference(&wg, &wu, &wd, &x, dm, fh);
            let cpu_ffn = CpuCatsSwiGluFfn::from_fp32(&wg, &wu, &wd, dm, fh);

            // Calibrate 65% gate threshold directly from raw pre-activation `W_gate * x` (`calibrate_cats_threshold` applies `SiLU`!)
            let gate_fp32 = hyperram_vram::cpu_gemv_fp32_reference(&wg, &x, fh, dm);
            let tau65 = calibrate_cats_threshold(&gate_fp32, 0.65);

            // 0% skip (`tau = 0.0`), 65% skip (`tau65`), and 100% skip (`tau = 1.0e9`)
            let mut y_tau0 = vec![0.0f32; dm];
            let (act0, sp0) = cpu_ffn.forward_cats(&x, 0.0, &mut y_tau0);
            assert_eq!(act0, fh);
            assert!(sp0.abs() < 1e-6);
            assert!(cosine_similarity(&y_tau0, &y_fp32) > 0.99);

            let mut y_tau65 = vec![0.0f32; dm];
            let (act65, sp65) = cpu_ffn.forward_cats(&x, tau65, &mut y_tau65);
            assert!(act65 > 0 && act65 < fh);
            assert!(
                (0.55..=0.75).contains(&sp65),
                "Expected ~65% empirical CATS sparsity, got {:.3}",
                sp65
            );
            assert!(cosine_similarity(&y_tau65, &y_fp32) > 0.95);

            let mut y_tau_all_skip = vec![99.0f32; dm];
            let (act_none, sp_none) = cpu_ffn.forward_cats(&x, 1.0e9, &mut y_tau_all_skip);
            assert_eq!(act_none, 0);
            assert!((sp_none - 1.0).abs() < 1e-6);
            assert!(y_tau_all_skip.iter().all(|&v| v == 0.0));

            for g in &gpus {
                let ctx = GpuContext::new_profiled(g).unwrap();
                let gpu_ffn = GpuCatsSwiGluFfn::upload(&ctx, &cpu_ffn).unwrap();
                let d_x = ctx.upload_slice(CL_MEM_READ_ONLY, &x).unwrap();
                let d_y = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, dm).unwrap();
                let mut y_gpu = vec![0.0f32; dm];

                // tau = 0.0 (100% active)
                let _ = gpu_ffn.run_profiled(&ctx, &d_x, 0.0, &d_y).unwrap();
                ctx.read_buffer(&d_y, &mut y_gpu).unwrap();
                assert_eq!(gpu_ffn.read_last_active_count(&ctx).unwrap(), fh);
                assert!(cosine_similarity(&y_gpu, &y_tau0) > 0.9999);

                // tau = tau65 (~65% sparse)
                let _ = gpu_ffn.run_profiled(&ctx, &d_x, tau65, &d_y).unwrap();
                ctx.read_buffer(&d_y, &mut y_gpu).unwrap();
                assert_eq!(gpu_ffn.read_last_active_count(&ctx).unwrap(), act65);
                assert!(
                    cosine_similarity(&y_gpu, &y_tau65) > 0.9999,
                    "GPU `{}` CATS ({dm}x{fh}) mismatch vs CPU: {}",
                    g.device_name,
                    cosine_similarity(&y_gpu, &y_tau65)
                );

                // tau = 1.0e9 (0 active channels -> exact zeros, 0 hang/NaN)
                let _ = gpu_ffn.run_profiled(&ctx, &d_x, 1.0e9, &d_y).unwrap();
                ctx.read_buffer(&d_y, &mut y_gpu).unwrap();
                assert_eq!(gpu_ffn.read_last_active_count(&ctx).unwrap(), 0);
                assert!(y_gpu.iter().all(|&v| v == 0.0));

                // Also verify `enqueue_fast` on dedicated fast queue
                let fctx = GpuContext::new_fast(g).unwrap();
                let fgpu_ffn = GpuCatsSwiGluFfn::upload(&fctx, &cpu_ffn).unwrap();
                let fd_x = fctx.upload_slice(CL_MEM_READ_ONLY, &x).unwrap();
                let fd_y = fctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, dm).unwrap();
                fgpu_ffn.enqueue_fast(&fctx, &fd_x, tau65, &fd_y).unwrap();
                fctx.finish().unwrap();
                fctx.read_buffer(&fd_y, &mut y_gpu).unwrap();
                assert!(cosine_similarity(&y_gpu, &y_tau65) > 0.9999);
            }
        }
    }
}
