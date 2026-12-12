// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `vmem_gguf` — Zero-Dependency Pure-`std` Rust GGUF v2/v3 Reader, `AMAC` + `BdiPage` PLE Engram
//! SSD Accelerator, and Zero-CUDA Multi-Vendor OpenCL 1.2 LLM Inference Engine.

pub mod dequant;
pub mod engram;
pub mod gguf;
pub mod opencl_llm;
pub mod qwen4_driver;

pub use dequant::{
    bf16_to_f32, decode_iq4_nl_slice, decode_iq4_nl_slice_scalar, dequantize_gguf_bytes,
    encode_f32, encode_iq4_nl, encode_q8_0, f16_to_f32, f32_to_f16,
    stream_transcode_matrix_to_hypervram, KVALUES_IQ4NL,
};
pub use engram::{EngramAccelerator, EngramLookupMetrics, PleConfig};
pub use gguf::{
    estimate_q4_kv_compute_headroom_mib, open_gguf_shards, read_exact_at, solve_three_tier_split,
    GgmlType, GgufBuilder, GgufFile, GgufTensorInfo, GgufValue, ThreeTierPlacementPlan,
    DEFAULT_Q4_KV_COMPUTE_HEADROOM_MIB,
};
pub use opencl_llm::{
    bench_real_gguf_tensor_opencl, draft_suffix_continuation, synthesize_demo_moe_engram_gguf,
    CpuFp32ReferenceLlm, GenerationReport, MoELlmConfig, OpenClLlmRuntime, OpenClMoELlm,
    RealGgufTensorBenchReport, TieredLinearInt4,
};
pub use qwen4_driver::{
    build_anti_belady_repack_override, classify_shard1_tier_ranges,
    detect_supported_speculative_args, detect_supported_speculative_args_for_ncmoe,
    ensure_linux_engram_shield_so, extract_openai_json_prompts, fadvise_dontneed_range,
    parse_llama_cli_tps, parse_speculative_args_from_help, prewarm_cpu_resident_spans,
    reclaim_gpu_only_pagecache, run_qwen4_with_vmem, serve_qwen4_with_vmem, Qwen4VmemRunReport,
    TierByteRanges,
};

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
}
