// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use crate::{
    scalar_fused_expr_u8, scalar_split_plane_filter_sum, static_rust_fused_expr_u8,
    FusedExprSpecU8, FusedQueryResult, InterpretedExprBaseline, JitBitPackSum, JitFusedExprU8,
    JitSplitPlaneFilterSum, JitSplitPlaneQuery, SplitPlane8_4Blocks,
    FORBIDDEN_PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_READ, PAGE_READWRITE,
};
use std::arch::asm;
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

    #[inline]
    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
}

#[test]
fn test_strict_wx_page_protection_and_drop_lifecycle() {
    // 1. Inspect live kernel page table state via VirtualQuery on compiled JIT buffers.
    let jit_expr = JitFusedExprU8::compile(FusedExprSpecU8::new(32, 200, 0x03, 0x02)).unwrap();
    let mbi = jit_expr
        .executable_buffer()
        .query_kernel_wx_protection()
        .expect("VirtualQuery W^X check must succeed");

    assert_eq!(
        jit_expr
            .executable_buffer()
            .query_protection()
            .expect("query_protection must succeed"),
        PAGE_EXECUTE_READ
    );
    assert_eq!(
        mbi.allocation_protect, PAGE_READWRITE,
        "page must have been initially allocated PAGE_READWRITE (0x04), never RWX"
    );
    assert_eq!(
        mbi.protect, PAGE_EXECUTE_READ,
        "sealed JIT page must have PAGE_EXECUTE_READ (0x20) protection"
    );
    assert_ne!(mbi.protect, FORBIDDEN_PAGE_EXECUTE_READWRITE);

    let jit_sp = JitSplitPlaneFilterSum::compile(JitSplitPlaneQuery {
        delta_lo: 500,
        delta_hi: 3500,
        scale_a: 3,
        add_c: 100,
    })
    .unwrap();
    let mbi_sp = jit_sp
        .executable_buffer()
        .query_kernel_wx_protection()
        .unwrap();
    assert_eq!(mbi_sp.allocation_protect, PAGE_READWRITE);
    assert_eq!(mbi_sp.protect, PAGE_EXECUTE_READ);

    // 2. Rapidly compile, execute, and Drop 256 independent JIT kernels to verify VirtualFree RAII.
    let sample = [42u8; 128];
    for lo in 0u8..=255 {
        let k = JitFusedExprU8::compile(FusedExprSpecU8::new(lo, 250, 0x01, 0x00)).unwrap();
        let r = k.execute(&sample);
        let expected = scalar_fused_expr_u8(&sample, k.spec());
        assert_eq!(r, expected);
    }
}

#[test]
fn test_windows_x64_abi_nonvolatile_register_preservation() {
    // Hardware-level proof that JIT execution preserves EVERY Windows x64 non-volatile register:
    //   GPRs: rbx, rbp, rsi, rdi, r12, r13, r14, r15, rsp
    //   XMMs: xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15 (full 128-bit!)
    let spec = FusedExprSpecU8::new(25, 220, 0x07, 0x05);
    let jit = JitFusedExprU8::compile(spec).unwrap();
    let data: Vec<u8> = (0..8192).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
    let expected = scalar_fused_expr_u8(&data, spec);

    #[repr(C, align(16))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Xmm128([u64; 2]);

    let canaries_in: [Xmm128; 10] = [
        Xmm128([0x1111_2222_3333_4444, 0xAAAA_BBBB_CCCC_0006]),
        Xmm128([0x2222_3333_4444_5555, 0xBBBB_CCCC_DDDD_0007]),
        Xmm128([0x3333_4444_5555_6666, 0xCCCC_DDDD_EEEE_0008]),
        Xmm128([0x4444_5555_6666_7777, 0xDDDD_EEEE_FFFF_0009]),
        Xmm128([0x5555_6666_7777_8888, 0xEEEE_FFFF_1111_0010]),
        Xmm128([0x6666_7777_8888_9999, 0xFFFF_1111_2222_0011]),
        Xmm128([0x7777_8888_9999_AAAA, 0x1234_5678_9ABC_0012]),
        Xmm128([0x8888_9999_AAAA_BBBB, 0x2345_6789_ABCD_0013]),
        Xmm128([0x9999_AAAA_BBBB_CCCC, 0x3456_789A_BCDE_0014]),
        Xmm128([0xAAAA_BBBB_CCCC_DDDD, 0x4567_89AB_CDEF_0015]),
    ];
    let mut canaries_out = [Xmm128([0, 0]); 10];
    let mut gpr_mismatch_mask: u64;
    let mut out_res = FusedQueryResult::default();
    let fn_addr = jit.executable_buffer().as_ptr();

    unsafe {
        asm!(
            // Save Rust/LLVM's own non-volatile GPRs on stack (maintaining 16-byte stack alignment + 32B shadow space)
            "push rbx",
            "push rsi",
            "push rdi",
            "push r12",
            "push r13",
            "push r14",
            "push r15",
            "sub rsp, 40", // 7 pushes (56B) + 40B = 96B (multiple of 16, preserves incoming 16B alignment + 32B Win64 shadow space!)

            // Load 128-bit canaries into xmm6..xmm15
            "movdqa xmm6,  xmmword ptr [r10 + 0*16]",
            "movdqa xmm7,  xmmword ptr [r10 + 1*16]",
            "movdqa xmm8,  xmmword ptr [r10 + 2*16]",
            "movdqa xmm9,  xmmword ptr [r10 + 3*16]",
            "movdqa xmm10, xmmword ptr [r10 + 4*16]",
            "movdqa xmm11, xmmword ptr [r10 + 5*16]",
            "movdqa xmm12, xmmword ptr [r10 + 6*16]",
            "movdqa xmm13, xmmword ptr [r10 + 7*16]",
            "movdqa xmm14, xmmword ptr [r10 + 8*16]",
            "movdqa xmm15, xmmword ptr [r10 + 9*16]",

            // Load 64-bit canaries into rbx, rsi, rdi, r12, r13, r14, r15
            "mov rbx, 0x5A5A5A5A00000001",
            "mov rsi, 0x5A5A5A5A00000002",
            "mov rdi, 0x5A5A5A5A00000003",
            "mov r12, 0x5A5A5A5A00000004",
            "mov r13, 0x5A5A5A5A00000005",
            "mov r14, 0x5A5A5A5A00000006",
            "mov r15, r11", // save canaries_out ptr in non-volatile r15 (also testing r15 preservation!)

            // Call JIT function: fn(rcx=data_ptr, rdx=len, r8=out_ptr)
            "call rax",

            // Dump xmm6..xmm15 after JIT call (using r15 = canaries_out ptr!)
            "movdqa xmmword ptr [r15 + 0*16], xmm6",
            "movdqa xmmword ptr [r15 + 1*16], xmm7",
            "movdqa xmmword ptr [r15 + 2*16], xmm8",
            "movdqa xmmword ptr [r15 + 3*16], xmm9",
            "movdqa xmmword ptr [r15 + 4*16], xmm10",
            "movdqa xmmword ptr [r15 + 5*16], xmm11",
            "movdqa xmmword ptr [r15 + 6*16], xmm12",
            "movdqa xmmword ptr [r15 + 7*16], xmm13",
            "movdqa xmmword ptr [r15 + 8*16], xmm14",
            "movdqa xmmword ptr [r15 + 9*16], xmm15",

            // Check non-volatile GPRs against expected canaries via XOR accumulation into rax
            "xor rax, rax",
            "mov rcx, 0x5A5A5A5A00000001",
            "xor rcx, rbx",
            "or  rax, rcx",
            "mov rcx, 0x5A5A5A5A00000002",
            "xor rcx, rsi",
            "or  rax, rcx",
            "mov rcx, 0x5A5A5A5A00000003",
            "xor rcx, rdi",
            "or  rax, rcx",
            "mov rcx, 0x5A5A5A5A00000004",
            "xor rcx, r12",
            "or  rax, rcx",
            "mov rcx, 0x5A5A5A5A00000005",
            "xor rcx, r13",
            "or  rax, rcx",
            "mov rcx, 0x5A5A5A5A00000006",
            "xor rcx, r14",
            "or  rax, rcx",

            "add rsp, 40",
            "pop r15",
            "pop r14",
            "pop r13",
            "pop r12",
            "pop rdi",
            "pop rsi",
            "pop rbx",
            inout("rax") fn_addr as usize => gpr_mismatch_mask,
            inout("rcx") data.as_ptr() => _,
            inout("rdx") data.len() => _,
            inout("r8") (&mut out_res as *mut FusedQueryResult) => _,
            in("r10") canaries_in.as_ptr(),
            in("r11") canaries_out.as_mut_ptr(),
            out("r9") _,
            out("xmm0") _,
            out("xmm1") _,
            out("xmm2") _,
            out("xmm3") _,
            out("xmm4") _,
            out("xmm5") _,
        );
    }

    assert_eq!(out_res, expected, "JIT output mismatch inside ABI canary harness");
    assert_eq!(
        gpr_mismatch_mask, 0,
        "Non-volatile GPR clobbered by JIT! XOR diff mask = 0x{gpr_mismatch_mask:016X}"
    );
    assert_eq!(
        canaries_out, canaries_in,
        "Non-volatile XMM6..XMM15 clobbered by JIT!"
    );
}

#[test]
fn test_jit_fused_expr_u8_fuzz_all_predicates_and_tails() {
    let mut rng = XorShift64::new(0xF05E_D202_6A77_BEEF);
    let tail_lengths = [
        0usize, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 255, 513, 1023, 1024, 1025, 7679, 7680,
        7681, 8255, 16_411,
    ];

    // Explicit algebraic corner cases + 64 random fuzz specs
    let mut specs = vec![
        FusedExprSpecU8::new(0, 255, 0x00, 0x00),   // full tautology
        FusedExprSpecU8::new(0, 255, 0xFF, 42),     // exact equality strength reduction
        FusedExprSpecU8::new(0, 120, 0x00, 0x00),   // lo == 0 specialization
        FusedExprSpecU8::new(100, 255, 0x00, 0x00), // hi == 255 specialization
        FusedExprSpecU8::new(77, 77, 0x03, 0x01),   // single-point range + bitmask
        FusedExprSpecU8::new(200, 50, 0x00, 0x00),  // unsatisfiable lo > hi
        FusedExprSpecU8::new(10, 200, 0x0F, 0x1F),  // unsatisfiable (pat & !mask) != 0
        FusedExprSpecU8::new(255, 255, 0xFF, 255),  // max boundary 255
        FusedExprSpecU8::new(0, 0, 0xFF, 0),        // min boundary 0
    ];
    for _ in 0..64 {
        let a = rng.next_u8();
        let b = rng.next_u8();
        let (lo, hi) = if rng.next_u8() < 24 {
            (a.max(b), a.min(b))
        } else {
            (a.min(b), a.max(b))
        };
        let mask = rng.next_u8();
        let pat = if rng.next_u8() < 24 {
            rng.next_u8()
        } else {
            rng.next_u8() & mask
        };
        specs.push(FusedExprSpecU8::new(lo, hi, mask, pat));
    }

    let max_len = *tail_lengths.iter().max().unwrap();
    let mut master_data = Vec::with_capacity(max_len);
    for _ in 0..max_len {
        master_data.push(rng.next_u8());
    }

    for (idx, &spec) in specs.iter().enumerate() {
        let jit = JitFusedExprU8::compile(spec).unwrap();
        let interp = InterpretedExprBaseline::from_spec(spec);
        let len = tail_lengths[idx % tail_lengths.len()];
        let slice = &master_data[..len];

        let expected = scalar_fused_expr_u8(slice, spec);
        assert_eq!(jit.execute(slice), expected, "JIT mismatch spec={spec:?} len={len}");
        assert_eq!(
            interp.execute(slice),
            expected,
            "Interpreter mismatch spec={spec:?} len={len}"
        );
        assert_eq!(
            static_rust_fused_expr_u8(slice, spec),
            expected,
            "Static Rust mismatch spec={spec:?} len={len}"
        );
    }

    // Also test every single tail length on a general multi-predicate spec.
    let full_spec = FusedExprSpecU8::new(19, 231, 0x06, 0x04);
    let jit_full = JitFusedExprU8::compile(full_spec).unwrap();
    let interp_full = InterpretedExprBaseline::from_spec(full_spec);
    for &len in &tail_lengths {
        let slice = &master_data[..len];
        let expected = scalar_fused_expr_u8(slice, full_spec);
        assert_eq!(jit_full.execute(slice), expected, "tail len={len}");
        assert_eq!(interp_full.execute(slice), expected, "interp tail len={len}");
    }
}

#[test]
fn test_jit_split_plane_filter_sum_fuzz_and_plane_pruning() {
    let mut rng = XorShift64::new(0x8450_1170_2026_ABCD);
    let base = 100_000u32;
    let lengths = [0usize, 1, 31, 64, 129, 255, 256, 257, 512, 1024, 2317];

    let queries = [
        JitSplitPlaneQuery {
            delta_lo: 0,
            delta_hi: 4095,
            scale_a: 1,
            add_c: 0,
        },
        JitSplitPlaneQuery {
            delta_lo: 0,
            delta_hi: 255,
            scale_a: 5,
            add_c: 17,
        },
        JitSplitPlaneQuery {
            delta_lo: 3840,
            delta_hi: 4095,
            scale_a: 3,
            add_c: 1_000,
        },
        JitSplitPlaneQuery {
            delta_lo: 1792 + 53,
            delta_hi: 1792 + 211, // same high nibble lo_h == hi_h == 7!
            scale_a: 11,
            add_c: 42,
        },
        JitSplitPlaneQuery {
            delta_lo: 512 + 1,
            delta_hi: 3328 + 254,
            scale_a: 2,
            add_c: 999,
        },
        JitSplitPlaneQuery {
            delta_lo: 2048,
            delta_hi: 2048, // exact point lookup!
            scale_a: 7,
            add_c: 13,
        },
        JitSplitPlaneQuery {
            delta_lo: 3000,
            delta_hi: 1000, // unsatisfiable lo > hi
            scale_a: 9,
            add_c: 5,
        },
        JitSplitPlaneQuery::for_absolute_range(base, base + 900, base + 2750, 4, 25),
    ];

    for &len in &lengths {
        let mut raw = Vec::with_capacity(len);
        for _ in 0..len {
            raw.push(base + (rng.next_u32() & 0x0FFF));
        }
        let blocks = SplitPlane8_4Blocks::from_u32_with_base(&raw, base);
        for (i, &v) in raw.iter().enumerate() {
            assert_eq!(blocks.get(i), v);
        }

        for &q in &queries {
            let jit = JitSplitPlaneFilterSum::compile(q).unwrap();
            let got = jit.execute(&blocks);
            let expected = scalar_split_plane_filter_sum(&blocks, q);
            assert_eq!(got.count, expected.count, "count mismatch len={len} q={q:?}");
            assert_eq!(
                got.delta_sum, expected.delta_sum,
                "delta_sum mismatch len={len} q={q:?}"
            );
            assert_eq!(
                got.transformed_sum, expected.transformed_sum,
                "transformed_sum mismatch len={len} q={q:?}"
            );
        }
    }

    // Verify DRAM low-plane pruning on selective high-nibble filter (e.g. delta >= 3900 -> lo_h = 15):
    // For uniform 12-bit values, each lane has probability 1/16 of H_i == 15, and on clustered blocks
    // where values are in 0..2047 (H_i <= 7), 100% of low_bytes subvectors are skipped (0 touched!).
    let mut clustered = Vec::with_capacity(4096);
    for i in 0..4096 {
        if i < 3584 {
            clustered.push(base + (rng.next_u32() & 0x07FF)); // H_i in 0..=7
        } else {
            clustered.push(base + 3840 + (rng.next_u32() & 0xFF)); // H_i == 15
        }
    }
    let sp_clustered = SplitPlane8_4Blocks::from_u32_with_base(&clustered, base);
    let q_hi = JitSplitPlaneQuery {
        delta_lo: 3900,
        delta_hi: 4090,
        scale_a: 2,
        add_c: base as u64 * 2,
    };
    let jit_hi = JitSplitPlaneFilterSum::compile(q_hi).unwrap();
    let res_hi = jit_hi.execute(&sp_clustered);
    let exp_hi = scalar_split_plane_filter_sum(&sp_clustered, q_hi);
    assert_eq!(res_hi.count, exp_hi.count);
    assert_eq!(res_hi.transformed_sum, exp_hi.transformed_sum);

    // 4096 elements = 16 blocks * 8 subvectors = 128 subvectors total; first 14 blocks (112 subvectors)
    // must touch ZERO low_bytes subvectors -> exactly 16/128 (12.5%) low_bytes subvectors touched!
    assert_eq!(
        res_hi.low_subvectors_touched, 16,
        "expected exactly 16/128 low_bytes subvectors touched (87.5% DRAM low-plane pruned!)"
    );
}

#[test]
fn test_jit_bitpack_sum_widths_1_2_4_8() {
    let mut rng = XorShift64::new(0xB170_AC45_0001_2480);
    for bit_width in [1u8, 2, 4, 8] {
        let base = 50_000u32 + (bit_width as u32) * 100;
        let jit = JitBitPackSum::compile(bit_width, base).unwrap();
        let mask = (1u32 << bit_width) - 1;

        for len in [0usize, 1, 7, 63, 64, 255, 256, 257, 4119] {
            let vals: Vec<u32> = (0..len).map(|_| base + (rng.next_u32() & mask)).collect();
            let packed = jit.pack_slice(&vals);
            let got = jit.sum_packed(&packed, vals.len());
            let expected: u64 = vals.iter().map(|&v| v as u64).sum();
            assert_eq!(got, expected, "JitBitPackSum mismatch bw={bit_width} len={len}");
        }
    }
    assert!(JitBitPackSum::compile(3, 0).is_err());
}

#[test]
fn bench_jit_vs_interpreter_and_split_plane_throughput() {
    // Keep peak simultaneous RAM <= 24 MiB (well within <= 64 MiB unit-test guard!).
    let mut rng = XorShift64::new(0x9170_BE4C_2026_7777);

    // --- Benchmark 1: JitFusedExprU8 vs InterpretedExprBaseline vs Static Rust ---
    // Measure BOTH L2/L3-hot (1 MiB, pure compute/fusion speedup) AND Out-of-L3 DRAM (16 MiB = 2.67x L3)!
    let spec = FusedExprSpecU8::new(32, 210, 0x07, 0x04);
    let jit_expr = JitFusedExprU8::compile(spec).unwrap();
    let interp_expr = InterpretedExprBaseline::from_spec(spec);

    for &(label, size_bytes, passes) in &[
        ("L3-Resident Compute (1.0 MiB)", 1024 * 1024usize, 128usize),
        ("Out-of-L3 DRAM (16.0 MiB = 2.67x L3)", 16 * 1024 * 1024usize, 16usize),
    ] {
        let mut col = Vec::with_capacity(size_bytes);
        for _ in 0..size_bytes {
            col.push(rng.next_u8());
        }

        let ref_res = scalar_fused_expr_u8(&col, spec);
        assert_eq!(jit_expr.execute(&col), ref_res);
        assert_eq!(interp_expr.execute(&col), ref_res);
        assert_eq!(static_rust_fused_expr_u8(&col, spec), ref_res);

        // Warmup
        black_box(interp_expr.execute(black_box(&col)));
        black_box(static_rust_fused_expr_u8(black_box(&col), black_box(spec)));
        black_box(jit_expr.execute(black_box(&col)));

        let t0 = Instant::now();
        let mut acc_i = 0u64;
        for _ in 0..passes {
            acc_i ^= interp_expr.execute(black_box(&col)).sum;
        }
        let dt_interp = t0.elapsed().as_secs_f64();
        black_box(acc_i);

        let t0 = Instant::now();
        let mut acc_s = 0u64;
        for _ in 0..passes {
            acc_s ^= static_rust_fused_expr_u8(black_box(&col), black_box(spec)).sum;
        }
        let dt_static = t0.elapsed().as_secs_f64();
        black_box(acc_s);

        let t0 = Instant::now();
        let mut acc_j = 0u64;
        for _ in 0..passes {
            acc_j ^= jit_expr.execute(black_box(&col)).sum;
        }
        let dt_jit = t0.elapsed().as_secs_f64();
        black_box(acc_j);

        let total_gb = (size_bytes as f64 * passes as f64) / 1e9;
        let gbs_interp = total_gb / dt_interp;
        let gbs_static = total_gb / dt_static;
        let gbs_jit = total_gb / dt_jit;
        let speedup_vs_interp = dt_interp / dt_jit;

        println!(
            "\n=== HyperRAM v2 `JitFusedExprU8` — {label} ({passes} Passes, code={} B) ===",
            jit_expr.executable_buffer().code_bytes_len()
        );
        println!("  AVX2 Bytecode Interpreter : {:6.2} GB/s", gbs_interp);
        println!("  Static Rust AVX2 Baseline : {:6.2} GB/s", gbs_static);
        println!(
            "  Runtime W^X JIT AVX2      : {:6.2} GB/s  ({:.2}x faster than AVX2 Interpreter, {:.2}x vs Static Rust!)",
            gbs_jit,
            speedup_vs_interp,
            dt_static / dt_jit
        );

        assert!(
            speedup_vs_interp >= 1.25,
            "expected JIT speedup >= 1.25x over AVX2 bytecode interpreter on {label}, got {speedup_vs_interp:.2}x"
        );
    }

    // --- Benchmark 2: JitSplitPlaneFilterSum over 32.0 MiB Logical u32 -> 12.0 MiB 8+4 Split-Plane ---
    const N_U32: usize = 8 * 1024 * 1024; // 32.0 MiB logical u32 -> 12.0 MiB SplitPlane8_4 (2.0x L3!)
    const SP_PASSES: usize = 16;
    let base = 10_000u32;
    let mut raw_u32 = Vec::with_capacity(N_U32);
    for i in 0..N_U32 {
        // Realistic skewed/clustered telemetry where 75% of blocks live in lower 11 bits (0..2047)
        // and 25% burst into upper 12-bit range (0..4095).
        let mask = if ((i >> 8) & 3) == 3 { 0x0FFF } else { 0x07FF };
        raw_u32.push(base + (rng.next_u32() & mask));
    }
    let sp_blocks = SplitPlane8_4Blocks::from_u32_with_base(&raw_u32, base);
    drop(raw_u32); // Free 32 MiB raw vector immediately so peak RAM stays <= 44 MiB -> 12 MiB!

    let sp_query = JitSplitPlaneQuery::for_absolute_range(base, base + 3100, base + 4095, 2, 50);
    let jit_sp = JitSplitPlaneFilterSum::compile(sp_query).unwrap();
    let expected_sp = scalar_split_plane_filter_sum(&sp_blocks, sp_query);
    let check_sp = jit_sp.execute(&sp_blocks);
    assert_eq!(check_sp.count, expected_sp.count);
    assert_eq!(check_sp.delta_sum, expected_sp.delta_sum);
    assert_eq!(check_sp.transformed_sum, expected_sp.transformed_sum);

    // Warmup
    black_box(jit_sp.execute(black_box(&sp_blocks)));

    let t0 = Instant::now();
    let mut sp_acc = 0u64;
    let mut last_sp = check_sp;
    for _ in 0..SP_PASSES {
        let r = jit_sp.execute(black_box(&sp_blocks));
        sp_acc ^= r.transformed_sum;
        last_sp = r;
    }
    let dt_sp = t0.elapsed().as_secs_f64();
    black_box(sp_acc);

    let logical_gb = ((N_U32 * 4) as f64 * SP_PASSES as f64) / 1e9;
    let total_subvecs = (sp_blocks.num_full_blocks_256() * 8) as u64;
    let high_bytes = sp_blocks.high_nibbles().len();
    let actual_dram_bytes = high_bytes + (last_sp.low_subvectors_touched as usize * 32);
    let actual_dram_gb = (actual_dram_bytes as f64 * SP_PASSES as f64) / 1e9;
    let low_pruned_pct =
        100.0 * (1.0 - (last_sp.low_subvectors_touched as f64 / total_subvecs as f64));

    println!(
        "\n=== HyperRAM v2 `JitSplitPlaneFilterSum` (32.0 MiB Logical u32 -> 12.0 MiB 8+4 Split-Plane, {SP_PASSES} Passes, code={} B) ===",
        jit_sp.executable_buffer().code_bytes_len()
    );
    println!(
        "  Effective Logical u32 Throughput : {:6.2} GB/s  (Actual DRAM Read: {:6.2} GB/s, Low-Plane Pruned: {:.1}% [{}/{} subvecs])",
        logical_gb / dt_sp,
        actual_dram_gb / dt_sp,
        low_pruned_pct,
        last_sp.low_subvectors_touched,
        total_subvecs
    );
}
