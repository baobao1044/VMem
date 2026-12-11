// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use crate::{
    scalar_filter_dot_i8, scalar_filter_groupby_sum, scalar_filter_groupby_sum_u32,
    DotKernelArgs, FusedDotResult, GroupByKernelArgs, InterpretedFusedBaseline,
    JitFusedFilterDotI8, JitFusedFilterGroupBySum, JitFusedFilterGroupBySumU32, JitFusionError,
    UnfusedMaterializingBaseline, FORBIDDEN_PAGE_EXECUTE_READWRITE, MAX_GROUPS, PAGE_EXECUTE_READ,
    PAGE_READWRITE,
};
use std::arch::asm;
use std::hint::black_box;
use std::time::Instant;

struct SplitMix64(u64);

impl SplitMix64 {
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
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    fn next_u16(&mut self) -> u16 {
        (self.next_u64() >> 48) as u16
    }

    #[inline]
    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Xmm128([u64; 2]);

/// Invokes a `unsafe extern "win64" fn(*const Args)` raw JIT pointer while surrounding the call
/// with hardware canaries across ALL Windows x64 non-volatile GPRs (`rbx, rsi, rdi, r12..r15`)
/// and ALL non-volatile vector registers (`xmm6..xmm15`).
unsafe fn call_win64_jit_with_abi_canaries(fn_addr: *const u8, args_ptr: *const u8) {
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

    asm!(
        "push rbx",
        "push rsi",
        "push rdi",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "sub rsp, 40", // 7*8 + 40 = 96B (preserves 16B stack alignment + 32B Win64 shadow space)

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

        "mov rbx, 0x5A5A5A5A10000001",
        "mov rsi, 0x5A5A5A5A10000002",
        "mov rdi, 0x5A5A5A5A10000003",
        "mov r12, 0x5A5A5A5A10000004",
        "mov r13, 0x5A5A5A5A10000005",
        "mov r14, 0x5A5A5A5A10000006",
        "mov r15, r11",

        // Call Win64 JIT function: fn(rcx = args_ptr)
        "call rax",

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

        "xor rax, rax",
        "mov rcx, 0x5A5A5A5A10000001",
        "xor rcx, rbx",
        "or  rax, rcx",
        "mov rcx, 0x5A5A5A5A10000002",
        "xor rcx, rsi",
        "or  rax, rcx",
        "mov rcx, 0x5A5A5A5A10000003",
        "xor rcx, rdi",
        "or  rax, rcx",
        "mov rcx, 0x5A5A5A5A10000004",
        "xor rcx, r12",
        "or  rax, rcx",
        "mov rcx, 0x5A5A5A5A10000005",
        "xor rcx, r13",
        "or  rax, rcx",
        "mov rcx, 0x5A5A5A5A10000006",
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
        inout("rcx") args_ptr as usize => _,
        inout("r10") canaries_in.as_ptr() => _,
        inout("r11") canaries_out.as_mut_ptr() => _,
        out("rdx") _,
        out("r8") _,
        out("r9") _,
        out("xmm0") _,
        out("xmm1") _,
        out("xmm2") _,
        out("xmm3") _,
        out("xmm4") _,
        out("xmm5") _,
    );

    assert_eq!(
        gpr_mismatch_mask, 0,
        "Non-volatile Win64 GPR clobbered! XOR mismatch mask = 0x{gpr_mismatch_mask:016X}"
    );
    assert_eq!(
        canaries_out, canaries_in,
        "Non-volatile Win64 XMM6..XMM15 clobbered!"
    );
}

#[test]
fn test_strict_wx_virtual_query_and_win64_abi_canaries() {
    // Reject invalid group counts cleanly
    assert_eq!(
        JitFusedFilterGroupBySum::compile(10, 50, 0).err(),
        Some(JitFusionError::InvalidNumGroups(0))
    );
    assert_eq!(
        JitFusedFilterGroupBySum::compile(10, 50, 65).err(),
        Some(JitFusionError::InvalidNumGroups(65))
    );

    // 1. Live kernel VirtualQuery W^X check on BOTH fused JIT kernels
    let jit_gb = JitFusedFilterGroupBySum::compile(20, 180, 64).unwrap();
    let mbi_gb = jit_gb
        .executable_buffer()
        .query_kernel_wx_protection()
        .unwrap();
    assert_eq!(
        jit_gb
            .executable_buffer()
            .query_protection()
            .expect("query_protection must succeed"),
        PAGE_EXECUTE_READ
    );
    assert_eq!(mbi_gb.allocation_protect, PAGE_READWRITE);
    assert_eq!(mbi_gb.protect, PAGE_EXECUTE_READ);
    assert_ne!(mbi_gb.protect, FORBIDDEN_PAGE_EXECUTE_READWRITE);

    let jit_dot = JitFusedFilterDotI8::compile(40, 210).unwrap();
    let mbi_dot = jit_dot
        .executable_buffer()
        .query_kernel_wx_protection()
        .unwrap();
    assert_eq!(mbi_dot.allocation_protect, PAGE_READWRITE);
    assert_eq!(mbi_dot.protect, PAGE_EXECUTE_READ);
    assert_ne!(mbi_dot.protect, FORBIDDEN_PAGE_EXECUTE_READWRITE);

    // 2. Hardware Canary Test on JitFusedFilterGroupBySum (exercises both mask == 0 skipped chunks and tzcnt bit-loop!)
    let n = 8192usize;
    let filter_u8: Vec<u8> = (0..n)
        .map(|i| {
            // Make half the 32-row chunks completely outside [20..=180] (mask == 0) and half active!
            if (i / 32) % 2 == 0 {
                5
            } else {
                ((i * 37 + 11) & 0xFF) as u8
            }
        })
        .collect();
    let group_u8: Vec<u8> = (0..n).map(|i| ((i * 13 + 7) % 64) as u8).collect();
    let val_u16: Vec<u16> = (0..n).map(|i| ((i * 251 + 19) & 0xFFFF) as u16).collect();

    let mut counts_canary = [0u64; MAX_GROUPS];
    let mut sums_canary = [0u64; MAX_GROUPS];
    let gb_args = GroupByKernelArgs {
        filter_ptr: filter_u8.as_ptr(),
        filter_end_ptr: unsafe { filter_u8.as_ptr().add(n) },
        group_ptr: group_u8.as_ptr(),
        val_ptr: val_u16.as_ptr() as *const u8,
        counts_ptr: counts_canary.as_mut_ptr(),
        sums_ptr: sums_canary.as_mut_ptr(),
    };
    unsafe {
        call_win64_jit_with_abi_canaries(
            jit_gb.executable_buffer().as_ptr(),
            &gb_args as *const GroupByKernelArgs as *const u8,
        );
    }
    let mut exp_counts = [0u64; MAX_GROUPS];
    let mut exp_sums = [0u64; MAX_GROUPS];
    scalar_filter_groupby_sum(
        &filter_u8,
        &group_u8,
        &val_u16,
        20,
        180,
        &mut exp_counts,
        &mut exp_sums,
    );
    assert_eq!(counts_canary, exp_counts);
    assert_eq!(sums_canary, exp_sums);

    // 3. Hardware Canary Test on JitFusedFilterDotI8 (multi-batch > 3840 rows!)
    let x_u8: Vec<u8> = (0..n).map(|i| ((i * 97 + 200) & 0xFF) as u8).collect();
    let w_i8: Vec<i8> = (0..n).map(|i| ((i * 53 + 129) & 0xFF) as i8).collect();
    let mut dot_canary = FusedDotResult::default();
    let dot_args = DotKernelArgs {
        filter_ptr: filter_u8.as_ptr(),
        x_ptr: x_u8.as_ptr(),
        w_ptr: w_i8.as_ptr(),
        simd_vecs: n / 32,
        out_ptr: &mut dot_canary as *mut FusedDotResult,
    };
    unsafe {
        call_win64_jit_with_abi_canaries(
            jit_dot.executable_buffer().as_ptr(),
            &dot_args as *const DotKernelArgs as *const u8,
        );
    }
    let exp_dot = scalar_filter_dot_i8(&filter_u8, &x_u8, &w_i8, 40, 210);
    assert_eq!(dot_canary, exp_dot);

    // 4. Rapid compile + Drop VirtualFree RAII lifecycle stress (128 kernels)
    for b in 0u8..128 {
        let k1 = JitFusedFilterGroupBySum::compile(b, b.saturating_add(30), 32).unwrap();
        let k2 = JitFusedFilterDotI8::compile(b, b.saturating_add(30)).unwrap();
        assert_eq!(k2.execute(&filter_u8[..64], &x_u8[..64], &w_i8[..64]), scalar_filter_dot_i8(&filter_u8[..64], &x_u8[..64], &w_i8[..64], b, b.saturating_add(30)));
        drop(k1);
        drop(k2);
    }
}

#[test]
fn test_fused_groupby_sum_u16_and_u32_fuzz_and_sparse_skip() {
    let mut rng = SplitMix64::new(0x6900_9B71_2026_F001);
    let max_len = 8259usize;

    let mut filter_u8 = Vec::with_capacity(max_len);
    let mut group_u8 = Vec::with_capacity(max_len);
    let mut val_u16 = Vec::with_capacity(max_len);
    let mut val_u32 = Vec::with_capacity(max_len);

    for i in 0..max_len {
        filter_u8.push(rng.next_u8());
        group_u8.push(rng.next_u8() % 53); // non-power-of-2 group cardinality <= 64!
        val_u16.push(if i % 17 == 0 { u16::MAX } else { rng.next_u16() });
        val_u32.push(if i % 19 == 0 { u32::MAX } else { rng.next_u32() });
    }

    let ranges: &[(u8, u8)] = &[
        (0, 255),   // tautology
        (0, 0),     // min point
        (255, 255), // max point
        (128, 128), // unsigned sign-bit point
        (0, 64),    // lo == 0
        (192, 255), // hi == 255
        (250, 252), // ~1% ultra-selective (most 32-row chunks hit mask == 0 1-instr skip!)
        (30, 220),  // high selectivity
        (200, 50),  // unsatisfiable lo > hi
    ];

    let lengths = [0usize, 1, 7, 31, 32, 33, 63, 64, 65, 513, 1024, 4099, max_len];

    for &(lo, hi) in ranges {
        let jit16 = JitFusedFilterGroupBySum::compile(lo, hi, 53).unwrap();
        let jit32 = JitFusedFilterGroupBySumU32::compile(lo, hi, 53).unwrap();
        let unfused = UnfusedMaterializingBaseline::new(lo, hi);
        let interp = InterpretedFusedBaseline::from_range(lo, hi);

        for &len in &lengths {
            let f = &filter_u8[..len];
            let g = &group_u8[..len];
            let v16 = &val_u16[..len];
            let v32 = &val_u32[..len];

            let mut c_exp = [0u64; MAX_GROUPS];
            let mut s_exp = [0u64; MAX_GROUPS];
            scalar_filter_groupby_sum(f, g, v16, lo, hi, &mut c_exp, &mut s_exp);

            let mut c_jit = [0u64; MAX_GROUPS];
            let mut s_jit = [0u64; MAX_GROUPS];
            jit16.execute(f, g, v16, &mut c_jit, &mut s_jit);
            assert_eq!(c_jit, c_exp, "GroupBy u16 counts mismatch [{lo}..={hi}] len={len}");
            assert_eq!(s_jit, s_exp, "GroupBy u16 sums mismatch [{lo}..={hi}] len={len}");

            let mut c_unf = [0u64; MAX_GROUPS];
            let mut s_unf = [0u64; MAX_GROUPS];
            unfused.execute_groupby_sum(f, g, v16, &mut c_unf, &mut s_unf);
            assert_eq!(c_unf, c_exp);
            assert_eq!(s_unf, s_exp);

            let mut c_int = [0u64; MAX_GROUPS];
            let mut s_int = [0u64; MAX_GROUPS];
            interp.execute_groupby_sum(f, g, v16, &mut c_int, &mut s_int);
            assert_eq!(c_int, c_exp);
            assert_eq!(s_int, s_exp);

            // Also verify u32 variant!
            let mut c32_exp = [0u64; MAX_GROUPS];
            let mut s32_exp = [0u64; MAX_GROUPS];
            scalar_filter_groupby_sum_u32(f, g, v32, lo, hi, &mut c32_exp, &mut s32_exp);

            let mut c32_jit = [0u64; MAX_GROUPS];
            let mut s32_jit = [0u64; MAX_GROUPS];
            jit32.execute(f, g, v32, &mut c32_jit, &mut s32_jit);
            assert_eq!(c32_jit, c32_exp);
            assert_eq!(s32_jit, s32_exp);
        }
    }
}

#[test]
fn test_fused_filter_dot_i8_saturation_and_multibatch_sign_extension() {
    let mut rng = SplitMix64::new(0xD071_8888_2026_BEEF);
    // 16,411 rows > 4 * 3840 (exercises multiple 120-vector batches + partial batch + scalar tail!)
    let n = 16_411usize;

    // 1. Adversarial all-negative saturation test (`x = 255, w = -128` -> `-32,640` per element!)
    // Naive single `vpmaddubsw(255, -128)` would saturate `-65,280` to `-32,768`!
    let filter_all = vec![100u8; n];
    let x_max = vec![255u8; n];
    let w_min = vec![-128i8; n];
    let w_max = vec![127i8; n];

    let jit_dot = JitFusedFilterDotI8::compile(50, 150).unwrap();
    let res_neg = jit_dot.execute(&filter_all, &x_max, &w_min);
    assert_eq!(res_neg.count, n as u64);
    assert_eq!(res_neg.dot, (n as i64) * 255 * (-128));

    // 2. Adversarial all-positive saturation test (`x = 255, w = +127` -> `+32,385` per element!)
    let res_pos = jit_dot.execute(&filter_all, &x_max, &w_max);
    assert_eq!(res_pos.count, n as u64);
    assert_eq!(res_pos.dot, (n as i64) * 255 * 127);

    // 3. Random fuzz across 48 `(lo, hi)` specs and diverse tail lengths
    let filter_rnd: Vec<u8> = (0..n).map(|_| rng.next_u8()).collect();
    let x_rnd: Vec<u8> = (0..n)
        .map(|i| match i % 5 {
            0 => 255,
            1 => 128,
            2 => 0,
            _ => rng.next_u8(),
        })
        .collect();
    let w_rnd: Vec<i8> = (0..n)
        .map(|i| match i % 5 {
            0 => -128,
            1 => 127,
            2 => -1,
            _ => rng.next_u8() as i8,
        })
        .collect();

    let tail_lens = [
        0usize, 1, 15, 31, 32, 33, 127, 3839, 3840, 3841, 7680, 7681, n,
    ];
    let mut specs = vec![
        (0u8, 255u8),
        (0, 0),
        (255, 255),
        (0, 127),
        (128, 255),
        (99, 99),
        (220, 10),
    ];
    for _ in 0..40 {
        let a = rng.next_u8();
        let b = rng.next_u8();
        if rng.next_u8() < 20 {
            specs.push((a.max(b), a.min(b)));
        } else {
            specs.push((a.min(b), a.max(b)));
        }
    }

    for (s_idx, &(lo, hi)) in specs.iter().enumerate() {
        let jit = JitFusedFilterDotI8::compile(lo, hi).unwrap();
        let unf = UnfusedMaterializingBaseline::new(lo, hi);
        let inp = InterpretedFusedBaseline::from_range(lo, hi);
        let len = tail_lens[s_idx % tail_lens.len()];

        let f = &filter_rnd[..len];
        let x = &x_rnd[..len];
        let w = &w_rnd[..len];

        let exp = scalar_filter_dot_i8(f, x, w, lo, hi);
        assert_eq!(jit.execute(f, x, w), exp, "JIT Dot mismatch [{lo}..={hi}] len={len}");
        assert_eq!(unf.execute_dot_i8(f, x, w), exp, "Unfused Dot mismatch");
        assert_eq!(inp.execute_dot_i8(f, x, w), exp, "Interp Dot mismatch");
    }
}

#[test]
fn test_benchmark_jit_operator_fusion_vs_unfused_and_interpreted() {
    // 2,097,152 rows:
    // Phase A (`Filter + GroupBy + Sum`): 2 MiB filter + 2 MiB group + 4 MiB val_u16 = 8.0 MiB (< 10 MiB peak <= 24 MiB!)
    // Phase B (`Filter + DotI8`): drop group+val_u16 first, allocate 2 MiB x_u8 + 2 MiB w_i8 = 6.0 MiB!
    const N: usize = 2_097_152;
    let mut rng = SplitMix64::new(0xF051_0B34_2026_0002);

    let filter_u8: Vec<u8> = (0..N).map(|_| rng.next_u8()).collect();

    // ---------------- Phase A: Filter + GroupBy(64) + Sum(u16) ----------------
    {
        let group_u8: Vec<u8> = (0..N).map(|_| rng.next_u8() & 63).collect();
        let val_u16: Vec<u16> = (0..N).map(|_| rng.next_u16()).collect();
        let logical_gb_bytes = (N * (1 + 1 + 2)) as f64; // 8.00 MiB logical input per scan
        let iters = 20usize;

        // ~5% selectivity: `200..=212` (13 / 256 = 5.08%)
        let (lo, hi) = (200u8, 212u8);
        let jit_gb = JitFusedFilterGroupBySum::compile(lo, hi, 64).unwrap();
        let unf_gb = UnfusedMaterializingBaseline::new(lo, hi);
        let inp_gb = InterpretedFusedBaseline::from_range(lo, hi);

        let mut c_ref = [0u64; MAX_GROUPS];
        let mut s_ref = [0u64; MAX_GROUPS];
        scalar_filter_groupby_sum(&filter_u8, &group_u8, &val_u16, lo, hi, &mut c_ref, &mut s_ref);

        let mut c_jit = [0u64; MAX_GROUPS];
        let mut s_jit = [0u64; MAX_GROUPS];
        jit_gb.execute(&filter_u8, &group_u8, &val_u16, &mut c_jit, &mut s_jit);
        assert_eq!(c_jit, c_ref);
        assert_eq!(s_jit, s_ref);

        let t0 = Instant::now();
        for _ in 0..iters {
            c_jit.fill(0);
            s_jit.fill(0);
            jit_gb.execute(
                black_box(&filter_u8),
                black_box(&group_u8),
                black_box(&val_u16),
                &mut c_jit,
                &mut s_jit,
            );
            black_box(s_jit[0]);
        }
        let jit_gb_gbs = (logical_gb_bytes * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;

        let t1 = Instant::now();
        for _ in 0..iters {
            let mut c = [0u64; MAX_GROUPS];
            let mut s = [0u64; MAX_GROUPS];
            unf_gb.execute_groupby_sum(
                black_box(&filter_u8),
                black_box(&group_u8),
                black_box(&val_u16),
                &mut c,
                &mut s,
            );
            black_box(s[0]);
        }
        let unf_gb_gbs = (logical_gb_bytes * iters as f64) / t1.elapsed().as_secs_f64() / 1e9;

        let t2 = Instant::now();
        for _ in 0..iters {
            let mut c = [0u64; MAX_GROUPS];
            let mut s = [0u64; MAX_GROUPS];
            inp_gb.execute_groupby_sum(
                black_box(&filter_u8),
                black_box(&group_u8),
                black_box(&val_u16),
                &mut c,
                &mut s,
            );
            black_box(s[0]);
        }
        let inp_gb_gbs = (logical_gb_bytes * iters as f64) / t2.elapsed().as_secs_f64() / 1e9;

        println!("\n=== HyperRAM v3 W^X AVX2 JIT Operator Fusion (N = 2,097,152 rows) ===");
        println!(
            "  [1] Fused Filter+GroupBy(64)+Sum(u16) (~5% sel): W^X JIT={:6.2} GB/s | Unfused(Vec<u32>)={:6.2} GB/s | Interpreted={:6.2} GB/s",
            jit_gb_gbs, unf_gb_gbs, inp_gb_gbs
        );
    }

    // ---------------- Phase B: Filter + DotI8 (x_u8 * w_i8) ----------------
    {
        let x_u8: Vec<u8> = (0..N).map(|_| rng.next_u8()).collect();
        let w_i8: Vec<i8> = (0..N).map(|_| rng.next_u8() as i8).collect();
        let logical_dot_bytes = (N * 3) as f64; // 6.00 MiB logical input per scan
        let iters = 25usize;

        // ~25% selectivity: `64..=127`
        let (lo, hi) = (64u8, 127u8);
        let jit_dot = JitFusedFilterDotI8::compile(lo, hi).unwrap();
        let unf_dot = UnfusedMaterializingBaseline::new(lo, hi);
        let inp_dot = InterpretedFusedBaseline::from_range(lo, hi);

        let exp = scalar_filter_dot_i8(&filter_u8, &x_u8, &w_i8, lo, hi);
        assert_eq!(jit_dot.execute(&filter_u8, &x_u8, &w_i8), exp);
        assert_eq!(unf_dot.execute_dot_i8(&filter_u8, &x_u8, &w_i8), exp);
        assert_eq!(inp_dot.execute_dot_i8(&filter_u8, &x_u8, &w_i8), exp);

        let t0 = Instant::now();
        let mut acc0 = 0i64;
        for _ in 0..iters {
            acc0 = acc0.wrapping_add(
                jit_dot
                    .execute(black_box(&filter_u8), black_box(&x_u8), black_box(&w_i8))
                    .dot,
            );
        }
        let jit_dot_gbs = (logical_dot_bytes * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;
        black_box(acc0);

        let t1 = Instant::now();
        let mut acc1 = 0i64;
        for _ in 0..iters {
            acc1 = acc1.wrapping_add(
                unf_dot
                    .execute_dot_i8(black_box(&filter_u8), black_box(&x_u8), black_box(&w_i8))
                    .dot,
            );
        }
        let unf_dot_gbs = (logical_dot_bytes * iters as f64) / t1.elapsed().as_secs_f64() / 1e9;
        black_box(acc1);

        let t2 = Instant::now();
        let mut acc2 = 0i64;
        for _ in 0..iters {
            acc2 = acc2.wrapping_add(
                inp_dot
                    .execute_dot_i8(black_box(&filter_u8), black_box(&x_u8), black_box(&w_i8))
                    .dot,
            );
        }
        let inp_dot_gbs = (logical_dot_bytes * iters as f64) / t2.elapsed().as_secs_f64() / 1e9;
        black_box(acc2);

        println!(
            "  [2] Fused Filter+DotI8(u8*i8)        (~25% sel): W^X JIT={:6.2} GB/s | Unfused(Vec<u32>)={:6.2} GB/s | Interpreted={:6.2} GB/s",
            jit_dot_gbs, unf_dot_gbs, inp_dot_gbs
        );
    }
}
