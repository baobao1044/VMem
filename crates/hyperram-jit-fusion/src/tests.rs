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

#[test]
fn test_section_7_3_skewed_wide_range_probe_and_256bit_presence_bitmap() {
    use crate::{DomainPresence256, FilterSynopsisIndex};

    // 1. Exact 256-bit DomainPresence256 pruning on bimodal `{0, 255}` block where ZoneMap `[0, 255]` CANNOT prune!
    let bimodal = [0u8, 255, 0, 255, 0, 0, 255, 0];
    let p_bimodal = DomainPresence256::from_slice(&bimodal);
    let q_mid = DomainPresence256::from_range(50, 250);
    assert!(
        !p_bimodal.may_intersect(&q_mid),
        "256-bit presence bitmap must prune [50..=250] over {{0, 255}} in O(1)!"
    );
    let p_inside = DomainPresence256::from_slice(&[60u8, 120, 240]);
    assert!(p_inside.is_subset_of(&q_mid));

    // 2. Exact §7.3 Adversarial Skew Workload:
    //    Wide syntactic predicate `WHERE filter_u8 BETWEEN 50 AND 250` (`span = 201 >> 24`!),
    //    over 4,194,304 rows (`12.0 MiB` logical) where 99.5% of rows lie in `{0..20, 255}` (`< 0.5%` match rate),
    //    PLUS a final dense 65,536-row burst (`80%` match rate) to verify dynamic mid-scan window switching!
    const N: usize = 4_194_304;
    let mut rng = SplitMix64::new(0x7373_2026_ABCD_7777);
    let mut filter_u8 = Vec::with_capacity(N);
    let mut x_u8 = Vec::with_capacity(N);
    let mut w_i8 = Vec::with_capacity(N);

    for i in 0..N {
        let f = if i >= N - 65_536 {
            // Dense tail phase (~80% match inside [50..=250])
            50 + (rng.next_u8() % 200)
        } else if (i / 4096) % 2 == 0 {
            // Completely disjoint bimodal block `{0..15, 254..=255}` (min=0, max=255 -> ZoneMap fooled, Presence256 prunes!)
            if (rng.next_u8() & 1) == 0 {
                rng.next_u8() & 0x0F
            } else {
                254 + (rng.next_u8() & 1)
            }
        } else if i % 250 == 17 {
            // ~0.4% sparse matches inside [50..=250]
            50 + (rng.next_u8() % 201)
        } else {
            rng.next_u8() % 20
        };
        filter_u8.push(f);
        x_u8.push(rng.next_u8());
        w_i8.push(rng.next_u8() as i8);
    }

    let jit = JitFusedFilterDotI8::compile(50, 250).unwrap();
    let synopsis = FilterSynopsisIndex::build(&filter_u8, FilterSynopsisIndex::DEFAULT_BLOCK_ROWS);
    let truth = scalar_filter_dot_i8(&filter_u8, &x_u8, &w_i8, 50, 250);

    // Bit-exact across AdaptiveProbe (1T & 8T), Synopsis (1T & 8T), and explicit Branchless/Sparse entries!
    assert_eq!(jit.execute(&filter_u8, &x_u8, &w_i8), truth);
    assert_eq!(jit.execute_mt(&filter_u8, &x_u8, &w_i8, 8), truth);
    assert_eq!(
        jit.execute_with_synopsis(&filter_u8, &synopsis, &x_u8, &w_i8),
        truth
    );
    assert_eq!(
        jit.execute_with_synopsis_mt(&filter_u8, &synopsis, &x_u8, &w_i8, 8),
        truth
    );

    // Compare old §7.3 forced-branchless entry vs new AdaptiveProbe vs Synopsis+Presence256!
    let call_entry = |fn_entry: crate::RawDotJitFn| -> FusedDotResult {
        let mut out = FusedDotResult::default();
        let args = DotKernelArgs {
            filter_ptr: filter_u8.as_ptr(),
            x_ptr: x_u8.as_ptr(),
            w_ptr: w_i8.as_ptr(),
            simd_vecs: N >> 5,
            out_ptr: &mut out as *mut FusedDotResult,
        };
        unsafe { fn_entry(&args) };
        out
    };
    assert_eq!(call_entry(jit.branchless_fn_ptr()), truth);
    assert_eq!(call_entry(jit.sparse_fn_ptr()), truth);

    let iters = 20usize;
    let logical_gb = ((N * 3 * iters) as f64) / 1e9;

    let t_br = Instant::now();
    for _ in 0..iters {
        black_box(call_entry(jit.branchless_fn_ptr()));
    }
    let gbs_branchless = logical_gb / t_br.elapsed().as_secs_f64();

    let t_ad = Instant::now();
    for _ in 0..iters {
        black_box(jit.execute(black_box(&filter_u8), black_box(&x_u8), black_box(&w_i8)));
    }
    let gbs_adaptive = logical_gb / t_ad.elapsed().as_secs_f64();

    let t_syn = Instant::now();
    for _ in 0..iters {
        black_box(jit.execute_with_synopsis(
            black_box(&filter_u8),
            black_box(&synopsis),
            black_box(&x_u8),
            black_box(&w_i8),
        ));
    }
    let gbs_synopsis_1t = logical_gb / t_syn.elapsed().as_secs_f64();

    let t_syn8 = Instant::now();
    for _ in 0..iters {
        black_box(jit.execute_with_synopsis_mt(
            black_box(&filter_u8),
            black_box(&synopsis),
            black_box(&x_u8),
            black_box(&w_i8),
            8,
        ));
    }
    let gbs_synopsis_8t = logical_gb / t_syn8.elapsed().as_secs_f64();

    println!(
        "\n=== Closing §7.3 (`BETWEEN 50 AND 250` span=201, Skewed <1%): Branchless={:.2} GB/s -> AdaptiveProbe 1T={:.2} GB/s ({:.2}x) -> Presence256 1T={:.2} GB/s, 8T={:.2} GB/s ===",
        gbs_branchless,
        gbs_adaptive,
        gbs_adaptive / gbs_branchless,
        gbs_synopsis_1t,
        gbs_synopsis_8t
    );
}

#[test]
fn test_direct_varpfor_jit_groupby_above_64_groups_dot_sum_zero_aux_clickbench() {
    use crate::{
        FusedSumResult, JitVarPforFilterDotI8, JitVarPforFilterGroupBySum, JitVarPforFilterSum,
        VarPforPredicate, MAX_VARPFOR_GROUPS,
    };
    use hyperram_varpfor::VarWidthPforColumn;

    assert_eq!(
        JitVarPforFilterGroupBySum::compile(0).err(),
        Some(JitFusionError::InvalidNumGroups(0))
    );
    assert_eq!(
        JitVarPforFilterGroupBySum::compile(MAX_VARPFOR_GROUPS + 1).err(),
        Some(JitFusionError::InvalidNumGroups(MAX_VARPFOR_GROUPS + 1))
    );

    // ClickBench-modeled multi-column schema (`131,513` rows = 128 full blocks + 441-row tail block!)
    // WITH ZERO AUXILIARY PROJECTION ARRAYS:
    // - `is_refresh` (`bw == 1`)
    // - `resolution_width` (with 5120..7680 outliers)
    // - `response_time_ms` (7-bit core + 0.5% `70,000..220,000 > u16::MAX` 32-bit PFOR outliers!)
    // - `region_u8` (`0..256`, `> 64` groups!)
    // - `high_card_group_pfor` (`0..4096` + intentional out-of-range keys `5000` to test baked bounds guard!)
    // - `w_i8` signed telemetry weights
    let n = 131_513usize;
    let mut rng = SplitMix64::new(0xCB05_7777_2026_3333);
    let resolutions = [390u32, 412, 768, 1366, 1440, 1920, 2560, 3840];

    let mut is_refresh_raw = Vec::with_capacity(n);
    let mut res_width_raw = Vec::with_capacity(n);
    let mut resp_ms_raw = Vec::with_capacity(n);
    let mut region_u8 = Vec::with_capacity(n);
    let mut high_group_raw = Vec::with_capacity(n);
    let mut w_i8 = Vec::with_capacity(n);

    for i in 0..n {
        let r = rng.next_u64();
        // Make every 4th 1024-block pure refresh=1 so ZoneMap / bitmap prunes whole blocks!
        let ir = if ((i >> 10) & 3) == 2 {
            1u32
        } else if (r & 7) == 0 {
            1u32
        } else {
            0u32
        };
        let rw = if i % 250 == 0 {
            7680u32
        } else {
            resolutions[((r >> 8) & 7) as usize]
        };
        let rt = if i % 200 == 77 {
            70_000u32 + ((r >> 16) as u32 % 150_000) // > u16::MAX 32-bit outlier!
        } else {
            15u32 + (((r >> 16) as u32) & 0x7F)
        };
        let reg256 = ((r >> 32) & 0xFF) as u8;
        // Inject occasional out-of-bounds group key `5000 >= 2053` to verify W^X JIT bounds safety!
        let hg = if i % 997 == 0 {
            5000u32
        } else {
            ((r >> 40) as u32) % 2053
        };
        let weight = (((r >> 56) as i32) - 128).clamp(-120, 120) as i8;

        is_refresh_raw.push(ir);
        res_width_raw.push(rw);
        resp_ms_raw.push(rt);
        region_u8.push(reg256);
        high_group_raw.push(hg);
        w_i8.push(weight);
    }

    let is_refresh_pfor = VarWidthPforColumn::from_slice(&is_refresh_raw);
    let res_width_pfor = VarWidthPforColumn::from_slice(&res_width_raw);
    let resp_ms_pfor = VarWidthPforColumn::from_slice(&resp_ms_raw);
    let high_group_pfor = VarWidthPforColumn::from_slice(&high_group_raw);

    let preds = [
        (&is_refresh_pfor, VarPforPredicate::eq_val(0)),
        (&res_width_pfor, VarPforPredicate::ge(1920)),
    ];

    // Ground-truth scalar evaluation for CB-Q3 (`256` u8 groups AND `2053` non-power-of-2 PFOR groups!)
    let mut exp_c256 = vec![0u64; 256];
    let mut exp_s256 = vec![0u64; 256];
    let mut exp_c2053 = vec![0u64; 2053];
    let mut exp_s2053 = vec![0u64; 2053];
    let mut exp_sum = FusedSumResult::default();
    let mut exp_dot_pfor = FusedDotResult::default();
    let mut exp_dot_u8 = FusedDotResult::default();

    for i in 0..n {
        if is_refresh_raw[i] == 0 && res_width_raw[i] >= 1920 {
            let v = resp_ms_raw[i] as u64;
            let g256 = region_u8[i] as usize;
            exp_c256[g256] += 1;
            exp_s256[g256] += v;

            let gh = high_group_raw[i] as usize;
            if gh < 2053 {
                exp_c2053[gh] += 1;
                exp_s2053[gh] += v;
            }

            exp_sum.count += 1;
            exp_sum.sum += v;

            exp_dot_pfor.count += 1;
            exp_dot_pfor.dot += (resp_ms_raw[i] as i64) * (w_i8[i] as i64);

            exp_dot_u8.count += 1;
            exp_dot_u8.dot += (region_u8[i] as i64) * (w_i8[i] as i64);
        }
    }

    // 1. Direct `VarWidthPforColumn` GroupBy with `256 > 64` u8 groups (1T & 8T)
    let jit_gb256 = JitVarPforFilterGroupBySum::compile(256).unwrap();
    assert_eq!(
        jit_gb256.executable_buffer().query_protection().unwrap(),
        PAGE_EXECUTE_READ
    );
    let mut c256 = vec![0u64; 256];
    let mut s256 = vec![0u64; 256];
    jit_gb256.execute_pfor(&preds, &region_u8, &resp_ms_pfor, &mut c256, &mut s256);
    assert_eq!(c256, exp_c256);
    assert_eq!(s256, exp_s256);

    c256.fill(0);
    s256.fill(0);
    jit_gb256.execute_pfor_mt(&preds, &region_u8, &resp_ms_pfor, &mut c256, &mut s256, 8);
    assert_eq!(c256, exp_c256);
    assert_eq!(s256, exp_s256);

    // 2. All-`VarWidthPforColumn` GroupBy with `2,053 > 64` non-power-of-2 groups + out-of-bounds key guard (1T & 8T)!
    let jit_gb2053 = JitVarPforFilterGroupBySum::compile(2053).unwrap();
    let mut c2053 = vec![0u64; 2053];
    let mut s2053 = vec![0u64; 2053];
    jit_gb2053.execute_all_pfor(&preds, &high_group_pfor, &resp_ms_pfor, &mut c2053, &mut s2053);
    assert_eq!(c2053, exp_c2053);
    assert_eq!(s2053, exp_s2053);

    c2053.fill(0);
    s2053.fill(0);
    jit_gb2053.execute_all_pfor_mt(
        &preds,
        &high_group_pfor,
        &resp_ms_pfor,
        &mut c2053,
        &mut s2053,
        8,
    );
    assert_eq!(c2053, exp_c2053);
    assert_eq!(s2053, exp_s2053);

    // 3. Direct `JitVarPforFilterSum` (1T & 8T, including tautology empty-predicates homomorphic path!)
    let jit_sum = JitVarPforFilterSum::compile().unwrap();
    assert_eq!(jit_sum.execute(&preds, &resp_ms_pfor), exp_sum);
    assert_eq!(jit_sum.execute_mt(&preds, &resp_ms_pfor, 8), exp_sum);
    let full_sum = jit_sum.execute(&[], &resp_ms_pfor);
    assert_eq!(full_sum.count, n as u64);
    assert_eq!(full_sum.sum, resp_ms_pfor.sum_u64());

    // 4. Direct `JitVarPforFilterDotI8` (`u32 * i8` with 32-bit PFOR outliers AND `u8 * i8`, 1T & 8T!)
    let jit_vdot = JitVarPforFilterDotI8::compile().unwrap();
    assert_eq!(
        jit_vdot.execute_pfor(&preds, &resp_ms_pfor, &w_i8),
        exp_dot_pfor
    );
    assert_eq!(
        jit_vdot.execute_pfor_mt(&preds, &resp_ms_pfor, &w_i8, 8),
        exp_dot_pfor
    );
    assert_eq!(
        jit_vdot.execute_u8(&preds, &region_u8, &w_i8),
        exp_dot_u8
    );
    assert_eq!(
        jit_vdot.execute_u8_mt(&preds, &region_u8, &w_i8, 8),
        exp_dot_u8
    );

    // 5. Also verify `Ne` (`AdvEngineID != 0`) predicate parity AND `threads > MAX_POOL_TASKS` (`300` threads on `300+` blocks)!
    let ne_res = jit_sum.execute(&[(&is_refresh_pfor, VarPforPredicate::ne_val(0))], &resp_ms_pfor);
    let exp_ne_cnt = is_refresh_raw.iter().filter(|&&x| x != 0).count() as u64;
    assert_eq!(ne_res.count, exp_ne_cnt);

    let big_n = 300 * 1024 + 19;
    let big_val_raw: Vec<u32> = (0..big_n).map(|i| (i as u32 % 50) + 1).collect();
    let big_grp_u8: Vec<u8> = (0..big_n).map(|i| (i & 255) as u8).collect();
    let big_val_pfor = VarWidthPforColumn::from_slice(&big_val_raw);
    let mut c_big_1t = vec![0u64; 256];
    let mut s_big_1t = vec![0u64; 256];
    let mut c_big_300t = vec![0u64; 256];
    let mut s_big_300t = vec![0u64; 256];
    jit_gb256.execute_pfor(&[], &big_grp_u8, &big_val_pfor, &mut c_big_1t, &mut s_big_1t);
    jit_gb256.execute_pfor_mt(&[], &big_grp_u8, &big_val_pfor, &mut c_big_300t, &mut s_big_300t, 300);
    assert_eq!(c_big_300t, c_big_1t, "threads=300 must not drop blocks > 256!");
    assert_eq!(s_big_300t, s_big_1t, "threads=300 sums must match 1T!");
}

#[test]
fn test_fusion_evex_bytes_and_cpuid_guards() {
    use crate::{EvexCapabilities, Gpr, Opmask, X64Assembler, Zmm};

    let mut asm = X64Assembler::new();
    asm.evex_vpdpbusd_rr(Zmm::Zmm0, Zmm::Zmm1, Zmm::Zmm2);
    asm.evex_vpdpbusd_masked(Zmm::Zmm31, Opmask::K3, true, Zmm::Zmm16, Zmm::Zmm8);
    asm.evex_vpopcntq_rr(Zmm::Zmm17, Zmm::Zmm28);
    asm.evex_vpopcntd_rr(Zmm::Zmm4, Zmm::Zmm5);
    asm.evex_vpermb_rr(Zmm::Zmm20, Zmm::Zmm21, Zmm::Zmm22);
    asm.evex_vmovdqu32_load(Zmm::Zmm0, Gpr::R12, 0);
    asm.evex_vmovdqu32_load(Zmm::Zmm0, Gpr::R13, 0);
    asm.evex_vpsadbw_rr(Zmm::Zmm15, Zmm::Zmm16, Zmm::Zmm31);
    asm.ret();

    assert_eq!(
        asm.check_evex_support_against(EvexCapabilities {
            avx512f: true,
            avx512bw: false,
            avx512vnni: true,
            avx512vpopcntdq: true,
            avx512vbmi: true,
        }),
        Err(JitFusionError::Avx512Unsupported("avx512bw"))
    );
    assert_eq!(
        asm.check_evex_support_against(EvexCapabilities {
            avx512f: true,
            avx512bw: true,
            avx512vnni: false,
            avx512vpopcntdq: true,
            avx512vbmi: true,
        }),
        Err(JitFusionError::Avx512Unsupported("avx512vnni"))
    );

    let (bytes, len) = asm.encode_unsealed().unwrap();
    assert_eq!(
        &bytes[..len],
        &[
            0x62, 0xF2, 0x75, 0x48, 0x50, 0xC2,
            0x62, 0x42, 0x7D, 0xC3, 0x50, 0xF8,
            0x62, 0x82, 0xFD, 0x48, 0x55, 0xCC,
            0x62, 0xF2, 0x7D, 0x48, 0x55, 0xE5,
            0x62, 0xA2, 0x55, 0x40, 0x8D, 0xE6,
            0x62, 0xD1, 0x7E, 0x48, 0x6F, 0x04, 0x24,
            0x62, 0xD1, 0x7E, 0x48, 0x6F, 0x45, 0x00,
            0x62, 0x11, 0x7D, 0x40, 0xF6, 0xFF,
            0xC3,
        ]
    );

    // Regression: `clear_lowest_bit_gpr32` on `Gpr::R12` (`rm=4` -> mandatory SIB 0x24) live W^X test!
    let mut r12_asm = X64Assembler::new();
    let frame = r12_asm.emit_win64_prologue(&[Gpr::R12], &[]);
    r12_asm.mov_gpr64(Gpr::R12, Gpr::Rcx);
    r12_asm.clear_lowest_bit_gpr32(Gpr::R12, Gpr::Rax);
    r12_asm.mov_gpr64(Gpr::Rax, Gpr::R12);
    r12_asm.emit_win64_epilogue(&frame);
    let r12_exec = r12_asm.finalize().unwrap();
    let r12_fn: unsafe extern "win64" fn(u64) -> u64 = unsafe { r12_exec.as_fn() };
    assert_eq!(unsafe { r12_fn(0b1011_0100) }, 0b1011_0000);
    assert_eq!(unsafe { r12_fn(0b0000_1000) }, 0);
}
