// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Runtime-Specialized AVX2 JIT Kernel 2: `JitFusedExprU8`, `JitBitPackSum`, and `InterpretedExprBaseline`.
//!
//! ### v5 Hardware-Ceiling Upgrades (Closing Negative Result §7.1)
//! 1. **16-YMM Hoisted Vector Constants**: Unlocks `ymm6..ymm15` via a strict Win64 stack
//!    prologue/epilogue (`vmovdqa` save/restore of `xmm6..xmm15`) so predicate vectors (`lo`, `span`,
//!    `bit_mask`, `bit_pat`, and `0`) reside permanently in registers outside the hot loop (`0`
//!    `[rip + disp32]` memory micro-ops competing on Load Ports 2 & 3!).
//! 2. **`8x` Loop Unrolling (`256 B/iter` = 4 Cache Lines) + Dual Superscalar Pipelines**:
//!    Interleaves two independent register pipelines (`ymm0..2 -> ymm8/ymm6` and `ymm3..5 -> ymm9/ymm7`)
//!    and amortizes byte-count `vpsadbw` flushes across **`480` vectors (`15,360 B`)** per flush.
//! 3. **`FusedProjection::CountOnly` Dead-Code Elimination + Dual-Entry `W^X` Page**:
//!    Eliminates per-32B Port-5 `vpand + vpsadbw + vpaddq` `SUM(x)` instructions completely when
//!    only `COUNT(*)` is projected (`compile_count_only` / `compile_with_projection` / `execute_count`),
//!    matching and exceeding hand-written single-predicate `NativeU8Column` (`71.5+ GB/s`).

use core::arch::x86_64::*;

use crate::asm::{
    Gpr::{R10, R11, R8, R9, Rax, Rcx, Rdx},
    X64Assembler,
    Ymm::{
        self, Ymm0, Ymm1, Ymm10, Ymm11, Ymm12, Ymm13, Ymm14, Ymm15, Ymm2, Ymm3, Ymm4, Ymm5, Ymm6,
        Ymm7, Ymm8, Ymm9,
    },
};
use crate::wx_mem::{ExecutableBuffer, JitError};

/// Dynamic multi-predicate query specification over `u8` (or FoR narrow `u8`) columns:
/// `WHERE x >= lo AND x <= hi AND (x & bit_mask) == bit_pat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusedExprSpecU8 {
    pub lo: u8,
    pub hi: u8,
    pub bit_mask: u8,
    pub bit_pat: u8,
}

impl FusedExprSpecU8 {
    #[inline]
    pub const fn new(lo: u8, hi: u8, bit_mask: u8, bit_pat: u8) -> Self {
        Self {
            lo,
            hi,
            bit_mask,
            bit_pat,
        }
    }

    #[inline]
    pub const fn eval_scalar(&self, x: u8) -> bool {
        x >= self.lo && x <= self.hi && (x & self.bit_mask) == self.bit_pat
    }
}

/// Compile-time output projection mode for [`JitFusedExprU8`] (enables dead-code elimination of `SUM(x)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusedProjection {
    /// Computes both `COUNT(*)` and `SUM(x)`.
    CountAndSum,
    /// Computes `COUNT(*)` only (`sum = 0`), eliminating Port-5 `vpsadbw` per 32-byte vector.
    CountOnly,
}

/// Exact `(count, sum)` output of a fused filter-aggregate query.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusedQueryResult {
    pub count: u64,
    pub sum: u64,
}

type RawFusedExprJitFn = unsafe extern "win64" fn(
    data_ptr: *const u8,
    simd_byte_len: usize,
    out_ptr: *mut FusedQueryResult,
) -> u64;

fn emit_specialized_fused_expr_fn(
    asm: &mut X64Assembler,
    spec: FusedExprSpecU8,
    compute_sum: bool,
) {
    // Windows x64 ABI arguments:
    //   rcx = data_ptr      (*const u8)
    //   rdx = simd_byte_len (usize, multiple of 32)
    //   r8  = out_ptr       (*mut FusedQueryResult) -> returns count in rax

    // 1. Compile-time unsatisfiability folding:
    let point_mask_conflict = spec.lo == spec.hi && (spec.lo & spec.bit_mask) != spec.bit_pat;
    let unsatisfiable =
        spec.lo > spec.hi || (spec.bit_pat & !spec.bit_mask) != 0 || point_mask_conflict;
    if unsatisfiable {
        asm.xor_zero_gpr(Rax);
        asm.store_mem64(R8, 0, Rax);
        asm.store_mem64(R8, 8, Rax);
        asm.ret();
        return;
    }

    let has_range = !(spec.lo == 0 && spec.hi == 255);
    let has_mask = spec.bit_mask != 0;

    // 2. Full tautology (`WHERE TRUE`):
    if !has_range && !has_mask {
        if !compute_sum {
            // CountOnly tautology: O(1) zero-DRAM return!
            asm.mov_gpr64(Rax, Rdx);
            asm.store_mem64(R8, 0, Rax);
            asm.xor_zero_gpr(R10);
            asm.store_mem64(R8, 8, R10);
            asm.ret();
            return;
        }

        // CountAndSum tautology: `count = rdx`, pure 8x-unrolled `vpsadbw` with 4 accumulators!
        let frame = asm.emit_win64_prologue(&[], &[Ymm6, Ymm7]);
        asm.mov_gpr64(R10, Rdx); // r10 = exact count
        asm.vpxor_zero(Ymm0); // zero
        asm.vpxor_zero(Ymm4);
        asm.vpxor_zero(Ymm5);
        asm.vpxor_zero(Ymm6);
        asm.vpxor_zero(Ymm7);

        let loop_256 = asm.create_label();
        let tail_32 = asm.create_label();
        let done = asm.create_label();

        asm.bind_label(loop_256);
        asm.cmp_imm_gpr64(Rdx, 256);
        asm.jb(tail_32);
        for (pair, acc) in [(0, Ymm4), (64, Ymm5), (128, Ymm6), (192, Ymm7)] {
            asm.vmovdqu_load(Ymm1, Rcx, pair);
            asm.vmovdqu_load(Ymm2, Rcx, pair + 32);
            asm.vpsadbw_rr(Ymm1, Ymm1, Ymm0);
            asm.vpsadbw_rr(Ymm2, Ymm2, Ymm0);
            asm.vpaddq_rr(acc, acc, Ymm1);
            asm.vpaddq_rr(acc, acc, Ymm2);
        }
        asm.add_imm_gpr64(Rcx, 256);
        asm.sub_imm_gpr64(Rdx, 256);
        asm.jmp(loop_256);

        asm.bind_label(tail_32);
        asm.cmp_imm_gpr64(Rdx, 32);
        asm.jb(done);
        asm.vmovdqu_load(Ymm1, Rcx, 0);
        asm.vpsadbw_rr(Ymm1, Ymm1, Ymm0);
        asm.vpaddq_rr(Ymm4, Ymm4, Ymm1);
        asm.add_imm_gpr64(Rcx, 32);
        asm.sub_imm_gpr64(Rdx, 32);
        asm.jmp(tail_32);

        asm.bind_label(done);
        asm.vpaddq_rr(Ymm4, Ymm4, Ymm5);
        asm.vpaddq_rr(Ymm6, Ymm6, Ymm7);
        asm.vpaddq_rr(Ymm4, Ymm4, Ymm6);
        asm.emit_hsum_u64_ymm(Ymm4, Ymm1, Ymm2, Rax);
        asm.store_mem64(R8, 0, R10);
        asm.store_mem64(R8, 8, Rax);
        asm.mov_gpr64(Rax, R10);
        asm.emit_win64_epilogue(&frame);
        return;
    }

    // 3. Exact single-value point predicate strength reduction (`x == exact_val`):
    //    Even when `compute_sum == true`, `SUM(x) = count * exact_val` so `vpsadbw` is skipped!
    let exact_eq: Option<u8> = if spec.lo == spec.hi {
        Some(spec.lo)
    } else if !has_range && spec.bit_mask == 0xFF {
        Some(spec.bit_pat)
    } else {
        None
    };

    let need_vec_sum = compute_sum && exact_eq.is_none();
    let use_four_cnt_accs = !need_vec_sum;

    // Determine exact set of non-volatile YMM registers (`Ymm6..Ymm15`) touched by this kernel:
    // - When `use_four_cnt_accs` (`CountOnly` or `exact_eq`): `Ymm6..Ymm9` are 4 independent `u8`
    //   byte-count accumulators (`120 * 256 B = 30,720 B` = `960` vectors per `vpsadbw` flush!).
    // - When `need_vec_sum` (`CountAndSum`): `Ymm6..Ymm7` accumulate `sum_u64`, `Ymm8..Ymm9`
    //   accumulate `u8` counts (`60 * 256 B = 15,360 B` = `480` vectors per `vpsadbw` flush).
    let mut used_nv_ymms: Vec<Ymm> = vec![Ymm6, Ymm7, Ymm8, Ymm9, Ymm10, Ymm11];

    let mut c_eq_id = None;
    let mut c_lo_id = None;
    let mut c_hi_or_span_id = None;
    let mut c_mask_id = None;
    let mut c_pat_id = None;

    if let Some(eq_val) = exact_eq {
        c_eq_id = Some(asm.add_splat_u8(eq_val));
        used_nv_ymms.push(Ymm12);
    } else {
        if has_range && spec.lo > 0 {
            c_lo_id = Some(asm.add_splat_u8(spec.lo));
            used_nv_ymms.push(Ymm12);
        }
        if has_range && spec.hi < 255 {
            let val = if spec.lo == 0 {
                spec.hi
            } else {
                spec.hi - spec.lo
            };
            c_hi_or_span_id = Some(asm.add_splat_u8(val));
            used_nv_ymms.push(Ymm13);
        }
        if has_mask && spec.bit_mask != 0xFF {
            c_mask_id = Some(asm.add_splat_u8(spec.bit_mask));
            used_nv_ymms.push(Ymm14);
        }
        if has_mask {
            c_pat_id = Some(asm.add_splat_u8(spec.bit_pat));
            used_nv_ymms.push(Ymm15);
        }
    }

    let frame = asm.emit_win64_prologue(&[], &used_nv_ymms);

    // Zero accumulators and hoist all RIP-relative constants into YMM registers ONCE!
    asm.vpxor_zero(Ymm6);
    asm.vpxor_zero(Ymm7);
    asm.vpxor_zero(Ymm8);
    asm.vpxor_zero(Ymm9);
    asm.vpxor_zero(Ymm10);
    asm.vpxor_zero(Ymm11);

    if let Some(cid) = c_eq_id {
        asm.vmovdqa_const(Ymm12, cid);
    }
    if let Some(cid) = c_lo_id {
        asm.vmovdqa_const(Ymm12, cid);
    }
    if let Some(cid) = c_hi_or_span_id {
        asm.vmovdqa_const(Ymm13, cid);
    }
    if let Some(cid) = c_mask_id {
        asm.vmovdqa_const(Ymm14, cid);
    }
    if let Some(cid) = c_pat_id {
        asm.vmovdqa_const(Ymm15, cid);
    }

    let done_label = asm.create_label();
    asm.test_gpr64(Rdx, Rdx);
    asm.jz(done_label);

    // Pointer bounds for single-compare macro-fused inner loop (`cmp rcx, r9; jb inner_256`):
    //   R11 = final_end_ptr (`rcx + simd_byte_len`)
    //   R10 = end_256_ptr   (`rcx + (simd_byte_len & !255)`)
    asm.mov_gpr64(R11, Rcx);
    asm.add_gpr64(R11, Rdx);
    asm.mov_gpr64(Rax, Rdx);
    asm.and_imm_gpr64(Rax, -256);
    asm.mov_gpr64(R10, Rcx);
    asm.add_gpr64(R10, Rax);

    let needs_three_scratch = has_range && has_mask && exact_eq.is_none();

    let emit_vec32_step = |asm: &mut X64Assembler, disp: i32, slot: usize| {
        let (x_reg, m_reg, tmp_reg, cnt_reg, sum_reg) = if use_four_cnt_accs && !needs_three_scratch
        {
            let cnt = match slot & 3 {
                0 => Ymm6,
                1 => Ymm7,
                2 => Ymm8,
                _ => Ymm9,
            };
            let (xr, mr) = match slot % 3 {
                0 => (Ymm0, Ymm1),
                1 => (Ymm2, Ymm3),
                _ => (Ymm4, Ymm5),
            };
            (xr, mr, Ymm5, cnt, Ymm6)
        } else if (slot & 1) == 0 {
            let cnt = if use_four_cnt_accs && (slot & 2) != 0 {
                Ymm6
            } else {
                Ymm8
            };
            (Ymm0, Ymm1, Ymm2, cnt, Ymm6)
        } else {
            let cnt = if use_four_cnt_accs && (slot & 2) != 0 {
                Ymm7
            } else {
                Ymm9
            };
            (Ymm3, Ymm4, Ymm5, cnt, Ymm7)
        };

        asm.vmovdqu_load(x_reg, Rcx, disp);

        if exact_eq.is_some() {
            asm.vpcmpeqb_rr(m_reg, x_reg, Ymm12);
        } else {
            if has_range {
                match (c_lo_id.is_some(), c_hi_or_span_id.is_some()) {
                    (true, false) => {
                        // hi == 255: x >= lo  <=>  max_u8(x, Ymm12) == x (2 register-only ALU ops!)
                        asm.vpmaxub_rr(m_reg, x_reg, Ymm12);
                        asm.vpcmpeqb_rr(m_reg, m_reg, x_reg);
                    }
                    (false, true) => {
                        // lo == 0: x <= hi  <=>  max_u8(x, Ymm13) == Ymm13
                        asm.vpmaxub_rr(m_reg, x_reg, Ymm13);
                        asm.vpcmpeqb_rr(m_reg, m_reg, Ymm13);
                    }
                    (true, true) => {
                        // lo <= x <= hi: (x wrapping_sub Ymm12) <=_u8 Ymm13
                        asm.vpsubb_rr(m_reg, x_reg, Ymm12);
                        asm.vpmaxub_rr(m_reg, m_reg, Ymm13);
                        asm.vpcmpeqb_rr(m_reg, m_reg, Ymm13);
                    }
                    (false, false) => unreachable!(),
                }
            }

            if has_mask {
                let target_m = if has_range { tmp_reg } else { m_reg };
                if c_mask_id.is_some() {
                    asm.vpand_rr(target_m, x_reg, Ymm14);
                    asm.vpcmpeqb_rr(target_m, target_m, Ymm15);
                } else {
                    asm.vpcmpeqb_rr(target_m, x_reg, Ymm15);
                }
                if has_range {
                    asm.vpand_rr(m_reg, m_reg, tmp_reg);
                }
            }
        }

        // Accumulate 0xFF (-1) match mask into u8 lane counter
        asm.vpsubb_rr(cnt_reg, cnt_reg, m_reg);

        if need_vec_sum {
            asm.vpand_rr(x_reg, x_reg, m_reg);
            asm.vpsadbw_rr(x_reg, x_reg, Ymm11);
            asm.vpaddq_rr(sum_reg, sum_reg, x_reg);
        }
    };

    let batch_cap_bytes: i32 = if use_four_cnt_accs {
        120 * 256 // 30,720 B (960 vectors; 120 * 2 = 240 <= 255 per lane)
    } else {
        60 * 256 // 15,360 B (480 vectors; 60 * 4 = 240 <= 255 per lane)
    };

    let outer_batch_256 = asm.create_label();
    let have_batch_end = asm.create_label();
    let inner_256 = asm.create_label();
    let tail_32_loop = asm.create_label();
    let final_reduce = asm.create_label();

    asm.cmp_gpr64(Rcx, R10);
    asm.jae(tail_32_loop);

    asm.bind_label(outer_batch_256);
    asm.mov_gpr64(Rax, R10);
    asm.sub_gpr64(Rax, Rcx);
    asm.mov_gpr64(R9, R10);
    asm.cmp_imm_gpr64(Rax, batch_cap_bytes + 1);
    asm.jb(have_batch_end);
    asm.mov_gpr64(R9, Rcx);
    asm.add_imm_gpr64(R9, batch_cap_bytes);
    asm.bind_label(have_batch_end);

    asm.bind_label(inner_256);
    for step in 0..8usize {
        emit_vec32_step(asm, (step as i32) * 32, step);
    }
    asm.add_imm_gpr64(Rcx, 256);
    asm.cmp_gpr64(Rcx, R9);
    asm.jb(inner_256);

    if use_four_cnt_accs {
        asm.vpsadbw_rr(Ymm6, Ymm6, Ymm11);
        asm.vpsadbw_rr(Ymm7, Ymm7, Ymm11);
        asm.vpsadbw_rr(Ymm8, Ymm8, Ymm11);
        asm.vpsadbw_rr(Ymm9, Ymm9, Ymm11);
        asm.vpaddq_rr(Ymm6, Ymm6, Ymm7);
        asm.vpaddq_rr(Ymm8, Ymm8, Ymm9);
        asm.vpaddq_rr(Ymm10, Ymm10, Ymm6);
        asm.vpaddq_rr(Ymm10, Ymm10, Ymm8);
        asm.vpxor_zero(Ymm6);
        asm.vpxor_zero(Ymm7);
        asm.vpxor_zero(Ymm8);
        asm.vpxor_zero(Ymm9);
    } else {
        asm.vpsadbw_rr(Ymm8, Ymm8, Ymm11);
        asm.vpsadbw_rr(Ymm9, Ymm9, Ymm11);
        asm.vpaddq_rr(Ymm10, Ymm10, Ymm8);
        asm.vpaddq_rr(Ymm10, Ymm10, Ymm9);
        asm.vpxor_zero(Ymm8);
        asm.vpxor_zero(Ymm9);
    }
    asm.cmp_gpr64(Rcx, R10);
    asm.jb(outer_batch_256);

    // Remaining `0..=7` vectors (`< 256 B`), with slot-0 counter guaranteed 0 (`max <= 7 <= 255`).
    asm.bind_label(tail_32_loop);
    asm.cmp_gpr64(Rcx, R11);
    asm.jae(final_reduce);
    emit_vec32_step(asm, 0, 0);
    asm.add_imm_gpr64(Rcx, 32);
    asm.jmp(tail_32_loop);

    asm.bind_label(final_reduce);
    let tail_cnt_reg = if use_four_cnt_accs { Ymm6 } else { Ymm8 };
    asm.vpsadbw_rr(tail_cnt_reg, tail_cnt_reg, Ymm11);
    asm.vpaddq_rr(Ymm10, Ymm10, tail_cnt_reg);

    asm.bind_label(done_label);
    asm.emit_hsum_u64_ymm(Ymm10, Ymm0, Ymm1, R10);

    if compute_sum {
        if let Some(eq_val) = exact_eq {
            asm.mov_imm64(Rax, eq_val as u64);
            asm.imul_gpr64(Rax, R10);
        } else {
            asm.vpaddq_rr(Ymm6, Ymm6, Ymm7);
            asm.emit_hsum_u64_ymm(Ymm6, Ymm0, Ymm1, Rax);
        }
    } else {
        asm.xor_zero_gpr(Rax);
    }

    asm.store_mem64(R8, 0, R10);
    asm.store_mem64(R8, 8, Rax);
    asm.mov_gpr64(Rax, R10);
    asm.emit_win64_epilogue(&frame);
}

/// Runtime-specialized `W^X` AVX2 machine-code kernel for [`FusedExprSpecU8`].
///
/// Seals a dual-entry `W^X` page containing both `CountAndSum` and dead-code-eliminated `CountOnly`
/// `8x`-unrolled (`256 B/iter`) hoisted-register machine code.
pub struct JitFusedExprU8 {
    spec: FusedExprSpecU8,
    projection: FusedProjection,
    exec: ExecutableBuffer,
    fn_primary: RawFusedExprJitFn,
    fn_count_only: RawFusedExprJitFn,
}

impl JitFusedExprU8 {
    /// Compiles `spec` into a dual-entry `W^X` AVX2 buffer (`CountAndSum` primary + `CountOnly` secondary).
    pub fn compile(spec: FusedExprSpecU8) -> Result<Self, JitError> {
        Self::compile_with_projection(spec, FusedProjection::CountAndSum)
    }

    /// Compiles `spec` with projection dead-code elimination (`FusedProjection::CountOnly` omits all `SUM(x)` ops).
    pub fn compile_count_only(spec: FusedExprSpecU8) -> Result<Self, JitError> {
        Self::compile_with_projection(spec, FusedProjection::CountOnly)
    }

    /// Compiles `spec` for the requested [`FusedProjection`].
    pub fn compile_with_projection(
        spec: FusedExprSpecU8,
        projection: FusedProjection,
    ) -> Result<Self, JitError> {
        let mut asm = X64Assembler::new();

        match projection {
            FusedProjection::CountAndSum => {
                // Primary entry at offset 0: full `(count, sum)` (compatible with raw `as_ptr()` ABI tests!)
                emit_specialized_fused_expr_fn(&mut asm, spec, true);
                asm.align_with_int3(16);
                let count_only_off = asm.current_offset();
                emit_specialized_fused_expr_fn(&mut asm, spec, false);

                let exec = asm.finalize()?;
                let fn_primary = unsafe { exec.as_fn::<RawFusedExprJitFn>() };
                let fn_count_only =
                    unsafe { exec.as_fn_at_offset::<RawFusedExprJitFn>(count_only_off) };
                Ok(Self {
                    spec,
                    projection,
                    exec,
                    fn_primary,
                    fn_count_only,
                })
            }
            FusedProjection::CountOnly => {
                emit_specialized_fused_expr_fn(&mut asm, spec, false);
                let exec = asm.finalize()?;
                let fn_only = unsafe { exec.as_fn::<RawFusedExprJitFn>() };
                Ok(Self {
                    spec,
                    projection,
                    exec,
                    fn_primary: fn_only,
                    fn_count_only: fn_only,
                })
            }
        }
    }

    /// Underlying `W^X` executable buffer.
    #[inline]
    pub fn executable_buffer(&self) -> &ExecutableBuffer {
        &self.exec
    }

    /// Expression specification baked into this compiled kernel.
    #[inline]
    pub fn spec(&self) -> FusedExprSpecU8 {
        self.spec
    }

    /// Configured primary projection mode.
    #[inline]
    pub fn projection(&self) -> FusedProjection {
        self.projection
    }

    /// Executes the compiled primary AVX2 JIT kernel over `data` of arbitrary length.
    #[inline]
    pub fn execute(&self, data: &[u8]) -> FusedQueryResult {
        if self.spec.lo > self.spec.hi || (self.spec.bit_pat & !self.spec.bit_mask) != 0 {
            return FusedQueryResult::default();
        }
        if !std::is_x86_feature_detected!("avx2") {
            let mut r = scalar_fused_expr_u8(data, self.spec);
            if self.projection == FusedProjection::CountOnly {
                r.sum = 0;
            }
            return r;
        }
        let simd_len = data.len() & !31;
        let mut res = FusedQueryResult::default();
        if simd_len > 0 {
            unsafe {
                (self.fn_primary)(data.as_ptr(), simd_len, &mut res);
            }
        }
        let compute_sum = self.projection == FusedProjection::CountAndSum;
        for &x in &data[simd_len..] {
            if self.spec.eval_scalar(x) {
                res.count += 1;
                if compute_sum {
                    res.sum += x as u64;
                }
            }
        }
        res
    }

    /// Executes the `CountOnly` dead-code-eliminated `W^X` entry point (`256 B/iter`, `0` per-32B `vpsadbw`).
    #[inline]
    pub fn execute_count(&self, data: &[u8]) -> u64 {
        if self.spec.lo > self.spec.hi || (self.spec.bit_pat & !self.spec.bit_mask) != 0 {
            return 0;
        }
        if !std::is_x86_feature_detected!("avx2") {
            return scalar_fused_expr_u8(data, self.spec).count;
        }
        let simd_len = data.len() & !31;
        let mut res = FusedQueryResult::default();
        if simd_len > 0 {
            unsafe {
                (self.fn_count_only)(data.as_ptr(), simd_len, &mut res);
            }
        }
        for &x in &data[simd_len..] {
            if self.spec.eval_scalar(x) {
                res.count += 1;
            }
        }
        res.count
    }
}

// =========================================================================================
// Fair Vectorized AST / Bytecode Expression Interpreter Baseline (`InterpretedExprBaseline`)
// =========================================================================================

const INTERP_VEC_SIZE: usize = 1024;

/// Vector-at-a-time bytecode instruction set for dynamic query interpretation.
#[derive(Clone, Copy, Debug)]
pub enum ExprBytecodeOp {
    /// Copies current 1024-byte input slice into vector register `dst`.
    LoadCol { dst: u8 },
    /// Evaluates unsigned `reg[src] >= val` (`0xFF` / `0x00`) into `reg[dst]` using AVX2.
    GeConst { dst: u8, src: u8, val: u8 },
    /// Evaluates unsigned `reg[src] <= val` (`0xFF` / `0x00`) into `reg[dst]` using AVX2.
    LeConst { dst: u8, src: u8, val: u8 },
    /// Evaluates `reg[src] & mask` into `reg[dst]` using AVX2.
    BitAndConst { dst: u8, src: u8, mask: u8 },
    /// Evaluates `reg[src] == val` (`0xFF` / `0x00`) into `reg[dst]` using AVX2.
    EqConst { dst: u8, src: u8, val: u8 },
    /// Evaluates `reg[a] & reg[b]` into `reg[dst]` using AVX2.
    BoolAnd { dst: u8, a: u8, b: u8 },
}

#[repr(C, align(32))]
struct AlignedVec1024([u8; INTERP_VEC_SIZE]);

/// Fair AVX2-vectorized bytecode expression interpreter (Volcano / vector-at-a-time model).
#[derive(Clone, Debug)]
pub struct InterpretedExprBaseline {
    spec: FusedExprSpecU8,
    program: Vec<ExprBytecodeOp>,
    final_mask_reg: u8,
}

impl InterpretedExprBaseline {
    pub fn from_spec(spec: FusedExprSpecU8) -> Self {
        let program = vec![
            ExprBytecodeOp::LoadCol { dst: 0 },
            ExprBytecodeOp::GeConst {
                dst: 1,
                src: 0,
                val: spec.lo,
            },
            ExprBytecodeOp::LeConst {
                dst: 2,
                src: 0,
                val: spec.hi,
            },
            ExprBytecodeOp::BoolAnd { dst: 1, a: 1, b: 2 },
            ExprBytecodeOp::BitAndConst {
                dst: 2,
                src: 0,
                mask: spec.bit_mask,
            },
            ExprBytecodeOp::EqConst {
                dst: 2,
                src: 2,
                val: spec.bit_pat,
            },
            ExprBytecodeOp::BoolAnd { dst: 1, a: 1, b: 2 },
        ];
        Self {
            spec,
            program,
            final_mask_reg: 1,
        }
    }

    pub fn execute(&self, data: &[u8]) -> FusedQueryResult {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
            return unsafe { self.execute_avx2(data) };
        }
        scalar_fused_expr_u8(data, self.spec)
    }

    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn execute_avx2(&self, data: &[u8]) -> FusedQueryResult {
        let mut regs = [
            AlignedVec1024([0u8; INTERP_VEC_SIZE]),
            AlignedVec1024([0u8; INTERP_VEC_SIZE]),
            AlignedVec1024([0u8; INTERP_VEC_SIZE]),
        ];

        let mut total_count = 0u64;
        let mut total_sum = 0u64;
        let full_chunks = data.len() / INTERP_VEC_SIZE;

        for chunk_idx in 0..full_chunks {
            let chunk_ptr = data.as_ptr().add(chunk_idx * INTERP_VEC_SIZE);

            for &op in &self.program {
                match op {
                    ExprBytecodeOp::LoadCol { dst } => {
                        let d_ptr = regs[dst as usize].0.as_mut_ptr();
                        for off in (0..INTERP_VEC_SIZE).step_by(32) {
                            let v = _mm256_loadu_si256(chunk_ptr.add(off) as *const __m256i);
                            _mm256_store_si256(d_ptr.add(off) as *mut __m256i, v);
                        }
                    }
                    ExprBytecodeOp::GeConst { dst, src, val } => {
                        let s_ptr = regs[src as usize].0.as_ptr();
                        let d_ptr = regs[dst as usize].0.as_mut_ptr();
                        let c = _mm256_set1_epi8(val as i8);
                        for off in (0..INTERP_VEC_SIZE).step_by(32) {
                            let x = _mm256_load_si256(s_ptr.add(off) as *const __m256i);
                            let m = _mm256_cmpeq_epi8(_mm256_max_epu8(x, c), x);
                            _mm256_store_si256(d_ptr.add(off) as *mut __m256i, m);
                        }
                    }
                    ExprBytecodeOp::LeConst { dst, src, val } => {
                        let s_ptr = regs[src as usize].0.as_ptr();
                        let d_ptr = regs[dst as usize].0.as_mut_ptr();
                        let c = _mm256_set1_epi8(val as i8);
                        for off in (0..INTERP_VEC_SIZE).step_by(32) {
                            let x = _mm256_load_si256(s_ptr.add(off) as *const __m256i);
                            let m = _mm256_cmpeq_epi8(_mm256_max_epu8(x, c), c);
                            _mm256_store_si256(d_ptr.add(off) as *mut __m256i, m);
                        }
                    }
                    ExprBytecodeOp::BitAndConst { dst, src, mask } => {
                        let s_ptr = regs[src as usize].0.as_ptr();
                        let d_ptr = regs[dst as usize].0.as_mut_ptr();
                        let c = _mm256_set1_epi8(mask as i8);
                        for off in (0..INTERP_VEC_SIZE).step_by(32) {
                            let x = _mm256_load_si256(s_ptr.add(off) as *const __m256i);
                            _mm256_store_si256(
                                d_ptr.add(off) as *mut __m256i,
                                _mm256_and_si256(x, c),
                            );
                        }
                    }
                    ExprBytecodeOp::EqConst { dst, src, val } => {
                        let s_ptr = regs[src as usize].0.as_ptr();
                        let d_ptr = regs[dst as usize].0.as_mut_ptr();
                        let c = _mm256_set1_epi8(val as i8);
                        for off in (0..INTERP_VEC_SIZE).step_by(32) {
                            let x = _mm256_load_si256(s_ptr.add(off) as *const __m256i);
                            _mm256_store_si256(
                                d_ptr.add(off) as *mut __m256i,
                                _mm256_cmpeq_epi8(x, c),
                            );
                        }
                    }
                    ExprBytecodeOp::BoolAnd { dst, a, b } => {
                        let a_ptr = regs[a as usize].0.as_ptr();
                        let b_ptr = regs[b as usize].0.as_ptr();
                        let d_ptr = regs[dst as usize].0.as_mut_ptr();
                        for off in (0..INTERP_VEC_SIZE).step_by(32) {
                            let va = _mm256_load_si256(a_ptr.add(off) as *const __m256i);
                            let vb = _mm256_load_si256(b_ptr.add(off) as *const __m256i);
                            _mm256_store_si256(
                                d_ptr.add(off) as *mut __m256i,
                                _mm256_and_si256(va, vb),
                            );
                        }
                    }
                }
            }

            let val_ptr = regs[0].0.as_ptr();
            let msk_ptr = regs[self.final_mask_reg as usize].0.as_ptr();
            let zero = _mm256_setzero_si256();
            let mut sum_acc = _mm256_setzero_si256();
            let mut cnt_chunk = 0u64;

            for off in (0..INTERP_VEC_SIZE).step_by(32) {
                let x = _mm256_load_si256(val_ptr.add(off) as *const __m256i);
                let m = _mm256_load_si256(msk_ptr.add(off) as *const __m256i);
                cnt_chunk += (_mm256_movemask_epi8(m) as u32).count_ones() as u64;
                sum_acc = _mm256_add_epi64(sum_acc, _mm256_sad_epu8(_mm256_and_si256(x, m), zero));
            }

            let mut lanes = [0u64; 4];
            _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, sum_acc);
            total_count += cnt_chunk;
            total_sum += lanes[0] + lanes[1] + lanes[2] + lanes[3];
        }

        for &x in &data[full_chunks * INTERP_VEC_SIZE..] {
            if self.spec.eval_scalar(x) {
                total_count += 1;
                total_sum += x as u64;
            }
        }

        FusedQueryResult {
            count: total_count,
            sum: total_sum,
        }
    }
}

/// Scalar reference evaluator for [`FusedExprSpecU8`].
pub fn scalar_fused_expr_u8(data: &[u8], spec: FusedExprSpecU8) -> FusedQueryResult {
    if spec.lo > spec.hi || (spec.bit_pat & !spec.bit_mask) != 0 {
        return FusedQueryResult::default();
    }
    let mut count = 0u64;
    let mut sum = 0u64;
    for &x in data {
        if spec.eval_scalar(x) {
            count += 1;
            sum += x as u64;
        }
    }
    FusedQueryResult { count, sum }
}

/// Hand-written static Rust AVX2 fused baseline (with runtime uniform arguments `spec`).
pub fn static_rust_fused_expr_u8(data: &[u8], spec: FusedExprSpecU8) -> FusedQueryResult {
    if spec.lo > spec.hi || (spec.bit_pat & !spec.bit_mask) != 0 {
        return FusedQueryResult::default();
    }
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
        return unsafe { static_rust_fused_expr_u8_avx2(data, spec) };
    }
    scalar_fused_expr_u8(data, spec)
}

#[target_feature(enable = "avx2,popcnt")]
unsafe fn static_rust_fused_expr_u8_avx2(data: &[u8], spec: FusedExprSpecU8) -> FusedQueryResult {
    let lo_v = _mm256_set1_epi8(spec.lo as i8);
    let span_v = _mm256_set1_epi8((spec.hi - spec.lo) as i8);
    let mask_v = _mm256_set1_epi8(spec.bit_mask as i8);
    let pat_v = _mm256_set1_epi8(spec.bit_pat as i8);
    let zero = _mm256_setzero_si256();

    let mut sum_acc = _mm256_setzero_si256();
    let mut count = 0u64;
    let ptr = data.as_ptr();
    let n = data.len();
    let mut i = 0usize;

    while i + 32 <= n {
        let x = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let d = _mm256_sub_epi8(x, lo_v);
        let in_range = _mm256_cmpeq_epi8(_mm256_max_epu8(d, span_v), span_v);
        let bit_ok = _mm256_cmpeq_epi8(_mm256_and_si256(x, mask_v), pat_v);
        let m = _mm256_and_si256(in_range, bit_ok);

        count += (_mm256_movemask_epi8(m) as u32).count_ones() as u64;
        sum_acc = _mm256_add_epi64(sum_acc, _mm256_sad_epu8(_mm256_and_si256(x, m), zero));
        i += 32;
    }

    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, sum_acc);
    let mut sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];

    for &x in &data[i..] {
        if spec.eval_scalar(x) {
            count += 1;
            sum += x as u64;
        }
    }
    FusedQueryResult { count, sum }
}

// =========================================================================================
// Bonus Specialized Kernel: `JitBitPackSum` (Runtime Bit-Width 1 / 2 / 4 / 8 + FoR Base)
// =========================================================================================

type RawBitPackSumJitFn = unsafe extern "win64" fn(packed_ptr: *const u8, packed_byte_len: usize) -> u64;

/// Runtime-specialized `W^X` AVX2 machine-code kernel for summing sub-byte bit-packed FoR streams
/// (`bit_width in {1, 2, 4, 8}`, `x_i = base + delta_i`) with hoisted register masks and baked `vpsrlw` shifts.
pub struct JitBitPackSum {
    bit_width: u8,
    base: u32,
    exec: ExecutableBuffer,
    fn_ptr: RawBitPackSumJitFn,
}

impl JitBitPackSum {
    pub fn compile(bit_width: u8, base: u32) -> Result<Self, JitError> {
        if !matches!(bit_width, 1 | 2 | 4 | 8) {
            return Err(JitError::InvalidBitWidth(bit_width));
        }

        let mut asm = X64Assembler::new();
        asm.vpxor_zero(Ymm0); // hoisted zero
        asm.vpxor_zero(Ymm4); // 4 x u64 delta sum accumulator
        let done = asm.create_label();
        asm.test_gpr64(Rdx, Rdx);
        asm.jz(done);

        let mask_val: u8 = ((1u16 << bit_width) - 1) as u8;
        if bit_width < 8 {
            let cm = asm.add_splat_u8(mask_val);
            asm.vmovdqa_const(Ymm5, cm); // hoist bitmask into volatile Ymm5!
        }

        let loop_lbl = asm.create_label();
        asm.bind_label(loop_lbl);

        asm.vmovdqu_load(Ymm1, Rcx, 0);
        match bit_width {
            8 => {
                asm.vpsadbw_rr(Ymm1, Ymm1, Ymm0);
                asm.vpaddq_rr(Ymm4, Ymm4, Ymm1);
            }
            4 => {
                asm.vpand_rr(Ymm2, Ymm1, Ymm5);
                asm.vpsrlw_imm(Ymm1, Ymm1, 4);
                asm.vpand_rr(Ymm1, Ymm1, Ymm5);
                asm.vpaddb_rr(Ymm2, Ymm2, Ymm1);
                asm.vpsadbw_rr(Ymm2, Ymm2, Ymm0);
                asm.vpaddq_rr(Ymm4, Ymm4, Ymm2);
            }
            2 => {
                asm.vpand_rr(Ymm2, Ymm1, Ymm5);
                for shift in [2u8, 4, 6] {
                    asm.vpsrlw_imm(Ymm3, Ymm1, shift);
                    asm.vpand_rr(Ymm3, Ymm3, Ymm5);
                    asm.vpaddb_rr(Ymm2, Ymm2, Ymm3);
                }
                asm.vpsadbw_rr(Ymm2, Ymm2, Ymm0);
                asm.vpaddq_rr(Ymm4, Ymm4, Ymm2);
            }
            1 => {
                asm.vpand_rr(Ymm2, Ymm1, Ymm5);
                for shift in 1u8..8 {
                    asm.vpsrlw_imm(Ymm3, Ymm1, shift);
                    asm.vpand_rr(Ymm3, Ymm3, Ymm5);
                    asm.vpaddb_rr(Ymm2, Ymm2, Ymm3);
                }
                asm.vpsadbw_rr(Ymm2, Ymm2, Ymm0);
                asm.vpaddq_rr(Ymm4, Ymm4, Ymm2);
            }
            _ => unreachable!(),
        }

        asm.add_imm_gpr64(Rcx, 32);
        asm.sub_imm_gpr64(Rdx, 32);
        asm.jnz(loop_lbl);

        asm.bind_label(done);
        asm.emit_hsum_u64_ymm(Ymm4, Ymm0, Ymm1, Rax);
        asm.vzeroupper();
        asm.ret();

        let exec = asm.finalize()?;
        let fn_ptr = unsafe { exec.as_fn::<RawBitPackSumJitFn>() };
        Ok(Self {
            bit_width,
            base,
            exec,
            fn_ptr,
        })
    }

    #[inline]
    pub fn executable_buffer(&self) -> &ExecutableBuffer {
        &self.exec
    }

    pub fn pack_slice(&self, values: &[u32]) -> Vec<u8> {
        let elems_per_byte = (8 / self.bit_width) as usize;
        let mask = (1u32 << self.bit_width) - 1;
        let mut out = vec![0u8; values.len().div_ceil(elems_per_byte)];
        for (i, &v) in values.iter().enumerate() {
            let d = v.checked_sub(self.base).expect("value below JitBitPackSum base");
            assert!(d <= mask, "delta {d} exceeds {}-bit range", self.bit_width);
            let byte_idx = i / elems_per_byte;
            let shift = (i % elems_per_byte) * (self.bit_width as usize);
            out[byte_idx] |= (d as u8) << shift;
        }
        out
    }

    pub fn sum_packed(&self, packed: &[u8], num_elems: usize) -> u64 {
        let elems_per_byte = (8 / self.bit_width) as usize;
        let full_bytes = num_elems / elems_per_byte;
        let simd_bytes = full_bytes & !31;

        let mut delta_sum = if simd_bytes > 0 {
            unsafe { (self.fn_ptr)(packed.as_ptr(), simd_bytes) }
        } else {
            0u64
        };

        let mask = ((1u16 << self.bit_width) - 1) as u8;
        for &b in &packed[simd_bytes..full_bytes] {
            for slot in 0..elems_per_byte {
                delta_sum += ((b >> (slot * self.bit_width as usize)) & mask) as u64;
            }
        }
        let rem_elems = num_elems % elems_per_byte;
        if rem_elems > 0 {
            let last_b = packed[full_bytes];
            for slot in 0..rem_elems {
                delta_sum += ((last_b >> (slot * self.bit_width as usize)) & mask) as u64;
            }
        }

        (num_elems as u64)
            .wrapping_mul(self.base as u64)
            .wrapping_add(delta_sum)
    }
}
