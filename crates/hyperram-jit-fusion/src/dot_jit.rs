// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `JitFusedFilterDotI8`: Single-Pass Branchless Zero-Materialization `W^X` AVX2 JIT Kernel for
//! `SELECT COUNT(*), SUM(x_u8 * w_i8) WHERE filter_u8 BETWEEN lo AND hi`.
//!
//! Microarchitecture:
//! 1. Evaluates 32 `filter_u8` elements per SIMD step via baked RIP-relative AVX2 range constants,
//!    producing lane mask `M` (`0xFF` matched, `0x00` unmatched).
//! 2. Masks `x_masked = vpand(x_u8, M)` **branchlessly** (`0` on filtered-out lanes!) and updates
//!    batch byte-lane match counter `vpsubb(cnt_u8, M)`.
//! 3. Decomposes `x_masked = x0 + x1` where `x1 = (x_masked >> 1) in [0, 127]` and
//!    `x0 = x_masked - x1 in [0, 128]`. Because `128 * (-128) + 128 * (-128) = -32768 = i16::MIN`
//!    and `128 * 127 + 128 * 127 = +32512 <= i16::MAX`, `vpmaddubsw(x0, w_i8)` and
//!    `vpmaddubsw(x1, w_i8)` are **100% saturation-free** across the entire `[0..=255] x [-128..=127]`
//!    domain, widened to `8 x i32` via `vpmaddwd(..., [1i16; 16])` (`32` filtered MACs per step,
//!    `0` data-dependent branches, `0` selection-vector materialization!).

use crate::asm::{
    VolatileGpr::{R10, R11, R8, R9, Rax, Rcx, Rdx},
    VolatileYmm::{Ymm0, Ymm1, Ymm2, Ymm3, Ymm4, Ymm5},
    X64Assembler,
};
use crate::wx_mem::{ExecutableBuffer, JitFusionError};

/// Exact `(count, dot)` result of `SELECT COUNT(*), SUM(x_u8 * w_i8) WHERE filter_u8 BETWEEN lo AND hi`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusedDotResult {
    pub count: u64,
    pub dot: i64,
}

/// `#[repr(C)]` ABI argument block passed in `rcx` to the Windows x64 JIT Dot entry point.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DotKernelArgs {
    pub filter_ptr: *const u8,
    pub x_ptr: *const u8,
    pub w_ptr: *const i8,
    pub simd_vecs: usize,
    pub out_ptr: *mut FusedDotResult,
}

pub type RawDotJitFn = unsafe extern "win64" fn(args: *const DotKernelArgs);

/// Branchless single-pass `W^X` AVX2 JIT kernel for `SELECT COUNT(*), SUM(x_u8 * w_i8) WHERE lo <= filter_u8 <= hi`.
pub struct JitFusedFilterDotI8 {
    lo: u8,
    hi: u8,
    exec: ExecutableBuffer,
    fn_ptr: RawDotJitFn,
}

impl JitFusedFilterDotI8 {
    /// Compiles specialized `W^X` x86-64 AVX2 machine code with baked `(lo, hi)` bounds.
    pub fn compile(lo: u8, hi: u8) -> Result<Self, JitFusionError> {
        let mut asm = X64Assembler::new();

        // Unsatisfiable range `lo > hi`: store `(0, 0)` and return immediately.
        if lo > hi {
            asm.load_mem64(Rax, Rcx, 32); // out_ptr
            asm.xor_zero_gpr(R10);
            asm.store_mem64(Rax, 0, R10);
            asm.store_mem64(Rax, 8, R10);
            asm.ret();
            let exec = asm.finalize()?;
            let fn_ptr = unsafe { exec.as_fn::<RawDotJitFn>() };
            return Ok(Self {
                lo,
                hi,
                exec,
                fn_ptr,
            });
        }

        // Prologue: load arguments from `[rcx]` (`DotKernelArgs`) into volatile registers:
        //   xmm3 = out_ptr (parked in untouched volatile xmm3!)
        //   rdx  = x_ptr
        //   r8   = w_ptr
        //   r9   = simd_vecs (number of 32-byte vectors)
        //   rcx  = filter_ptr (loaded LAST!)
        //   r10  = total_count (u64)
        //   r11  = total_dot   (i64)
        asm.load_mem64(Rax, Rcx, 32);
        asm.vmovq_xmm_from_gpr(Ymm3, Rax);
        asm.load_mem64(Rdx, Rcx, 8);
        asm.load_mem64(R8, Rcx, 16);
        asm.load_mem64(R9, Rcx, 24);
        asm.load_mem64(Rcx, Rcx, 0);

        asm.xor_zero_gpr(R10);
        asm.xor_zero_gpr(R11);

        let outer_batch = asm.create_label();
        let have_batch_len = asm.create_label();
        let inner_step = asm.create_label();
        let epilogue = asm.create_label();

        asm.test_gpr64(R9, R9);
        asm.jz(epilogue);

        let c_7f = asm.add_splat_u8(0x7F);
        let c_ones_i16 = asm.add_splat_i16(1);
        let is_tautology = lo == 0 && hi == 255;
        // Compile-time selectivity specialization: when range span <= 24 (`<= 9.4%` selectivity),
        // `(1 - sigma)^32` leaves a large fraction of 32-row vectors all-zero, so `vptest + jz`
        // skips `x_u8` and `w_i8` DRAM cache-line loads completely (~3x lower DRAM traffic at 1%).
        // Above 9.4% selectivity, emit 100% branchless `vpand + vpmaddubsw` (`0` mispredictions!).
        let use_sparse_zero_skip = !is_tautology && ((hi as usize) - (lo as usize) + 1) <= 24;
        let advance_ptrs = asm.create_label();

        // Process batches of up to 120 vectors (`120 * 32 = 3840` elements) so:
        // - `ymm4` (`32 x u8` match count) has max lane value `120 <= 255` (zero u8 overflow)
        // - `ymm5` (`8 x i32` dot sum) has max total sum `3840 * 255 * 128 = 125.3M << i32::MAX` (zero i32 overflow)
        asm.bind_label(outer_batch);
        asm.vpxor_zero(Ymm4);
        asm.vpxor_zero(Ymm5);

        asm.mov_imm64(Rax, 120);
        asm.cmp_gpr64(R9, Rax);
        asm.jae(have_batch_len);
        asm.mov_gpr64(Rax, R9);
        asm.bind_label(have_batch_len);
        asm.sub_gpr64(R9, Rax);

        asm.bind_label(inner_step);
        if is_tautology {
            // Tautology strength-reduction: skip `filter_u8` load and `vpand` completely!
            asm.vpcmpeqb_rr(Ymm1, Ymm1, Ymm1); // all 0xFF (-1)
            asm.vpsubb_rr(Ymm4, Ymm4, Ymm1);
            asm.vmovdqu_load(Ymm0, Rdx, 0);
        } else if use_sparse_zero_skip {
            asm.vmovdqu_load(Ymm0, Rcx, 0);
            asm.emit_baked_range_u8(Ymm1, Ymm0, lo, hi);
            asm.add_imm_gpr64(Rcx, 32);
            asm.vptest_rr(Ymm1, Ymm1);
            asm.jz(advance_ptrs);
            asm.vpsubb_rr(Ymm4, Ymm4, Ymm1);
            asm.vmovdqu_load(Ymm0, Rdx, 0);
            asm.vpand_rr(Ymm0, Ymm0, Ymm1);
        } else {
            asm.vmovdqu_load(Ymm0, Rcx, 0);
            asm.emit_baked_range_u8(Ymm1, Ymm0, lo, hi);
            asm.vpsubb_rr(Ymm4, Ymm4, Ymm1);
            asm.vmovdqu_load(Ymm0, Rdx, 0);
            asm.vpand_rr(Ymm0, Ymm0, Ymm1); // zero out filtered-out lanes branchlessly!
            asm.add_imm_gpr64(Rcx, 32);
        }

        asm.vmovdqu_load(Ymm2, R8, 0); // ymm2 = w_i8

        // Saturation-free split: x1 = (x_masked >> 1) & 0x7F in [0..127], x0 = x_masked - x1 in [0..128]
        asm.vpsrlw_imm(Ymm1, Ymm0, 1);
        asm.vpand_rc(Ymm1, Ymm1, c_7f);
        asm.vpsubb_rr(Ymm0, Ymm0, Ymm1);

        // 32 filtered MACs via vpmaddubsw + vpmaddwd!
        asm.vpmaddubsw_rr(Ymm0, Ymm0, Ymm2);
        asm.vpmaddubsw_rr(Ymm1, Ymm1, Ymm2);
        asm.vpmaddwd_rc(Ymm0, Ymm0, c_ones_i16);
        asm.vpmaddwd_rc(Ymm1, Ymm1, c_ones_i16);
        asm.vpaddd_rr(Ymm5, Ymm5, Ymm0);
        asm.vpaddd_rr(Ymm5, Ymm5, Ymm1);

        asm.bind_label(advance_ptrs);
        asm.add_imm_gpr64(Rdx, 32);
        asm.add_imm_gpr64(R8, 32);
        asm.sub_imm_gpr64(Rax, 1);
        asm.jnz(inner_step);

        // Flush batch count (`ymm4`) into `r10` and signed dot (`ymm5`) into `r11`.
        asm.vpxor_zero(Ymm0);
        asm.vpsadbw_rr(Ymm4, Ymm4, Ymm0);
        asm.emit_hsum_u64_ymm(Ymm4, Ymm0, Ymm1, Rax);
        asm.add_gpr64(R10, Rax);

        asm.emit_hsum_i32_to_i64_ymm(Ymm5, Ymm0, Ymm1, Rax);
        asm.add_gpr64(R11, Rax);

        asm.test_gpr64(R9, R9);
        asm.jnz(outer_batch);

        asm.bind_label(epilogue);
        asm.vmovq_gpr_from_xmm(Rcx, Ymm3);
        asm.store_mem64(Rcx, 0, R10);
        asm.store_mem64(Rcx, 8, R11);
        asm.vzeroupper();
        asm.ret();

        let exec = asm.finalize()?;
        let fn_ptr = unsafe { exec.as_fn::<RawDotJitFn>() };
        Ok(Self {
            lo,
            hi,
            exec,
            fn_ptr,
        })
    }

    #[inline]
    pub fn bounds(&self) -> (u8, u8) {
        (self.lo, self.hi)
    }

    #[inline]
    pub fn executable_buffer(&self) -> &ExecutableBuffer {
        &self.exec
    }

    #[inline]
    pub fn raw_fn_ptr(&self) -> RawDotJitFn {
        self.fn_ptr
    }

    /// Executes single-pass `SELECT COUNT(*), SUM(x_u8 * w_i8) WHERE lo <= filter_u8 <= hi`.
    pub fn execute(&self, filter_u8: &[u8], x_u8: &[u8], w_i8: &[i8]) -> FusedDotResult {
        let n = filter_u8.len();
        assert_eq!(x_u8.len(), n, "x_u8.len() != filter_u8.len()");
        assert_eq!(w_i8.len(), n, "w_i8.len() != filter_u8.len()");
        if n == 0 || self.lo > self.hi {
            return FusedDotResult::default();
        }

        let simd_vecs = n >> 5;
        let simd_len = simd_vecs << 5;
        let mut res = FusedDotResult::default();

        if simd_vecs > 0 {
            let args = DotKernelArgs {
                filter_ptr: filter_u8.as_ptr(),
                x_ptr: x_u8.as_ptr(),
                w_ptr: w_i8.as_ptr(),
                simd_vecs,
                out_ptr: &mut res as *mut FusedDotResult,
            };
            unsafe { (self.fn_ptr)(&args) };
        }

        for i in simd_len..n {
            let f = filter_u8[i];
            if f >= self.lo && f <= self.hi {
                res.count += 1;
                res.dot += (x_u8[i] as i64) * (w_i8[i] as i64);
            }
        }

        res
    }
}
