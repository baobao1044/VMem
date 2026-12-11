// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `JitFusedFilterGroupBySum`: Single-Pass Zero-Materialization `W^X` AVX2 JIT Kernel for
//! `SELECT group_key, COUNT(*), SUM(val) WHERE filter_u8 BETWEEN lo AND hi GROUP BY group_key`
//! (`num_groups <= 64`).
//!
//! Microarchitecture:
//! 1. Bakes runtime bounds `(lo, hi)` directly into 32-byte aligned RIP-relative AVX2 vector constants
//!    (with compile-time strength reduction for tautologies, single-sided bounds, exact-point
//!    `lo == hi`, and unsatisfiable `lo > hi`).
//! 2. Evaluates 32 `filter_u8` rows per SIMD step (`vpsubb`/`vpmaxub`/`vpcmpeqb` -> `vpmovmskb eax`).
//! 3. When `eax == 0`, skips the entire 32-row chunk in **1 conditional branch** without touching
//!    the `group_key_u8` or `val_u16`/`val_u32` DRAM cache lines!
//! 4. When `eax != 0`, iterates only matching lanes via hardware `tzcnt` + `eax &= eax - 1` directly
//!    into L1d-resident `counts: &mut [u64; 64]` (512 B) and `sums: &mut [u64; 64]` (512 B) with
//!    ZERO intermediate selection buffer!

use crate::asm::{
    VolatileGpr::{R10, R11, R8, R9, Rax, Rcx, Rdx},
    VolatileYmm::{Ymm1, Ymm2, Ymm4, Ymm5},
    X64Assembler,
};
use crate::wx_mem::{ExecutableBuffer, JitFusionError};

/// Maximum group cardinality supported by L1d-resident direct-array GroupBy (`64` groups = `1 KiB` total).
pub const MAX_GROUPS: usize = 64;

/// `#[repr(C)]` ABI argument block passed in `rcx` to the Windows x64 JIT GroupBy entry point.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GroupByKernelArgs {
    pub filter_ptr: *const u8,
    pub filter_end_ptr: *const u8,
    pub group_ptr: *const u8,
    pub val_ptr: *const u8,
    pub counts_ptr: *mut u64,
    pub sums_ptr: *mut u64,
}

pub type RawGroupByJitFn = unsafe extern "win64" fn(args: *const GroupByKernelArgs);

fn compile_groupby_machine_code(
    lo: u8,
    hi: u8,
    num_groups: usize,
    val_is_u32: bool,
) -> Result<ExecutableBuffer, JitFusionError> {
    if num_groups == 0 || num_groups > MAX_GROUPS {
        return Err(JitFusionError::InvalidNumGroups(num_groups));
    }

    let mut asm = X64Assembler::new();

    // Unsatisfiable range `lo > hi`: fold at JIT compile time to immediate `ret`!
    if lo > hi {
        asm.ret();
        return asm.finalize();
    }

    // Load 6 pointers from `[rcx]` (`GroupByKernelArgs`) into volatile GPRs (`rcx` loaded LAST!):
    //   rdx = filter_end_ptr
    //   r10 = group_ptr
    //   r11 = val_ptr
    //   r8  = counts_ptr
    //   r9  = sums_ptr
    //   rcx = filter_ptr
    asm.load_mem64(Rdx, Rcx, 8);
    asm.load_mem64(R10, Rcx, 16);
    asm.load_mem64(R11, Rcx, 24);
    asm.load_mem64(R8, Rcx, 32);
    asm.load_mem64(R9, Rcx, 40);
    asm.load_mem64(Rcx, Rcx, 0);

    let chunk_loop = asm.create_label();
    let bit_loop = asm.create_label();
    let advance_chunk = asm.create_label();
    let done_label = asm.create_label();

    let is_tautology = lo == 0 && hi == 255;

    asm.bind_label(chunk_loop);
    asm.cmp_gpr64(Rcx, Rdx);
    asm.jae(done_label);

    if is_tautology {
        // Every row matches: skip loading `filter_u8` completely!
        asm.mov_imm64(Rax, 0xFFFF_FFFF);
    } else {
        asm.vmovdqu_load(Ymm1, Rcx, 0);
        asm.emit_baked_range_u8(Ymm2, Ymm1, lo, hi);
        asm.vpmovmskb(Rax, Ymm2);
        asm.test_gpr32(Rax, Rax);
        // 1-instruction skip of all 32 rows when no row in the chunk satisfies `lo <= filter <= hi`!
        asm.jz(advance_chunk);
    }

    // Park `rcx` (`filter_ptr`) and `rdx` (`filter_end_ptr`) in volatile `xmm4`/`xmm5`
    // (1 cycle, zero memory traffic, zero non-volatile registers!).
    asm.vmovq_xmm_from_gpr(Ymm4, Rcx);
    asm.vmovq_xmm_from_gpr(Ymm5, Rdx);

    asm.bind_label(bit_loop);
    // `rcx = tzcnt(eax)` (`0..31`)
    asm.tzcnt_gpr32(Rcx, Rax);
    // `rdx = group_key_u8[rcx] & 63` (exact for all valid keys in `0..num_groups <= 64`, 100% bounds-safe)
    asm.movzx_u8_sib(Rdx, R10, Rcx);
    asm.and_imm_gpr32(Rdx, 63);
    // `counts[rdx] += 1`
    asm.add_mem64_sib8_imm8(R8, Rdx, 1);
    // `rcx = val[rcx]`
    if val_is_u32 {
        asm.mov_u32_sib4(Rcx, R11, Rcx);
    } else {
        asm.movzx_u16_sib2(Rcx, R11, Rcx);
    }
    // `sums[rdx] += rcx`
    asm.add_mem64_sib8_gpr(R9, Rdx, Rcx);
    // `eax &= eax - 1; jnz bit_loop`
    asm.clear_lowest_bit_gpr32(Rax, Rcx);
    asm.jnz(bit_loop);

    asm.vmovq_gpr_from_xmm(Rcx, Ymm4);
    asm.vmovq_gpr_from_xmm(Rdx, Ymm5);

    asm.bind_label(advance_chunk);
    asm.add_imm_gpr64(Rcx, 32);
    asm.add_imm_gpr64(R10, 32);
    asm.add_imm_gpr64(R11, if val_is_u32 { 128 } else { 64 });
    asm.jmp(chunk_loop);

    asm.bind_label(done_label);
    asm.vzeroupper();
    asm.ret();

    asm.finalize()
}

/// Zero-materialization `W^X` AVX2 JIT kernel for fused `Filter(u8) + GroupBy(u8 <= 64) + Count/Sum(u16)`.
pub struct JitFusedFilterGroupBySum {
    lo: u8,
    hi: u8,
    num_groups: usize,
    exec: ExecutableBuffer,
    fn_ptr: RawGroupByJitFn,
}

impl JitFusedFilterGroupBySum {
    /// Compiles specialized `W^X` x86-64 AVX2 machine code for `lo <= filter_u8 <= hi`
    /// with `1 <= num_groups <= 64`.
    pub fn compile(lo: u8, hi: u8, num_groups: usize) -> Result<Self, JitFusionError> {
        let exec = compile_groupby_machine_code(lo, hi, num_groups, false)?;
        let fn_ptr = unsafe { exec.as_fn::<RawGroupByJitFn>() };
        Ok(Self {
            lo,
            hi,
            num_groups,
            exec,
            fn_ptr,
        })
    }

    #[inline]
    pub fn bounds(&self) -> (u8, u8) {
        (self.lo, self.hi)
    }

    #[inline]
    pub fn num_groups(&self) -> usize {
        self.num_groups
    }

    #[inline]
    pub fn executable_buffer(&self) -> &ExecutableBuffer {
        &self.exec
    }

    #[inline]
    pub fn raw_fn_ptr(&self) -> RawGroupByJitFn {
        self.fn_ptr
    }

    /// Executes the fused single-pass `Filter + GroupBy + Count/Sum` query directly into
    /// L1d-resident `counts` and `sums` (accumulating onto existing entries; pass zeroed arrays
    /// for a fresh query).
    pub fn execute(
        &self,
        filter_u8: &[u8],
        group_key_u8: &[u8],
        val_u16: &[u16],
        counts: &mut [u64; MAX_GROUPS],
        sums: &mut [u64; MAX_GROUPS],
    ) {
        let n = filter_u8.len();
        assert_eq!(
            group_key_u8.len(),
            n,
            "group_key_u8.len() ({}) != filter_u8.len() ({})",
            group_key_u8.len(),
            n
        );
        assert_eq!(
            val_u16.len(),
            n,
            "val_u16.len() ({}) != filter_u8.len() ({})",
            val_u16.len(),
            n
        );
        if n == 0 || self.lo > self.hi {
            return;
        }

        let simd_len = n & !31;
        if simd_len > 0 {
            let args = GroupByKernelArgs {
                filter_ptr: filter_u8.as_ptr(),
                filter_end_ptr: unsafe { filter_u8.as_ptr().add(simd_len) },
                group_ptr: group_key_u8.as_ptr(),
                val_ptr: val_u16.as_ptr() as *const u8,
                counts_ptr: counts.as_mut_ptr(),
                sums_ptr: sums.as_mut_ptr(),
            };
            unsafe { (self.fn_ptr)(&args) };
        }

        for i in simd_len..n {
            let f = filter_u8[i];
            if f >= self.lo && f <= self.hi {
                let g = (group_key_u8[i] & 63) as usize;
                counts[g] += 1;
                sums[g] += val_u16[i] as u64;
            }
        }
    }
}

/// `u32`-value variant of [`JitFusedFilterGroupBySum`] (`val_u32: &[u32]`).
pub struct JitFusedFilterGroupBySumU32 {
    lo: u8,
    hi: u8,
    num_groups: usize,
    exec: ExecutableBuffer,
    fn_ptr: RawGroupByJitFn,
}

impl JitFusedFilterGroupBySumU32 {
    /// Compiles specialized `W^X` x86-64 AVX2 machine code for `lo <= filter_u8 <= hi` over `val_u32: &[u32]`.
    pub fn compile(lo: u8, hi: u8, num_groups: usize) -> Result<Self, JitFusionError> {
        let exec = compile_groupby_machine_code(lo, hi, num_groups, true)?;
        let fn_ptr = unsafe { exec.as_fn::<RawGroupByJitFn>() };
        Ok(Self {
            lo,
            hi,
            num_groups,
            exec,
            fn_ptr,
        })
    }

    #[inline]
    pub fn bounds(&self) -> (u8, u8) {
        (self.lo, self.hi)
    }

    #[inline]
    pub fn num_groups(&self) -> usize {
        self.num_groups
    }

    #[inline]
    pub fn executable_buffer(&self) -> &ExecutableBuffer {
        &self.exec
    }

    pub fn execute(
        &self,
        filter_u8: &[u8],
        group_key_u8: &[u8],
        val_u32: &[u32],
        counts: &mut [u64; MAX_GROUPS],
        sums: &mut [u64; MAX_GROUPS],
    ) {
        let n = filter_u8.len();
        assert_eq!(group_key_u8.len(), n);
        assert_eq!(val_u32.len(), n);
        if n == 0 || self.lo > self.hi {
            return;
        }

        let simd_len = n & !31;
        if simd_len > 0 {
            let args = GroupByKernelArgs {
                filter_ptr: filter_u8.as_ptr(),
                filter_end_ptr: unsafe { filter_u8.as_ptr().add(simd_len) },
                group_ptr: group_key_u8.as_ptr(),
                val_ptr: val_u32.as_ptr() as *const u8,
                counts_ptr: counts.as_mut_ptr(),
                sums_ptr: sums.as_mut_ptr(),
            };
            unsafe { (self.fn_ptr)(&args) };
        }

        for i in simd_len..n {
            let f = filter_u8[i];
            if f >= self.lo && f <= self.hi {
                let g = (group_key_u8[i] & 63) as usize;
                counts[g] += 1;
                sums[g] += val_u32[i] as u64;
            }
        }
    }
}
