// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! HyperRAM v3 (`hyperram_jit_fusion`): Strict `W^X` Windows x86-64 AVX2 Fused Operator JIT
//! (`Filter + GroupBy + Sum` and `Filter + DotI8`).
//!
//! Pure `std` Rust (`edition = "2021"`, empty `[dependencies]`, zero crates.io dependencies)
//! using direct Win32 `kernel32.dll` FFI (`VirtualAlloc`, `VirtualProtect`, `FlushInstructionCache`,
//! `VirtualQuery`, `VirtualFree`):
//! 1. **Strict `W^X` Lifecycle**: Allocates `PAGE_READWRITE` (`0x04`), emits verified x86-64 +
//!    3-byte VEX AVX2 machine code + 32-byte aligned RIP-relative baked vector constants, seals
//!    to `PAGE_EXECUTE_READ` (`0x20`, never `PAGE_EXECUTE_READWRITE = 0x40`), flushes the I-cache,
//!    and releases via `VirtualFree(..., 0, MEM_RELEASE)` on [`Drop`].
//! 2. **Strict Windows x64 ABI Discipline**: Touches ONLY volatile GPRs (`rax, rcx, rdx, r8..r11`)
//!    and volatile vector registers (`ymm0..ymm5`) + `vzeroupper`, preserving 100% of non-volatile
//!    `rbx, rbp, rsi, rdi, r12..r15, rsp` and `xmm6..xmm15`.
//! 3. **Zero-Materialization Fused Kernels**:
//!    - [`JitFusedFilterGroupBySum`] & [`JitFusedFilterGroupBySumU32`]: Evaluates 32 rows at once
//!      in AVX2 (`vpmovmskb`), skips entire 32-row chunks in 1 instruction when `mask == 0`, and
//!      updates L1d-resident `counts: &mut [u64; 64]` and `sums: &mut [u64; 64]` directly via
//!      `tzcnt` bit-iteration with zero selection-vector materialization.
//!    - [`JitFusedFilterDotI8`]: Branchless saturation-free AVX2 range mask (`vpand`) fed directly
//!      into `vpmaddubsw` + `vpmaddwd` (`32` filtered MACs per SIMD step, `0` branches, `0` materialization).
//!    - Paired with fair [`UnfusedMaterializingBaseline`] and [`InterpretedFusedBaseline`].

pub mod asm;
pub mod baselines;
pub mod dot_jit;
pub mod groupby_jit;
pub mod varpfor_jit;
pub mod wx_mem;

pub use asm::{
    Const512Id, ConstId, EvexCapabilities, Gpr, Label, Opmask, VolatileGpr, VolatileYmm,
    Win64Frame, X64Assembler, Ymm, Zmm,
};
pub use baselines::{
    scalar_filter_dot_i8, scalar_filter_groupby_sum, scalar_filter_groupby_sum_u32,
    FilterBytecodeOp, InterpretedFusedBaseline, UnfusedMaterializingBaseline,
};
pub use dot_jit::{
    DomainPresence256, DotKernelArgs, FilterBlockSynopsis, FilterSynopsisIndex, FusedDotResult,
    JitFusedFilterDotI8, RawDotJitFn,
};
pub use groupby_jit::{
    GroupByKernelArgs, JitFusedFilterGroupBySum, JitFusedFilterGroupBySumU32, RawGroupByJitFn,
    MAX_GROUPS,
};
pub use varpfor_jit::{
    FusedSumResult, JitVarPforFilterDotI8, JitVarPforFilterGroupBySum, JitVarPforFilterSum,
    VarPforPredicate, MAX_VARPFOR_GROUPS,
};
pub use wx_mem::{
    ExecutableBuffer, JitFusionError, MemoryBasicInformation, FORBIDDEN_PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_READ, PAGE_READWRITE,
};

#[cfg(test)]
mod tests;
