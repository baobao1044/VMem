// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! HyperRAM v2 (`hyperram_jit`): Strict `W^X` Windows x86-64 AVX2 Fused-Query Machine-Code JIT Compiler.
//!
//! Pure `std` Rust (`edition = "2021"`, empty `[dependencies]`) using direct Win32 `kernel32.dll`
//! FFI (`VirtualAlloc`, `VirtualProtect`, `FlushInstructionCache`, `VirtualQuery`, `VirtualFree`):
//! 1. Allocates `PAGE_READWRITE` (`0x04`) memory (`W=1, X=0`), emits verified x86-64 + 3-byte VEX AVX2
//!    machine code + 32-byte aligned RIP-relative vector constants, transitions strictly to
//!    `PAGE_EXECUTE_READ` (`0x20`, `W=0, X=1`), flushes the CPU instruction cache, and releases via
//!    `VirtualFree(..., 0, MEM_RELEASE)` on [`Drop`].
//! 2. Strictly enforces the **Microsoft Windows x64 ABI**: touches ONLY volatile GPRs
//!    (`rax, rcx, rdx, r8..r11`) and volatile YMM registers (`ymm0..ymm5`) + `vzeroupper`,
//!    guaranteeing zero clobbering of non-volatile `xmm6..xmm15` or `rbx, rbp, rsi, rdi, r12..r15`.
//! 3. Provides runtime-specialized machine-code kernels:
//!    - [`JitSplitPlaneFilterSum`] (over [`SplitPlane8_4Blocks`] `8+4` Split-Plane buffers with baked
//!      high/low plane thresholds, DRAM low-plane pruning, and branchless `vpsadbw` aggregation).
//!    - [`JitFusedExprU8`] (multi-predicate `WHERE x >= lo AND x <= hi AND (x & mask) == pat -> COUNT & SUM`
//!      versus [`InterpretedExprBaseline`] AVX2 bytecode vector interpreter and [`static_rust_fused_expr_u8`]).
//!    - [`JitBitPackSum`] (specialized sub-byte `1/2/4/8`-bit FoR bit-packed summation with baked `vpsrlw` shifts).

pub mod asm;
pub mod fused_expr_jit;
pub mod split_plane_jit;
pub mod wx_mem;

pub use asm::{
    Const512Id, ConstId, EvexCapabilities, Gpr, Label, Opmask, VolatileGpr, VolatileYmm,
    Win64Frame, X64Assembler, Ymm, Zmm,
};
pub use fused_expr_jit::{
    scalar_fused_expr_u8, static_rust_fused_expr_u8, ExprBytecodeOp, FusedExprSpecU8,
    FusedProjection, FusedQueryResult, InterpretedExprBaseline, JitBitPackSum, JitFusedExprU8,
};
pub use split_plane_jit::{
    scalar_split_plane_filter_sum, JitSplitPlaneFilterSum, JitSplitPlaneQuery, SplitPlane8_4Blocks,
    SplitPlaneQueryResult, SPLIT_PLANE_BLOCK_LEN,
};
pub use wx_mem::{
    ExecutableBuffer, JitError, MemoryBasicInformation, FORBIDDEN_PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_READ, PAGE_READWRITE,
};

#[cfg(test)]
mod tests;
