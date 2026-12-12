// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `JitFusedFilterDotI8`: Single-Pass Zero-Materialization `W^X` AVX2 JIT Kernel for
//! `SELECT COUNT(*), SUM(x_u8 * w_i8) WHERE filter_u8 BETWEEN lo AND hi`.
//!
//! ### v5 Hardware-Ceiling Upgrades (Closing Negative Result §7.3)
//! 1. **Hoisted 16-YMM Constants**: Hoists `lo`, `span`, `0x7F`, `1i16`, and `0` into dedicated
//!    `Ymm6..Ymm10` registers via [`Win64Frame`] stack save/restore (`0` `[rip + disp32]` memory
//!    micro-ops inside any inner loop!).
//! 2. **Dual-Entry `W^X` Page + Live 32-Vector Match-Density Probe**:
//!    Seals `AdaptiveProbe`, `SparseSkip` (`vptest + jz`), `Branchless` (`vpand + vpmaddubsw`), and
//!    `Tautology` (`0` `filter_u8` reads) inside a single `PAGE_EXECUTE_READ` buffer. Every
//!    `16,384`-row macro-window (`512` vectors) probes 32 vectors (`1,024` rows) in-place: when
//!    `active_vecs <= 22` (e.g., wide syntactic range `span > 24` over skewed `< 1%` data!), it
//!    automatically dispatches to `SparseSkip` to skip `x_u8` & `w_i8` DRAM cache lines; when dense
//!    (`active_vecs > 22`), it dispatches to `Branchless` (`0` branch mispredictions).
//! 3. **`256-Bit` [`DomainPresence256`] Bitmap & [`FilterSynopsisIndex`] + Persistent 8T Pool**:
//!    Provides `O(1)` exact disjoint block pruning (`(block_presence & query_mask) == 0` -> `0` bytes
//!    read even when `min < lo` and `max > hi`!) and `O(1)` full-cover tautology acceleration, plus
//!    zero-spawn multi-threaded execution via `hyperram_varpfor::global_pool()`.

use hyperram_varpfor::global_pool;

use crate::asm::{
    Gpr::{R10, R11, R12, R13, R8, R9, Rax, Rbx, Rcx, Rdx},
    X64Assembler,
    Ymm::{Ymm0, Ymm1, Ymm10, Ymm2, Ymm4, Ymm5, Ymm6, Ymm7, Ymm8, Ymm9},
};
use crate::wx_mem::{ExecutableBuffer, JitFusionError};

/// Exact `(count, dot)` result of `SELECT COUNT(*), SUM(x_u8 * w_i8) WHERE filter_u8 BETWEEN lo AND hi`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusedDotResult {
    pub count: u64,
    pub dot: i64,
}

/// `256-bit` (`4 x u64`) exact byte-domain presence bitmap (`bit v == 1` iff byte `v` occurs in block).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DomainPresence256(pub [u64; 4]);

impl DomainPresence256 {
    pub const EMPTY: Self = Self([0; 4]);
    pub const FULL: Self = Self([u64::MAX; 4]);

    /// Builds the exact 256-bit query mask for inclusive range `[lo..=hi]` in O(1).
    #[inline]
    pub const fn from_range(lo: u8, hi: u8) -> Self {
        if lo > hi {
            return Self::EMPTY;
        }
        let mut words = [0u64; 4];
        let mut w = 0usize;
        while w < 4 {
            let w_lo = (w * 64) as u32;
            let w_hi = w_lo + 63;
            let q_lo = lo as u32;
            let q_hi = hi as u32;
            if q_hi >= w_lo && q_lo <= w_hi {
                let b0 = if q_lo > w_lo { q_lo - w_lo } else { 0 };
                let b1 = if q_hi < w_hi { q_hi - w_lo } else { 63 };
                let span = b1 - b0 + 1;
                let mask = if span == 64 {
                    u64::MAX
                } else {
                    ((1u64 << span) - 1) << b0
                };
                words[w] = mask;
            }
            w += 1;
        }
        Self(words)
    }

    /// Scans `data` into an exact 256-bit domain presence bitmap using 4-way unrolled accumulators.
    pub fn from_slice(data: &[u8]) -> Self {
        let mut a0 = [0u64; 4];
        let mut a1 = [0u64; 4];
        let mut a2 = [0u64; 4];
        let mut a3 = [0u64; 4];

        let mut chunks = data.chunks_exact(4);
        for c in &mut chunks {
            a0[(c[0] >> 6) as usize] |= 1u64 << (c[0] & 63);
            a1[(c[1] >> 6) as usize] |= 1u64 << (c[1] & 63);
            a2[(c[2] >> 6) as usize] |= 1u64 << (c[2] & 63);
            a3[(c[3] >> 6) as usize] |= 1u64 << (c[3] & 63);
        }
        for &b in chunks.remainder() {
            a0[(b >> 6) as usize] |= 1u64 << (b & 63);
        }
        Self([
            a0[0] | a1[0] | a2[0] | a3[0],
            a0[1] | a1[1] | a2[1] | a3[1],
            a0[2] | a1[2] | a2[2] | a3[2],
            a0[3] | a1[3] | a2[3] | a3[3],
        ])
    }

    #[inline]
    pub const fn contains(&self, val: u8) -> bool {
        ((self.0[(val >> 6) as usize] >> (val & 63)) & 1) != 0
    }

    /// Returns `false` iff ZERO values in this domain intersect `query` (exact O(1) prune!).
    #[inline]
    pub const fn may_intersect(&self, query: &Self) -> bool {
        ((self.0[0] & query.0[0])
            | (self.0[1] & query.0[1])
            | (self.0[2] & query.0[2])
            | (self.0[3] & query.0[3]))
            != 0
    }

    /// Returns `true` iff EVERY value present in this domain satisfies `query` (exact O(1) tautology!).
    #[inline]
    pub const fn is_subset_of(&self, query: &Self) -> bool {
        ((self.0[0] & !query.0[0])
            | (self.0[1] & !query.0[1])
            | (self.0[2] & !query.0[2])
            | (self.0[3] & !query.0[3]))
            == 0
    }

    #[inline]
    pub const fn cardinality(&self) -> u32 {
        self.0[0].count_ones()
            + self.0[1].count_ones()
            + self.0[2].count_ones()
            + self.0[3].count_ones()
    }
}

/// Compact per-block ZoneMap + 256-bit Domain Presence Synopsis (`40` bytes per block).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilterBlockSynopsis {
    pub min_val: u8,
    pub max_val: u8,
    pub presence: DomainPresence256,
}

/// Lightweight block-level ZoneMap + `256-bit` [`DomainPresence256`] index for `u8` filter columns.
#[derive(Clone, Debug)]
pub struct FilterSynopsisIndex {
    len: usize,
    block_rows: usize,
    blocks: Vec<FilterBlockSynopsis>,
}

impl FilterSynopsisIndex {
    /// Default block granularity (`4,096` rows = `128` AVX2 vectors; `< 1%` metadata footprint).
    pub const DEFAULT_BLOCK_ROWS: usize = 4096;

    pub fn build(filter_u8: &[u8], block_rows: usize) -> Self {
        let gran = ((block_rows.max(32) + 31) & !31).max(32);
        let num_blocks = filter_u8.len().div_ceil(gran);
        let mut blocks = Vec::with_capacity(num_blocks);
        for chunk in filter_u8.chunks(gran) {
            let mut min_v = u8::MAX;
            let mut max_v = 0u8;
            for &b in chunk {
                if b < min_v {
                    min_v = b;
                }
                if b > max_v {
                    max_v = b;
                }
            }
            blocks.push(FilterBlockSynopsis {
                min_val: min_v,
                max_val: max_v,
                presence: DomainPresence256::from_slice(chunk),
            });
        }
        Self {
            len: filter_u8.len(),
            block_rows: gran,
            blocks,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn block_rows(&self) -> usize {
        self.block_rows
    }

    #[inline]
    pub fn blocks(&self) -> &[FilterBlockSynopsis] {
        &self.blocks
    }

    #[inline]
    pub fn metadata_bytes(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<FilterBlockSynopsis>()
    }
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum DotEmitMode {
    AdaptiveProbe,
    ForceSparseSkip,
    ForceBranchless,
    ForceTautology,
}

#[inline]
fn emit_hoisted_mac32(asm: &mut X64Assembler) {
    // Ymm0 = x_masked (0..=255), Ymm2 = w_i8 (-128..=127), Ymm7 = 0x7F, Ymm8 = 1i16 -> Ymm5 += dot
    asm.vpsrlw_imm(Ymm1, Ymm0, 1);
    asm.vpand_rr(Ymm1, Ymm1, Ymm7);
    asm.vpsubb_rr(Ymm0, Ymm0, Ymm1);
    asm.vpmaddubsw_rr(Ymm0, Ymm0, Ymm2);
    asm.vpmaddubsw_rr(Ymm1, Ymm1, Ymm2);
    asm.vpmaddwd_rr(Ymm0, Ymm0, Ymm8);
    asm.vpmaddwd_rr(Ymm1, Ymm1, Ymm8);
    asm.vpaddd_rr(Ymm5, Ymm5, Ymm0);
    asm.vpaddd_rr(Ymm5, Ymm5, Ymm1);
}

#[inline]
fn emit_flush_batch(asm: &mut X64Assembler) {
    // Ymm4 (`32 x u8` count <= 120), Ymm5 (`8 x i32` dot), Ymm6 = 0 -> R10 += count, R11 += dot
    asm.vpsadbw_rr(Ymm4, Ymm4, Ymm6);
    asm.emit_hsum_u64_ymm(Ymm4, Ymm0, Ymm1, Rax);
    asm.add_gpr64(R10, Rax);
    asm.emit_hsum_i32_to_i64_ymm(Ymm5, Ymm0, Ymm1, Rax);
    asm.add_gpr64(R11, Rax);
}

fn emit_dot_entry_fn(asm: &mut X64Assembler, lo: u8, hi: u8, mode: DotEmitMode) {
    let c_7f = asm.add_splat_u8(0x7F);
    let c_ones_i16 = asm.add_splat_i16(1);
    let is_taut = mode == DotEmitMode::ForceTautology || (lo == 0 && hi == 255);

    let mut used_ymms = vec![Ymm6, Ymm7, Ymm8];
    let mut c_lo = None;
    let mut c_hi_span = None;
    if !is_taut {
        if lo > 0 || lo == hi {
            c_lo = Some(asm.add_splat_u8(lo));
            used_ymms.push(Ymm9);
        }
        if hi < 255 && lo != hi {
            let v = if lo == 0 { hi } else { hi - lo };
            c_hi_span = Some(asm.add_splat_u8(v));
            used_ymms.push(Ymm10);
        }
    }

    let frame = asm.emit_win64_prologue(&[R12, R13, Rbx], &used_ymms);

    // Load DotKernelArgs from `[rcx]`:
    asm.load_mem64(R13, Rcx, 32); // out_ptr
    asm.load_mem64(Rdx, Rcx, 8);  // x_ptr
    asm.load_mem64(R8, Rcx, 16);  // w_ptr
    asm.load_mem64(R9, Rcx, 24);  // simd_vecs
    if !is_taut {
        asm.load_mem64(Rcx, Rcx, 0); // filter_ptr
    }

    asm.xor_zero_gpr(R10); // total_count
    asm.xor_zero_gpr(R11); // total_dot

    // Hoist constants into Ymm6..Ymm10 ONCE outside all loops!
    asm.vpxor_zero(Ymm6);
    asm.vmovdqa_const(Ymm7, c_7f);
    asm.vmovdqa_const(Ymm8, c_ones_i16);
    if let Some(cid) = c_lo {
        asm.vmovdqa_const(Ymm9, cid);
    }
    if let Some(cid) = c_hi_span {
        asm.vmovdqa_const(Ymm10, cid);
    }

    let epilogue = asm.create_label();
    asm.test_gpr64(R9, R9);
    asm.jz(epilogue);

    if is_taut {
        // Pure Tautology loop: skips reading `filter_u8` completely! `count = simd_vecs * 32`.
        asm.mov_gpr64(R10, R9);
        asm.add_gpr64(R10, R10); // *2 -> wait: shift or batch-count:
        // Easier: batch of 120 vectors (`120 * 32`), R10 = initial `simd_vecs << 5` via 5 `add R10, R10`!
        asm.mov_gpr64(R10, R9);
        for _ in 0..5 {
            asm.add_gpr64(R10, R10);
        }

        let taut_outer = asm.create_label();
        let taut_have_len = asm.create_label();
        let taut_step = asm.create_label();

        asm.bind_label(taut_outer);
        asm.vpxor_zero(Ymm5);
        asm.mov_imm64(Rax, 120);
        asm.cmp_gpr64(R9, Rax);
        asm.jae(taut_have_len);
        asm.mov_gpr64(Rax, R9);
        asm.bind_label(taut_have_len);
        asm.sub_gpr64(R9, Rax);

        asm.bind_label(taut_step);
        asm.vmovdqu_load(Ymm0, Rdx, 0);
        asm.vmovdqu_load(Ymm2, R8, 0);
        emit_hoisted_mac32(asm);
        asm.add_imm_gpr64(Rdx, 32);
        asm.add_imm_gpr64(R8, 32);
        asm.sub_imm_gpr64(Rax, 1);
        asm.jnz(taut_step);

        asm.emit_hsum_i32_to_i64_ymm(Ymm5, Ymm0, Ymm1, Rax);
        asm.add_gpr64(R11, Rax);
        asm.test_gpr64(R9, R9);
        asm.jnz(taut_outer);

        asm.bind_label(epilogue);
        asm.store_mem64(R13, 0, R10);
        asm.store_mem64(R13, 8, R11);
        asm.emit_win64_epilogue(&frame);
        return;
    }

    let emit_sparse_window = |asm: &mut X64Assembler, next_lbl: crate::asm::Label| {
        // Processes `Rbx` (> 0) vectors in batches of <= 120 using `vptest + jz` zero-vector DRAM skip.
        let batch_lbl = asm.create_label();
        let have_len = asm.create_label();
        let step_lbl = asm.create_label();
        let adv_lbl = asm.create_label();

        asm.bind_label(batch_lbl);
        asm.vpxor_zero(Ymm4);
        asm.vpxor_zero(Ymm5);
        asm.mov_imm64(Rax, 120);
        asm.cmp_gpr64(Rbx, Rax);
        asm.jae(have_len);
        asm.mov_gpr64(Rax, Rbx);
        asm.bind_label(have_len);
        asm.sub_gpr64(Rbx, Rax);

        asm.bind_label(step_lbl);
        asm.vmovdqu_load(Ymm0, Rcx, 0);
        asm.emit_hoisted_range_u8(Ymm1, Ymm0, lo, hi, Ymm9, Ymm10);
        asm.add_imm_gpr64(Rcx, 32);
        asm.vptest_rr(Ymm1, Ymm1);
        asm.jz(adv_lbl);
        asm.vpsubb_rr(Ymm4, Ymm4, Ymm1);
        asm.vmovdqu_load(Ymm0, Rdx, 0);
        asm.vpand_rr(Ymm0, Ymm0, Ymm1);
        asm.vmovdqu_load(Ymm2, R8, 0);
        emit_hoisted_mac32(asm);

        asm.bind_label(adv_lbl);
        asm.add_imm_gpr64(Rdx, 32);
        asm.add_imm_gpr64(R8, 32);
        asm.sub_imm_gpr64(Rax, 1);
        asm.jnz(step_lbl);

        emit_flush_batch(asm);
        asm.test_gpr64(Rbx, Rbx);
        asm.jnz(batch_lbl);
        asm.jmp(next_lbl);
    };

    let emit_branchless_window = |asm: &mut X64Assembler, next_lbl: crate::asm::Label| {
        // Processes `Rbx` (> 0) vectors in batches of <= 120 completely branchlessly.
        let batch_lbl = asm.create_label();
        let have_len = asm.create_label();
        let step_lbl = asm.create_label();

        asm.bind_label(batch_lbl);
        asm.vpxor_zero(Ymm4);
        asm.vpxor_zero(Ymm5);
        asm.mov_imm64(Rax, 120);
        asm.cmp_gpr64(Rbx, Rax);
        asm.jae(have_len);
        asm.mov_gpr64(Rax, Rbx);
        asm.bind_label(have_len);
        asm.sub_gpr64(Rbx, Rax);

        asm.bind_label(step_lbl);
        asm.vmovdqu_load(Ymm0, Rcx, 0);
        asm.emit_hoisted_range_u8(Ymm1, Ymm0, lo, hi, Ymm9, Ymm10);
        asm.vpsubb_rr(Ymm4, Ymm4, Ymm1);
        asm.vmovdqu_load(Ymm0, Rdx, 0);
        asm.vpand_rr(Ymm0, Ymm0, Ymm1);
        asm.add_imm_gpr64(Rcx, 32);
        asm.vmovdqu_load(Ymm2, R8, 0);
        emit_hoisted_mac32(asm);
        asm.add_imm_gpr64(Rdx, 32);
        asm.add_imm_gpr64(R8, 32);
        asm.sub_imm_gpr64(Rax, 1);
        asm.jnz(step_lbl);

        emit_flush_batch(asm);
        asm.test_gpr64(Rbx, Rbx);
        asm.jnz(batch_lbl);
        asm.jmp(next_lbl);
    };

    match mode {
        DotEmitMode::ForceSparseSkip => {
            asm.mov_gpr64(Rbx, R9);
            emit_sparse_window(asm, epilogue);
        }
        DotEmitMode::ForceBranchless => {
            asm.mov_gpr64(Rbx, R9);
            emit_branchless_window(asm, epilogue);
        }
        DotEmitMode::AdaptiveProbe => {
            let macro_window = asm.create_label();
            let after_window = asm.create_label();
            let short_tail = asm.create_label();
            let probe_step = asm.create_label();
            let probe_adv = asm.create_label();
            let win_len_ready = asm.create_label();
            let sparse_entry = asm.create_label();
            let branchless_entry = asm.create_label();

            asm.bind_label(macro_window);
            asm.cmp_imm_gpr64(R9, 64);
            asm.jb(short_tail);

            // Live 32-vector (`1,024`-row) match-density probe:
            asm.vpxor_zero(Ymm4);
            asm.vpxor_zero(Ymm5);
            asm.xor_zero_gpr(R12); // active_vecs in 0..=32
            asm.mov_imm64(Rax, 32);
            asm.sub_imm_gpr64(R9, 32);

            asm.bind_label(probe_step);
            asm.vmovdqu_load(Ymm0, Rcx, 0);
            asm.emit_hoisted_range_u8(Ymm1, Ymm0, lo, hi, Ymm9, Ymm10);
            asm.add_imm_gpr64(Rcx, 32);
            asm.vptest_rr(Ymm1, Ymm1);
            asm.jz(probe_adv);
            asm.inc_gpr64(R12);
            asm.vpsubb_rr(Ymm4, Ymm4, Ymm1);
            asm.vmovdqu_load(Ymm0, Rdx, 0);
            asm.vpand_rr(Ymm0, Ymm0, Ymm1);
            asm.vmovdqu_load(Ymm2, R8, 0);
            emit_hoisted_mac32(asm);

            asm.bind_label(probe_adv);
            asm.add_imm_gpr64(Rdx, 32);
            asm.add_imm_gpr64(R8, 32);
            asm.sub_imm_gpr64(Rax, 1);
            asm.jnz(probe_step);

            emit_flush_batch(asm);

            // Window size `Rbx = min(R9, 480)` (`480 * 32 = 15,360` rows before next adaptive probe)
            asm.mov_imm64(Rbx, 480);
            asm.cmp_gpr64(R9, Rbx);
            asm.jae(win_len_ready);
            asm.mov_gpr64(Rbx, R9);
            asm.bind_label(win_len_ready);
            asm.sub_gpr64(R9, Rbx);

            // `active_vecs <= 22` (>= 31% all-zero 32B vectors) -> SparseSkip; else -> Branchless!
            asm.cmp_imm_gpr64(R12, 22);
            asm.jbe(sparse_entry);
            asm.jmp(branchless_entry);

            asm.bind_label(short_tail);
            asm.test_gpr64(R9, R9);
            asm.jz(epilogue);
            asm.mov_gpr64(Rbx, R9);
            asm.xor_zero_gpr(R9);
            if ((hi as usize) - (lo as usize) + 1) <= 24 {
                asm.jmp(sparse_entry);
            } else {
                asm.jmp(branchless_entry);
            }

            asm.bind_label(sparse_entry);
            emit_sparse_window(asm, after_window);

            asm.bind_label(branchless_entry);
            emit_branchless_window(asm, after_window);

            asm.bind_label(after_window);
            asm.test_gpr64(R9, R9);
            asm.jnz(macro_window);
        }
        DotEmitMode::ForceTautology => unreachable!(),
    }

    asm.bind_label(epilogue);
    asm.store_mem64(R13, 0, R10);
    asm.store_mem64(R13, 8, R11);
    asm.emit_win64_epilogue(&frame);
}

/// Adaptive dual-entry `W^X` AVX2 JIT kernel for `SELECT COUNT(*), SUM(x_u8 * w_i8) WHERE lo <= filter_u8 <= hi`.
pub struct JitFusedFilterDotI8 {
    lo: u8,
    hi: u8,
    query_presence: DomainPresence256,
    exec: ExecutableBuffer,
    fn_ptr: RawDotJitFn,
    fn_sparse: RawDotJitFn,
    fn_branchless: RawDotJitFn,
    fn_tautology: RawDotJitFn,
}

impl JitFusedFilterDotI8 {
    /// Compiles a multi-entry `W^X` x86-64 AVX2 page (`AdaptiveProbe`, `SparseSkip`, `Branchless`, `Tautology`).
    pub fn compile(lo: u8, hi: u8) -> Result<Self, JitFusionError> {
        let mut asm = X64Assembler::new();
        let query_presence = DomainPresence256::from_range(lo, hi);

        if lo > hi {
            asm.load_mem64(Rax, Rcx, 32);
            asm.xor_zero_gpr(R10);
            asm.store_mem64(Rax, 0, R10);
            asm.store_mem64(Rax, 8, R10);
            asm.ret();
            let exec = asm.finalize()?;
            let fn_ptr = unsafe { exec.as_fn::<RawDotJitFn>() };
            return Ok(Self {
                lo,
                hi,
                query_presence,
                exec,
                fn_ptr,
                fn_sparse: fn_ptr,
                fn_branchless: fn_ptr,
                fn_tautology: fn_ptr,
            });
        }

        // Offset 0: AdaptiveProbe primary entry (compatible with raw `as_ptr()` ABI tests!)
        emit_dot_entry_fn(&mut asm, lo, hi, DotEmitMode::AdaptiveProbe);
        asm.align_with_int3(16);
        let sparse_off = asm.current_offset();
        emit_dot_entry_fn(&mut asm, lo, hi, DotEmitMode::ForceSparseSkip);
        asm.align_with_int3(16);
        let branchless_off = asm.current_offset();
        emit_dot_entry_fn(&mut asm, lo, hi, DotEmitMode::ForceBranchless);
        asm.align_with_int3(16);
        let tautology_off = asm.current_offset();
        emit_dot_entry_fn(&mut asm, lo, hi, DotEmitMode::ForceTautology);

        let exec = asm.finalize()?;
        let fn_ptr = unsafe { exec.as_fn::<RawDotJitFn>() };
        let fn_sparse = unsafe { exec.as_fn_at_offset::<RawDotJitFn>(sparse_off) };
        let fn_branchless = unsafe { exec.as_fn_at_offset::<RawDotJitFn>(branchless_off) };
        let fn_tautology = unsafe { exec.as_fn_at_offset::<RawDotJitFn>(tautology_off) };

        Ok(Self {
            lo,
            hi,
            query_presence,
            exec,
            fn_ptr,
            fn_sparse,
            fn_branchless,
            fn_tautology,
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

    #[inline]
    pub fn sparse_fn_ptr(&self) -> RawDotJitFn {
        self.fn_sparse
    }

    #[inline]
    pub fn branchless_fn_ptr(&self) -> RawDotJitFn {
        self.fn_branchless
    }

    #[inline]
    fn eval_slice_with_fn(
        &self,
        entry: RawDotJitFn,
        filter_u8: &[u8],
        x_u8: &[u8],
        w_i8: &[i8],
    ) -> FusedDotResult {
        let n = filter_u8.len();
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
            unsafe { entry(&args) };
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

    /// Executes single-pass `SELECT COUNT(*), SUM(x_u8 * w_i8) WHERE lo <= filter_u8 <= hi`
    /// with live 32-vector match-density probing (`SparseSkip` vs `Branchless`).
    pub fn execute(&self, filter_u8: &[u8], x_u8: &[u8], w_i8: &[i8]) -> FusedDotResult {
        let n = filter_u8.len();
        assert_eq!(x_u8.len(), n, "x_u8.len() != filter_u8.len()");
        assert_eq!(w_i8.len(), n, "w_i8.len() != filter_u8.len()");
        if n == 0 || self.lo > self.hi {
            return FusedDotResult::default();
        }
        self.eval_slice_with_fn(self.fn_ptr, filter_u8, x_u8, w_i8)
    }

    /// Multi-threaded execution across `threads` persistent `SpinParkPool` workers (`< 80 ns` wakeup).
    pub fn execute_mt(
        &self,
        filter_u8: &[u8],
        x_u8: &[u8],
        w_i8: &[i8],
        threads: usize,
    ) -> FusedDotResult {
        let n = filter_u8.len();
        assert_eq!(x_u8.len(), n, "x_u8.len() != filter_u8.len()");
        assert_eq!(w_i8.len(), n, "w_i8.len() != filter_u8.len()");
        if n == 0 || self.lo > self.hi {
            return FusedDotResult::default();
        }
        if threads <= 1 || n < 4096 {
            return self.execute(filter_u8, x_u8, w_i8);
        }
        global_pool().parallel_chunks_reduce(
            n,
            32,
            threads,
            FusedDotResult::default(),
            |start, end| self.execute(&filter_u8[start..end], &x_u8[start..end], &w_i8[start..end]),
            |mut a, b| {
                a.count += b.count;
                a.dot += b.dot;
                a
            },
        )
    }

    /// Executes using [`FilterSynopsisIndex`] (`256-bit` [`DomainPresence256`] + ZoneMap per block):
    /// - Disjoint blocks (`!presence.may_intersect`) are skipped in **O(1) (`0` bytes read)**!
    /// - Full-cover blocks (`presence.is_subset_of`) run the **`Tautology` `W^X` entry (`0` `filter_u8` reads)**!
    /// - Partial blocks run the adaptive `SparseSkip` / `Branchless` `W^X` entry!
    pub fn execute_with_synopsis(
        &self,
        filter_u8: &[u8],
        synopsis: &FilterSynopsisIndex,
        x_u8: &[u8],
        w_i8: &[i8],
    ) -> FusedDotResult {
        let n = filter_u8.len();
        assert_eq!(synopsis.len(), n, "synopsis.len() != filter_u8.len()");
        assert_eq!(x_u8.len(), n, "x_u8.len() != filter_u8.len()");
        assert_eq!(w_i8.len(), n, "w_i8.len() != filter_u8.len()");
        if n == 0 || self.lo > self.hi {
            return FusedDotResult::default();
        }
        self.eval_synopsis_blocks(filter_u8, synopsis, x_u8, w_i8, 0, synopsis.blocks().len())
    }

    /// Multi-threaded synopsis-accelerated execution across persistent `SpinParkPool` workers.
    pub fn execute_with_synopsis_mt(
        &self,
        filter_u8: &[u8],
        synopsis: &FilterSynopsisIndex,
        x_u8: &[u8],
        w_i8: &[i8],
        threads: usize,
    ) -> FusedDotResult {
        let n = filter_u8.len();
        assert_eq!(synopsis.len(), n, "synopsis.len() != filter_u8.len()");
        assert_eq!(x_u8.len(), n, "x_u8.len() != filter_u8.len()");
        assert_eq!(w_i8.len(), n, "w_i8.len() != filter_u8.len()");
        if n == 0 || self.lo > self.hi {
            return FusedDotResult::default();
        }
        let nb = synopsis.blocks().len();
        if threads <= 1 || nb <= 1 {
            return self.execute_with_synopsis(filter_u8, synopsis, x_u8, w_i8);
        }
        global_pool().parallel_chunks_reduce(
            nb,
            1,
            threads,
            FusedDotResult::default(),
            |b_start, b_end| {
                self.eval_synopsis_blocks(filter_u8, synopsis, x_u8, w_i8, b_start, b_end)
            },
            |mut a, b| {
                a.count += b.count;
                a.dot += b.dot;
                a
            },
        )
    }

    fn eval_synopsis_blocks(
        &self,
        filter_u8: &[u8],
        synopsis: &FilterSynopsisIndex,
        x_u8: &[u8],
        w_i8: &[i8],
        b_start: usize,
        b_end: usize,
    ) -> FusedDotResult {
        let gran = synopsis.block_rows();
        let blocks = synopsis.blocks();
        let n = filter_u8.len();
        let mut total = FusedDotResult::default();

        for b_idx in b_start..b_end {
            let blk = &blocks[b_idx];
            if self.hi < blk.min_val || self.lo > blk.max_val {
                continue;
            }
            if !blk.presence.may_intersect(&self.query_presence) {
                continue;
            }
            let row_start = b_idx * gran;
            let row_end = (row_start + gran).min(n);
            let f_s = &filter_u8[row_start..row_end];
            let x_s = &x_u8[row_start..row_end];
            let w_s = &w_i8[row_start..row_end];

            let part = if (self.lo <= blk.min_val && self.hi >= blk.max_val)
                || blk.presence.is_subset_of(&self.query_presence)
            {
                self.eval_slice_with_fn(self.fn_tautology, f_s, x_s, w_s)
            } else {
                self.eval_slice_with_fn(self.fn_ptr, f_s, x_s, w_s)
            };
            total.count += part.count;
            total.dot += part.dot;
        }
        total
    }
}
