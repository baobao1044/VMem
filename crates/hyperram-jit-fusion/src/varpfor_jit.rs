// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Direct `VarWidthPforColumn` Zero-Auxiliary-Array Fused `W^X` Machine-Code JIT Kernels:
//! - [`JitVarPforFilterGroupBySum`] (`1..=65,536` groups — natively supporting `> 64` groups!)
//! - [`JitVarPforFilterDotI8`] (`SELECT COUNT(*), SUM(x * w_i8) WHERE ...` over `&VarWidthPforColumn`)
//! - [`JitVarPforFilterSum`] (`SELECT COUNT(*), SUM(val) WHERE ...` over `&VarWidthPforColumn`)
//!
//! ### Zero-Auxiliary-Projection Architecture (Eliminating `+11.60 MiB` ClickBench Projections)
//! Instead of materializing full-column `refresh_res_synopsis_u8` or `response_base_u16 + patches`
//! buffers in DRAM, execution proceeds per 1024-tuple compressed block:
//! 1. Evaluates 1 or more [`VarPforPredicate`]s directly against `VarWidthPforColumn` ZoneMaps and
//!    compressed bit-packed payloads into a `128-byte` (`[u64; 16]`) 1024-bit block bitmap,
//!    short-circuiting disjoint blocks in **O(1) (`0` value/group bytes read)**.
//! 2. Unpacks surviving `val_col` (and optional `VarWidthPforColumn` `group_col`) blocks ONLY into a
//!    `4 KiB` (`[u32; 1024]`) L1d stack buffer (`0` heap allocations, `0` DRAM writebacks) and hands
//!    control directly to sealed `PAGE_EXECUTE_READ` `W^X` x86-64 machine code (`64-bit tzcnt`
//!    bitmask scatter-aggregation with baked `num_groups` bounds protection).
//! 3. Scales across 8+ threads with `< 80 ns` wakeup via `hyperram_varpfor::global_pool()`.

use hyperram_varpfor::{global_pool, BlockMaskKind, VarWidthPforColumn, VARPFOR_BLOCK_LEN};

use crate::asm::{
    Gpr::{R10, R11, R12, R13, R8, R9, Rax, Rbx, Rcx, Rdx},
    X64Assembler,
};
use crate::dot_jit::FusedDotResult;
use crate::wx_mem::{ExecutableBuffer, JitFusionError};

/// Maximum direct-array GroupBy cardinality supported by [`JitVarPforFilterGroupBySum`] (`65,536` groups).
pub const MAX_VARPFOR_GROUPS: usize = 65_536;

/// Exact `(count, sum)` output of [`JitVarPforFilterSum`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusedSumResult {
    pub count: u64,
    pub sum: u64,
}

/// Predicate evaluated directly on a [`VarWidthPforColumn`] block without materializing columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarPforPredicate {
    /// `lo <= x <= hi`
    Between { lo: u32, hi: u32 },
    /// `x >= thr`
    Ge(u32),
    /// `x <= thr`
    Le(u32),
    /// `x == val`
    Eq(u32),
    /// `x != val`
    Ne(u32),
}

impl VarPforPredicate {
    #[inline]
    pub const fn between(lo: u32, hi: u32) -> Self {
        Self::Between { lo, hi }
    }

    #[inline]
    pub const fn ge(thr: u32) -> Self {
        Self::Ge(thr)
    }

    #[inline]
    pub const fn le(thr: u32) -> Self {
        Self::Le(thr)
    }

    #[inline]
    pub const fn eq_val(val: u32) -> Self {
        Self::Eq(val)
    }

    #[inline]
    pub const fn ne_val(val: u32) -> Self {
        Self::Ne(val)
    }

    #[inline]
    pub const fn eval_scalar(self, x: u32) -> bool {
        match self {
            Self::Between { lo, hi } => x >= lo && x <= hi,
            Self::Ge(t) => x >= t,
            Self::Le(t) => x <= t,
            Self::Eq(v) => x == v,
            Self::Ne(v) => x != v,
        }
    }
}

#[inline]
fn fill_all_ones_mask(mask: &mut [u64; 16], blen: usize) {
    let full_words = blen >> 6;
    for slot in &mut mask[..full_words] {
        *slot = u64::MAX;
    }
    if full_words < 16 {
        let rem = blen & 63;
        mask[full_words] = if rem == 0 { 0 } else { (1u64 << rem) - 1 };
        for slot in &mut mask[(full_words + 1)..16] {
            *slot = 0;
        }
    }
}

#[inline]
fn eval_single_pred_block(
    col: &VarWidthPforColumn,
    pred: VarPforPredicate,
    b_idx: usize,
    mask_out: &mut [u64; 16],
) -> BlockMaskKind {
    match pred {
        VarPforPredicate::Between { lo, hi } => {
            col.eval_block_between_bitmap(b_idx, lo, hi, mask_out)
        }
        VarPforPredicate::Ge(thr) => {
            col.eval_block_between_bitmap(b_idx, thr, u32::MAX, mask_out)
        }
        VarPforPredicate::Le(thr) => col.eval_block_between_bitmap(b_idx, 0, thr, mask_out),
        VarPforPredicate::Eq(val) => col.eval_block_between_bitmap(b_idx, val, val, mask_out),
        VarPforPredicate::Ne(val) => {
            let (bmin, bmax) = col.block_value_bounds(b_idx);
            let blen = col.block_len_at(b_idx);
            if val < bmin || val > bmax {
                return BlockMaskKind::AllOnes(blen);
            }
            if bmin == val && bmax == val {
                return BlockMaskKind::AllZero;
            }
            match col.eval_block_between_bitmap(b_idx, val, val, mask_out) {
                BlockMaskKind::AllZero => BlockMaskKind::AllOnes(blen),
                BlockMaskKind::AllOnes(_) => BlockMaskKind::AllZero,
                BlockMaskKind::Partial => {
                    for w in mask_out.iter_mut() {
                        *w = !*w;
                    }
                    if blen < VARPFOR_BLOCK_LEN {
                        let w_idx = blen >> 6;
                        let bit = blen & 63;
                        if w_idx < 16 {
                            mask_out[w_idx] &= if bit == 0 { 0 } else { (1u64 << bit) - 1 };
                            for slot in &mut mask_out[(w_idx + 1)..16] {
                                *slot = 0;
                            }
                        }
                    }
                    if mask_out.iter().all(|&w| w == 0) {
                        BlockMaskKind::AllZero
                    } else {
                        BlockMaskKind::Partial
                    }
                }
            }
        }
    }
}

/// Evaluates a conjunction of `0..N` [`VarPforPredicate`]s on block `b_idx` with O(1) ZoneMap short-circuiting.
#[inline]
fn eval_conjunction_block(
    predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
    b_idx: usize,
    blen: usize,
    mask_out: &mut [u64; 16],
) -> BlockMaskKind {
    if predicates.is_empty() {
        return BlockMaskKind::AllOnes(blen);
    }

    // Pass 0: quick O(1) ZoneMap check across ALL predicates before unpacking ANY column!
    for &(col, pred) in predicates {
        let (bmin, bmax) = col.block_value_bounds(b_idx);
        let impossible = match pred {
            VarPforPredicate::Between { lo, hi } => lo > hi || hi < bmin || lo > bmax,
            VarPforPredicate::Ge(t) => t > bmax,
            VarPforPredicate::Le(t) => t < bmin,
            VarPforPredicate::Eq(v) => v < bmin || v > bmax,
            VarPforPredicate::Ne(v) => bmin == v && bmax == v,
        };
        if impossible {
            return BlockMaskKind::AllZero;
        }
    }

    let mut have_partial = false;
    let mut tmp = [0u64; 16];

    for &(col, pred) in predicates {
        if !have_partial {
            match eval_single_pred_block(col, pred, b_idx, mask_out) {
                BlockMaskKind::AllZero => return BlockMaskKind::AllZero,
                BlockMaskKind::AllOnes(_) => {}
                BlockMaskKind::Partial => {
                    have_partial = true;
                }
            }
        } else {
            match eval_single_pred_block(col, pred, b_idx, &mut tmp) {
                BlockMaskKind::AllZero => return BlockMaskKind::AllZero,
                BlockMaskKind::AllOnes(_) => {}
                BlockMaskKind::Partial => {
                    let mut any = 0u64;
                    for w in 0..16 {
                        mask_out[w] &= tmp[w];
                        any |= mask_out[w];
                    }
                    if any == 0 {
                        return BlockMaskKind::AllZero;
                    }
                }
            }
        }
    }

    if have_partial {
        BlockMaskKind::Partial
    } else {
        BlockMaskKind::AllOnes(blen)
    }
}

// =========================================================================================
// 1. `JitVarPforFilterGroupBySum` (`1..=65,536` Groups, Zero Auxiliary Projections!)
// =========================================================================================

#[repr(C)]
struct VarPforBlockGroupByArgs {
    mask_ptr: *const u64,
    group_ptr: *const u8,
    val_u32_ptr: *const u32,
    counts_ptr: *mut u64,
    sums_ptr: *mut u64,
}

type RawVarPforBlockGroupByFn = unsafe extern "win64" fn(args: *const VarPforBlockGroupByArgs);

fn emit_bitmask1024_groupby_fn(asm: &mut X64Assembler, num_groups: usize, group_is_u32: bool) {
    let frame = asm.emit_win64_prologue(&[R12, R13], &[]);

    asm.load_mem64(R12, Rcx, 0);  // mask_ptr (&[u64; 16])
    asm.load_mem64(R10, Rcx, 8);  // group_ptr (&[u8] or &[u32])
    asm.load_mem64(R11, Rcx, 16); // val_u32_ptr (&[u32; 1024])
    asm.load_mem64(R8, Rcx, 24);  // counts_ptr (&mut [u64])
    asm.load_mem64(R9, Rcx, 32);  // sums_ptr (&mut [u64])
    asm.xor_zero_gpr(R13);        // base_row = 0, 64, ..., 960

    let word_loop = asm.create_label();
    let bit_loop = asm.create_label();
    let skip_bit = asm.create_label();
    let next_word = asm.create_label();
    let done_lbl = asm.create_label();

    asm.bind_label(word_loop);
    asm.cmp_imm_gpr64(R13, VARPFOR_BLOCK_LEN as i32);
    asm.jae(done_lbl);

    // Load 64-row match bitmask from `[r12]` (exercises ModR/M `rm=4` SIB `0x24`!)
    asm.load_mem64(Rax, R12, 0);
    asm.add_imm_gpr64(R12, 8);
    asm.test_gpr64(Rax, Rax);
    asm.jz(next_word);

    asm.bind_label(bit_loop);
    asm.tzcnt_gpr64(Rcx, Rax);
    asm.add_gpr64(Rcx, R13); // rcx = row in 0..1023

    if group_is_u32 {
        asm.mov_u32_sib4(Rdx, R10, Rcx);
        asm.cmp_imm_gpr32(Rdx, num_groups as u32);
        asm.jae(skip_bit);
    } else {
        asm.movzx_u8_sib(Rdx, R10, Rcx);
        if num_groups < 256 {
            asm.cmp_imm_gpr32(Rdx, num_groups as u32);
            asm.jae(skip_bit);
        }
    }

    asm.add_mem64_sib8_imm8(R8, Rdx, 1);
    asm.mov_u32_sib4(Rcx, R11, Rcx);
    asm.add_mem64_sib8_gpr(R9, Rdx, Rcx);

    asm.bind_label(skip_bit);
    asm.clear_lowest_bit_gpr64(Rax, Rcx);
    asm.jnz(bit_loop);

    asm.bind_label(next_word);
    asm.add_imm_gpr64(R13, 64);
    asm.jmp(word_loop);

    asm.bind_label(done_lbl);
    asm.emit_win64_epilogue(&frame);
}

/// Direct-`VarWidthPforColumn` `W^X` machine-code `Filter + GroupBy + Count/Sum` kernel supporting
/// **`1..=65,536` (`> 64`) groups** with **zero auxiliary uncompressed projection arrays**.
pub struct JitVarPforFilterGroupBySum {
    num_groups: usize,
    exec: ExecutableBuffer,
    fn_group_u8: RawVarPforBlockGroupByFn,
    fn_group_u32: RawVarPforBlockGroupByFn,
}

impl JitVarPforFilterGroupBySum {
    /// Compiles a dual-entry (`u8` group key + `u32`/`VarWidthPforColumn` group key) `W^X` kernel
    /// for `1 <= num_groups <= MAX_VARPFOR_GROUPS` (`65,536`).
    pub fn compile(num_groups: usize) -> Result<Self, JitFusionError> {
        if num_groups == 0 || num_groups > MAX_VARPFOR_GROUPS {
            return Err(JitFusionError::InvalidNumGroups(num_groups));
        }

        let mut asm = X64Assembler::new();
        emit_bitmask1024_groupby_fn(&mut asm, num_groups, false);
        asm.align_with_int3(16);
        let u32_off = asm.current_offset();
        emit_bitmask1024_groupby_fn(&mut asm, num_groups, true);

        let exec = asm.finalize()?;
        let fn_group_u8 = unsafe { exec.as_fn::<RawVarPforBlockGroupByFn>() };
        let fn_group_u32 = unsafe { exec.as_fn_at_offset::<RawVarPforBlockGroupByFn>(u32_off) };

        Ok(Self {
            num_groups,
            exec,
            fn_group_u8,
            fn_group_u32,
        })
    }

    #[inline]
    pub fn num_groups(&self) -> usize {
        self.num_groups
    }

    #[inline]
    pub fn executable_buffer(&self) -> &ExecutableBuffer {
        &self.exec
    }

    fn validate_columns(
        &self,
        n: usize,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        counts_len: usize,
        sums_len: usize,
    ) {
        assert!(
            counts_len >= self.num_groups,
            "counts.len() ({counts_len}) < num_groups ({})",
            self.num_groups
        );
        assert!(
            sums_len >= self.num_groups,
            "sums.len() ({sums_len}) < num_groups ({})",
            self.num_groups
        );
        for &(c, _) in predicates {
            assert_eq!(c.len(), n, "predicate VarWidthPforColumn len mismatch");
        }
    }

    fn eval_blocks_group_u8(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        group_u8: &[u8],
        val_col: &VarWidthPforColumn,
        b_start: usize,
        b_end: usize,
        counts: &mut [u64],
        sums: &mut [u64],
    ) {
        let mut mask = [0u64; 16];
        let mut val_buf = [0u32; VARPFOR_BLOCK_LEN];

        for b_idx in b_start..b_end {
            let blen = val_col.block_len_at(b_idx);
            match eval_conjunction_block(predicates, b_idx, blen, &mut mask) {
                BlockMaskKind::AllZero => continue,
                BlockMaskKind::AllOnes(_) => fill_all_ones_mask(&mut mask, blen),
                BlockMaskKind::Partial => {}
            }

            val_col.decode_block_u32(b_idx, &mut val_buf);
            let row_off = b_idx * VARPFOR_BLOCK_LEN;
            let args = VarPforBlockGroupByArgs {
                mask_ptr: mask.as_ptr(),
                group_ptr: unsafe { group_u8.as_ptr().add(row_off) },
                val_u32_ptr: val_buf.as_ptr(),
                counts_ptr: counts.as_mut_ptr(),
                sums_ptr: sums.as_mut_ptr(),
            };
            unsafe { (self.fn_group_u8)(&args) };
        }
    }

    fn eval_blocks_all_pfor(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        group_col: &VarWidthPforColumn,
        val_col: &VarWidthPforColumn,
        b_start: usize,
        b_end: usize,
        counts: &mut [u64],
        sums: &mut [u64],
    ) {
        let mut mask = [0u64; 16];
        let mut grp_buf = [0u32; VARPFOR_BLOCK_LEN];
        let mut val_buf = [0u32; VARPFOR_BLOCK_LEN];

        for b_idx in b_start..b_end {
            let blen = val_col.block_len_at(b_idx);
            match eval_conjunction_block(predicates, b_idx, blen, &mut mask) {
                BlockMaskKind::AllZero => continue,
                BlockMaskKind::AllOnes(_) => fill_all_ones_mask(&mut mask, blen),
                BlockMaskKind::Partial => {}
            }

            group_col.decode_block_u32(b_idx, &mut grp_buf);
            val_col.decode_block_u32(b_idx, &mut val_buf);
            let args = VarPforBlockGroupByArgs {
                mask_ptr: mask.as_ptr(),
                group_ptr: grp_buf.as_ptr() as *const u8,
                val_u32_ptr: val_buf.as_ptr(),
                counts_ptr: counts.as_mut_ptr(),
                sums_ptr: sums.as_mut_ptr(),
            };
            unsafe { (self.fn_group_u32)(&args) };
        }
    }

    /// Executes `SELECT group_u8, COUNT(*), SUM(val_col) WHERE predicates... GROUP BY group_u8`
    /// directly over `&VarWidthPforColumn` columns with `0` auxiliary projection arrays!
    pub fn execute_pfor(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        group_u8: &[u8],
        val_col: &VarWidthPforColumn,
        counts: &mut [u64],
        sums: &mut [u64],
    ) {
        let n = val_col.len();
        assert_eq!(group_u8.len(), n, "group_u8.len() != val_col.len()");
        self.validate_columns(n, predicates, counts.len(), sums.len());
        if n == 0 {
            return;
        }
        self.eval_blocks_group_u8(
            predicates,
            group_u8,
            val_col,
            0,
            val_col.num_blocks(),
            counts,
            sums,
        );
    }

    /// Multi-threaded direct-`VarWidthPforColumn` GroupBy (`u8` group keys) across persistent `SpinParkPool`.
    pub fn execute_pfor_mt(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        group_u8: &[u8],
        val_col: &VarWidthPforColumn,
        counts: &mut [u64],
        sums: &mut [u64],
        threads: usize,
    ) {
        let n = val_col.len();
        assert_eq!(group_u8.len(), n, "group_u8.len() != val_col.len()");
        self.validate_columns(n, predicates, counts.len(), sums.len());
        let nb = val_col.num_blocks();
        if n == 0 {
            return;
        }
        if threads <= 1 || nb <= 1 {
            self.eval_blocks_group_u8(predicates, group_u8, val_col, 0, nb, counts, sums);
            return;
        }
        let ng = self.num_groups;
        let pool = global_pool();
        let nt = threads.min(pool.max_threads()).min(nb);
        if nt <= 1 {
            self.eval_blocks_group_u8(predicates, group_u8, val_col, 0, nb, counts, sums);
            return;
        }
        let blocks_per_worker = nb.div_ceil(nt);
        let actual_workers = nb.div_ceil(blocks_per_worker);

        let (tc, ts) = pool.map_reduce(
            actual_workers,
            (Vec::<u64>::new(), Vec::<u64>::new()),
            |tid, _| {
                let b_start = tid * blocks_per_worker;
                let b_end = (b_start + blocks_per_worker).min(nb);
                let mut c = vec![0u64; ng];
                let mut s = vec![0u64; ng];
                self.eval_blocks_group_u8(
                    predicates, group_u8, val_col, b_start, b_end, &mut c, &mut s,
                );
                (c, s)
            },
            |(mut ac, mut as_), (bc, bs)| {
                if ac.is_empty() {
                    (bc, bs)
                } else {
                    for g in 0..ng {
                        ac[g] += bc[g];
                        as_[g] += bs[g];
                    }
                    (ac, as_)
                }
            },
        );
        for g in 0..ng {
            counts[g] += tc[g];
            sums[g] += ts[g];
        }
    }

    /// Executes `Filter + GroupBy + Count/Sum` when **ALL** columns (predicates, `group_col` with
    /// up to `65,536` `> 64` groups, and `val_col`) are compressed [`VarWidthPforColumn`]s!
    pub fn execute_all_pfor(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        group_col: &VarWidthPforColumn,
        val_col: &VarWidthPforColumn,
        counts: &mut [u64],
        sums: &mut [u64],
    ) {
        let n = val_col.len();
        assert_eq!(group_col.len(), n, "group_col.len() != val_col.len()");
        self.validate_columns(n, predicates, counts.len(), sums.len());
        if n == 0 {
            return;
        }
        self.eval_blocks_all_pfor(
            predicates,
            group_col,
            val_col,
            0,
            val_col.num_blocks(),
            counts,
            sums,
        );
    }

    /// Multi-threaded all-`VarWidthPforColumn` GroupBy (`1..=65,536` groups) across persistent `SpinParkPool`.
    pub fn execute_all_pfor_mt(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        group_col: &VarWidthPforColumn,
        val_col: &VarWidthPforColumn,
        counts: &mut [u64],
        sums: &mut [u64],
        threads: usize,
    ) {
        let n = val_col.len();
        assert_eq!(group_col.len(), n, "group_col.len() != val_col.len()");
        self.validate_columns(n, predicates, counts.len(), sums.len());
        let nb = val_col.num_blocks();
        if n == 0 {
            return;
        }
        if threads <= 1 || nb <= 1 {
            self.eval_blocks_all_pfor(predicates, group_col, val_col, 0, nb, counts, sums);
            return;
        }
        let ng = self.num_groups;
        let pool = global_pool();
        let nt = threads.min(pool.max_threads()).min(nb);
        if nt <= 1 {
            self.eval_blocks_all_pfor(predicates, group_col, val_col, 0, nb, counts, sums);
            return;
        }
        let blocks_per_worker = nb.div_ceil(nt);
        let actual_workers = nb.div_ceil(blocks_per_worker);

        let (tc, ts) = pool.map_reduce(
            actual_workers,
            (Vec::<u64>::new(), Vec::<u64>::new()),
            |tid, _| {
                let b_start = tid * blocks_per_worker;
                let b_end = (b_start + blocks_per_worker).min(nb);
                let mut c = vec![0u64; ng];
                let mut s = vec![0u64; ng];
                self.eval_blocks_all_pfor(
                    predicates, group_col, val_col, b_start, b_end, &mut c, &mut s,
                );
                (c, s)
            },
            |(mut ac, mut as_), (bc, bs)| {
                if ac.is_empty() {
                    (bc, bs)
                } else {
                    for g in 0..ng {
                        ac[g] += bc[g];
                        as_[g] += bs[g];
                    }
                    (ac, as_)
                }
            },
        );
        for g in 0..ng {
            counts[g] += tc[g];
            sums[g] += ts[g];
        }
    }
}

// =========================================================================================
// 2. `JitVarPforFilterSum` (Direct Compressed-Domain `COUNT(*) + SUM(val_col)`)
// =========================================================================================

#[repr(C)]
struct VarPforBlockSumArgs {
    mask_ptr: *const u64,
    val_u32_ptr: *const u32,
    out_ptr: *mut FusedSumResult,
}

type RawVarPforBlockSumFn = unsafe extern "win64" fn(args: *const VarPforBlockSumArgs);

/// Direct-`VarWidthPforColumn` `W^X` JIT kernel for `SELECT COUNT(*), SUM(val_col) WHERE predicates...`.
pub struct JitVarPforFilterSum {
    exec: ExecutableBuffer,
    fn_ptr: RawVarPforBlockSumFn,
}

impl JitVarPforFilterSum {
    pub fn compile() -> Result<Self, JitFusionError> {
        let mut asm = X64Assembler::new();
        let frame = asm.emit_win64_prologue(&[R12, R13], &[]);

        asm.load_mem64(R12, Rcx, 0);  // mask_ptr
        asm.load_mem64(R11, Rcx, 8);  // val_u32_ptr
        asm.load_mem64(R9, Rcx, 16);  // out_ptr
        asm.xor_zero_gpr(R13);        // base_row = 0..1024
        asm.xor_zero_gpr(R10);        // count
        asm.xor_zero_gpr(R8);         // sum

        let word_loop = asm.create_label();
        let bit_loop = asm.create_label();
        let next_word = asm.create_label();
        let done_lbl = asm.create_label();

        asm.bind_label(word_loop);
        asm.cmp_imm_gpr64(R13, VARPFOR_BLOCK_LEN as i32);
        asm.jae(done_lbl);

        asm.load_mem64(Rax, R12, 0);
        asm.add_imm_gpr64(R12, 8);
        asm.test_gpr64(Rax, Rax);
        asm.jz(next_word);

        asm.bind_label(bit_loop);
        asm.tzcnt_gpr64(Rcx, Rax);
        asm.add_gpr64(Rcx, R13);
        asm.inc_gpr64(R10);
        asm.mov_u32_sib4(Rdx, R11, Rcx);
        asm.add_gpr64(R8, Rdx);
        asm.clear_lowest_bit_gpr64(Rax, Rcx);
        asm.jnz(bit_loop);

        asm.bind_label(next_word);
        asm.add_imm_gpr64(R13, 64);
        asm.jmp(word_loop);

        asm.bind_label(done_lbl);
        asm.store_mem64(R9, 0, R10);
        asm.store_mem64(R9, 8, R8);
        asm.emit_win64_epilogue(&frame);

        let exec = asm.finalize()?;
        let fn_ptr = unsafe { exec.as_fn::<RawVarPforBlockSumFn>() };
        Ok(Self { exec, fn_ptr })
    }

    #[inline]
    pub fn executable_buffer(&self) -> &ExecutableBuffer {
        &self.exec
    }

    fn eval_block_range(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        val_col: &VarWidthPforColumn,
        b_start: usize,
        b_end: usize,
    ) -> FusedSumResult {
        let mut total = FusedSumResult::default();
        let mut mask = [0u64; 16];
        let mut val_buf = [0u32; VARPFOR_BLOCK_LEN];

        for b_idx in b_start..b_end {
            let blen = val_col.block_len_at(b_idx);
            match eval_conjunction_block(predicates, b_idx, blen, &mut mask) {
                BlockMaskKind::AllZero => continue,
                BlockMaskKind::AllOnes(n) => {
                    // Pure homomorphic compressed-domain sum (0 unpacking)!
                    total.count += n as u64;
                    total.sum += val_col.sum_block_range(b_idx, b_idx + 1);
                }
                BlockMaskKind::Partial => {
                    val_col.decode_block_u32(b_idx, &mut val_buf);
                    let mut part = FusedSumResult::default();
                    let args = VarPforBlockSumArgs {
                        mask_ptr: mask.as_ptr(),
                        val_u32_ptr: val_buf.as_ptr(),
                        out_ptr: &mut part as *mut FusedSumResult,
                    };
                    unsafe { (self.fn_ptr)(&args) };
                    total.count += part.count;
                    total.sum += part.sum;
                }
            }
        }
        total
    }

    pub fn execute(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        val_col: &VarWidthPforColumn,
    ) -> FusedSumResult {
        let n = val_col.len();
        for &(c, _) in predicates {
            assert_eq!(c.len(), n, "predicate VarWidthPforColumn len mismatch");
        }
        if n == 0 {
            return FusedSumResult::default();
        }
        self.eval_block_range(predicates, val_col, 0, val_col.num_blocks())
    }

    pub fn execute_mt(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        val_col: &VarWidthPforColumn,
        threads: usize,
    ) -> FusedSumResult {
        let n = val_col.len();
        for &(c, _) in predicates {
            assert_eq!(c.len(), n, "predicate VarWidthPforColumn len mismatch");
        }
        let nb = val_col.num_blocks();
        if n == 0 {
            return FusedSumResult::default();
        }
        if threads <= 1 || nb <= 1 {
            return self.eval_block_range(predicates, val_col, 0, nb);
        }
        global_pool().parallel_chunks_reduce(
            nb,
            1,
            threads,
            FusedSumResult::default(),
            |b_start, b_end| self.eval_block_range(predicates, val_col, b_start, b_end),
            |mut a, b| {
                a.count += b.count;
                a.sum += b.sum;
                a
            },
        )
    }
}

// =========================================================================================
// 3. `JitVarPforFilterDotI8` (Direct Compressed-Domain `COUNT(*) + SUM(x * w_i8)`)
// =========================================================================================

#[repr(C)]
struct VarPforBlockDotArgs {
    mask_ptr: *const u64,
    x_ptr: *const u8,
    w_i8_ptr: *const i8,
    out_ptr: *mut FusedDotResult,
}

type RawVarPforBlockDotFn = unsafe extern "win64" fn(args: *const VarPforBlockDotArgs);

fn emit_bitmask1024_dot_fn(asm: &mut X64Assembler, x_is_u32: bool) {
    let frame = asm.emit_win64_prologue(&[R12, R13, Rbx], &[]);

    asm.load_mem64(R12, Rcx, 0);  // mask_ptr
    asm.load_mem64(R11, Rcx, 8);  // x_ptr (`*const u32` or `*const u8`)
    asm.load_mem64(R8, Rcx, 16);  // w_i8_ptr (`*const i8`)
    asm.load_mem64(R13, Rcx, 24); // out_ptr (`*mut FusedDotResult`,exercises `[r13]` mod=01 disp8=0!)
    asm.xor_zero_gpr(Rbx);        // base_row = 0..1024
    asm.xor_zero_gpr(R10);        // count
    asm.xor_zero_gpr(R9);         // dot (i64)

    let word_loop = asm.create_label();
    let bit_loop = asm.create_label();
    let next_word = asm.create_label();
    let done_lbl = asm.create_label();

    asm.bind_label(word_loop);
    asm.cmp_imm_gpr64(Rbx, VARPFOR_BLOCK_LEN as i32);
    asm.jae(done_lbl);

    asm.load_mem64(Rax, R12, 0);
    asm.add_imm_gpr64(R12, 8);
    asm.test_gpr64(Rax, Rax);
    asm.jz(next_word);

    asm.bind_label(bit_loop);
    asm.tzcnt_gpr64(Rcx, Rax);
    asm.add_gpr64(Rcx, Rbx); // rcx = row in 0..1023
    asm.inc_gpr64(R10);
    if x_is_u32 {
        asm.mov_u32_sib4(Rdx, R11, Rcx);
    } else {
        asm.movzx_u8_sib(Rdx, R11, Rcx);
    }
    asm.movsx_i8_sib(Rcx, R8, Rcx);
    asm.imul_gpr64(Rcx, Rdx);
    asm.add_gpr64(R9, Rcx);
    asm.clear_lowest_bit_gpr64(Rax, Rcx);
    asm.jnz(bit_loop);

    asm.bind_label(next_word);
    asm.add_imm_gpr64(Rbx, 64);
    asm.jmp(word_loop);

    asm.bind_label(done_lbl);
    asm.store_mem64(R13, 0, R10); // `[r13 + 0]` -> mod=01 disp8=0!
    asm.store_mem64(R13, 8, R9);
    asm.emit_win64_epilogue(&frame);
}

/// Direct-`VarWidthPforColumn` `W^X` JIT kernel for `SELECT COUNT(*), SUM(x * w_i8) WHERE predicates...`
/// (supporting both `&VarWidthPforColumn` full-32-bit `x` AND `&[u8]` `x` with `0` auxiliary projections!).
pub struct JitVarPforFilterDotI8 {
    exec: ExecutableBuffer,
    fn_x_u8: RawVarPforBlockDotFn,
    fn_x_u32: RawVarPforBlockDotFn,
}

impl JitVarPforFilterDotI8 {
    pub fn compile() -> Result<Self, JitFusionError> {
        let mut asm = X64Assembler::new();
        emit_bitmask1024_dot_fn(&mut asm, false);
        asm.align_with_int3(16);
        let u32_off = asm.current_offset();
        emit_bitmask1024_dot_fn(&mut asm, true);

        let exec = asm.finalize()?;
        let fn_x_u8 = unsafe { exec.as_fn::<RawVarPforBlockDotFn>() };
        let fn_x_u32 = unsafe { exec.as_fn_at_offset::<RawVarPforBlockDotFn>(u32_off) };
        Ok(Self {
            exec,
            fn_x_u8,
            fn_x_u32,
        })
    }

    #[inline]
    pub fn executable_buffer(&self) -> &ExecutableBuffer {
        &self.exec
    }

    fn eval_blocks_pfor(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        x_col: &VarWidthPforColumn,
        w_i8: &[i8],
        b_start: usize,
        b_end: usize,
    ) -> FusedDotResult {
        let mut total = FusedDotResult::default();
        let mut mask = [0u64; 16];
        let mut x_buf = [0u32; VARPFOR_BLOCK_LEN];

        for b_idx in b_start..b_end {
            let blen = x_col.block_len_at(b_idx);
            match eval_conjunction_block(predicates, b_idx, blen, &mut mask) {
                BlockMaskKind::AllZero => continue,
                BlockMaskKind::AllOnes(_) => fill_all_ones_mask(&mut mask, blen),
                BlockMaskKind::Partial => {}
            }

            x_col.decode_block_u32(b_idx, &mut x_buf);
            let row_off = b_idx * VARPFOR_BLOCK_LEN;
            let mut part = FusedDotResult::default();
            let args = VarPforBlockDotArgs {
                mask_ptr: mask.as_ptr(),
                x_ptr: x_buf.as_ptr() as *const u8,
                w_i8_ptr: unsafe { w_i8.as_ptr().add(row_off) },
                out_ptr: &mut part as *mut FusedDotResult,
            };
            unsafe { (self.fn_x_u32)(&args) };
            total.count += part.count;
            total.dot += part.dot;
        }
        total
    }

    fn eval_blocks_u8(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        num_blocks: usize,
        total_len: usize,
        x_u8: &[u8],
        w_i8: &[i8],
        b_start: usize,
        b_end: usize,
    ) -> FusedDotResult {
        debug_assert!(b_end <= num_blocks);
        let mut total = FusedDotResult::default();
        let mut mask = [0u64; 16];

        for b_idx in b_start..b_end {
            let row_off = b_idx * VARPFOR_BLOCK_LEN;
            let blen = (total_len - row_off).min(VARPFOR_BLOCK_LEN);
            match eval_conjunction_block(predicates, b_idx, blen, &mut mask) {
                BlockMaskKind::AllZero => continue,
                BlockMaskKind::AllOnes(_) => fill_all_ones_mask(&mut mask, blen),
                BlockMaskKind::Partial => {}
            }

            let mut part = FusedDotResult::default();
            let args = VarPforBlockDotArgs {
                mask_ptr: mask.as_ptr(),
                x_ptr: unsafe { x_u8.as_ptr().add(row_off) },
                w_i8_ptr: unsafe { w_i8.as_ptr().add(row_off) },
                out_ptr: &mut part as *mut FusedDotResult,
            };
            unsafe { (self.fn_x_u8)(&args) };
            total.count += part.count;
            total.dot += part.dot;
        }
        total
    }

    pub fn execute_pfor(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        x_col: &VarWidthPforColumn,
        w_i8: &[i8],
    ) -> FusedDotResult {
        let n = x_col.len();
        assert_eq!(w_i8.len(), n, "w_i8.len() != x_col.len()");
        for &(c, _) in predicates {
            assert_eq!(c.len(), n, "predicate VarWidthPforColumn len mismatch");
        }
        if n == 0 {
            return FusedDotResult::default();
        }
        self.eval_blocks_pfor(predicates, x_col, w_i8, 0, x_col.num_blocks())
    }

    pub fn execute_pfor_mt(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        x_col: &VarWidthPforColumn,
        w_i8: &[i8],
        threads: usize,
    ) -> FusedDotResult {
        let n = x_col.len();
        assert_eq!(w_i8.len(), n, "w_i8.len() != x_col.len()");
        for &(c, _) in predicates {
            assert_eq!(c.len(), n, "predicate VarWidthPforColumn len mismatch");
        }
        let nb = x_col.num_blocks();
        if n == 0 {
            return FusedDotResult::default();
        }
        if threads <= 1 || nb <= 1 {
            return self.eval_blocks_pfor(predicates, x_col, w_i8, 0, nb);
        }
        global_pool().parallel_chunks_reduce(
            nb,
            1,
            threads,
            FusedDotResult::default(),
            |b_start, b_end| self.eval_blocks_pfor(predicates, x_col, w_i8, b_start, b_end),
            |mut a, b| {
                a.count += b.count;
                a.dot += b.dot;
                a
            },
        )
    }

    pub fn execute_u8(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        x_u8: &[u8],
        w_i8: &[i8],
    ) -> FusedDotResult {
        let n = x_u8.len();
        assert_eq!(w_i8.len(), n, "w_i8.len() != x_u8.len()");
        for &(c, _) in predicates {
            assert_eq!(c.len(), n, "predicate VarWidthPforColumn len mismatch");
        }
        if n == 0 {
            return FusedDotResult::default();
        }
        let nb = n.div_ceil(VARPFOR_BLOCK_LEN);
        self.eval_blocks_u8(predicates, nb, n, x_u8, w_i8, 0, nb)
    }

    pub fn execute_u8_mt(
        &self,
        predicates: &[(&VarWidthPforColumn, VarPforPredicate)],
        x_u8: &[u8],
        w_i8: &[i8],
        threads: usize,
    ) -> FusedDotResult {
        let n = x_u8.len();
        assert_eq!(w_i8.len(), n, "w_i8.len() != x_u8.len()");
        for &(c, _) in predicates {
            assert_eq!(c.len(), n, "predicate VarWidthPforColumn len mismatch");
        }
        if n == 0 {
            return FusedDotResult::default();
        }
        let nb = n.div_ceil(VARPFOR_BLOCK_LEN);
        if threads <= 1 || nb <= 1 {
            return self.eval_blocks_u8(predicates, nb, n, x_u8, w_i8, 0, nb);
        }
        global_pool().parallel_chunks_reduce(
            nb,
            1,
            threads,
            FusedDotResult::default(),
            |b_start, b_end| self.eval_blocks_u8(predicates, nb, n, x_u8, w_i8, b_start, b_end),
            |mut a, b| {
                a.count += b.count;
                a.dot += b.dot;
                a
            },
        )
    }
}
