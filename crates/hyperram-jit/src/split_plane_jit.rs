// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Runtime-Specialized AVX2 JIT Kernel 1: `JitSplitPlaneFilterSum` over `8+4` Split-Plane Buffers.
//!
//! Specializes `SELECT COUNT(*), SUM(delta), SUM(scale_a * delta + add_c) WHERE delta_lo <= delta <= delta_hi`
//! directly over physically separated `high_nibbles` (`128 B / 256 tuples`) and `low_bytes` (`256 B / 256 tuples`)
//! planes:
//! - Bakes `lo_h`, `lo_l`, `hi_h`, `hi_l`, `scale_a`, and `add_c` directly into x86-64 + AVX2 machine code.
//! - Executes high-nibble AVX2 range pruning (`vptest` + `jz`) to skip loading `low_bytes` cache lines from DRAM
//!   whenever no element in a 32-tuple sub-vector falls inside `[lo_h ..= hi_h]`.
//! - Eliminates dead boundary checks at JIT compile time when `lo_l == 0` or `hi_l == 255`.
//! - Accumulates filtered `H_i` and `L_i` sums homomorphically via branchless `vpsadbw` (`256 * sum(H) + sum(L)`).

use crate::asm::{
    VolatileGpr::{R10, R11, R8, R9, Rax, Rcx, Rdx},
    VolatileYmm::{Ymm0, Ymm1, Ymm2, Ymm3, Ymm4, Ymm5},
    X64Assembler,
};
use crate::wx_mem::{ExecutableBuffer, JitError};

/// Number of tuples per `8+4` Split-Plane block.
pub const SPLIT_PLANE_BLOCK_LEN: usize = 256;

/// Contiguous `8+4` Split-Plane storage (`delta_i = 256 * H_i + L_i in 0..=4095`, `x_i = base + delta_i`).
///
/// Within each 256-tuple block:
/// - `high_nibbles` occupies 128 bytes organized as four 32-byte SIMD sub-blocks (`g in 0..4`):
///   `high_nibbles[blk*128 + 32*g + lane] = H_{64*g + lane} | (H_{64*g + 32 + lane} << 4)` for `lane in 0..32`,
///   aligning unpacked low/high nibble vectors 1-to-1 with `low_bytes[blk*256 + 64*g .. +64]` without shuffles.
/// - `low_bytes` occupies 256 bytes (`L_0 .. L_255`).
#[derive(Clone, Debug)]
pub struct SplitPlane8_4Blocks {
    len: usize,
    base: u32,
    num_blocks_256: usize,
    high_nibbles: Vec<u8>,
    low_bytes: Vec<u8>,
}

impl SplitPlane8_4Blocks {
    /// Encodes a `u32` slice whose deltas `data[i] - base` fit in 12 bits (`0..=4095`).
    pub fn from_u32_with_base(data: &[u32], base: u32) -> Self {
        let num_blocks_256 = data.len() / SPLIT_PLANE_BLOCK_LEN;
        let has_tail = (data.len() % SPLIT_PLANE_BLOCK_LEN) != 0;
        let total_padded_blocks = num_blocks_256 + usize::from(has_tail);

        let mut high_nibbles = vec![0u8; total_padded_blocks * 128];
        let mut low_bytes = vec![0u8; total_padded_blocks * 256];

        for (blk_idx, chunk) in data.chunks(SPLIT_PLANE_BLOCK_LEN).enumerate() {
            let mut deltas = [0u16; SPLIT_PLANE_BLOCK_LEN];
            for (i, &val) in chunk.iter().enumerate() {
                let d = val.checked_sub(base).expect("value below SplitPlane base");
                assert!(d <= 0x0FFF, "delta {d} exceeds 12-bit 8+4 Split-Plane range 0..=4095");
                deltas[i] = d as u16;
            }

            let h_base = blk_idx * 128;
            let l_base = blk_idx * 256;
            for i in 0..SPLIT_PLANE_BLOCK_LEN {
                low_bytes[l_base + i] = (deltas[i] & 0xFF) as u8;
            }
            for g in 0..4 {
                let elem_base = g * 64;
                let h_off = h_base + g * 32;
                for lane in 0..32 {
                    let h0 = ((deltas[elem_base + lane] >> 8) & 0x0F) as u8;
                    let h1 = ((deltas[elem_base + 32 + lane] >> 8) & 0x0F) as u8;
                    high_nibbles[h_off + lane] = h0 | (h1 << 4);
                }
            }
        }

        Self {
            len: data.len(),
            base,
            num_blocks_256,
            high_nibbles,
            low_bytes,
        }
    }

    /// Number of valid elements stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Uniform Frame-of-Reference `base` value.
    #[inline]
    pub fn base(&self) -> u32 {
        self.base
    }

    /// Number of full 256-tuple blocks (`self.len() / 256`).
    #[inline]
    pub fn num_full_blocks_256(&self) -> usize {
        self.num_blocks_256
    }

    /// Raw high-nibble plane slice (`128 B` per 256-tuple block).
    #[inline]
    pub fn high_nibbles(&self) -> &[u8] {
        &self.high_nibbles
    }

    /// Raw low-byte plane slice (`256 B` per 256-tuple block).
    #[inline]
    pub fn low_bytes(&self) -> &[u8] {
        &self.low_bytes
    }

    /// Decodes a single element `idx` (`base + 256 * H_idx + L_idx`).
    #[inline]
    pub fn get(&self, idx: usize) -> u32 {
        assert!(idx < self.len, "index {idx} out of bounds for len {}", self.len);
        let blk = idx >> 8;
        let in_blk = idx & 255;
        let g = in_blk >> 6;
        let in_64 = in_blk & 63;
        let packed_h = self.high_nibbles[blk * 128 + g * 32 + (in_64 & 31)];
        let h = if in_64 < 32 {
            packed_h & 0x0F
        } else {
            (packed_h >> 4) & 0x0F
        } as u32;
        let l = self.low_bytes[blk * 256 + in_blk] as u32;
        self.base + (h << 8) + l
    }
}

/// Parameters specialized into a [`JitSplitPlaneFilterSum`] machine-code kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JitSplitPlaneQuery {
    /// Inclusive lower 12-bit delta threshold (`delta_i >= delta_lo`).
    pub delta_lo: u32,
    /// Inclusive upper 12-bit delta threshold (`delta_i <= delta_hi`).
    pub delta_hi: u32,
    /// Linear scale multiplier `a` in `SUM(a * delta_i + add_c)`.
    pub scale_a: u32,
    /// Per-matching-tuple additive constant `c` in `SUM(a * delta_i + add_c)`
    /// (e.g. `scale_a as u64 * block_base as u64 + offset`).
    pub add_c: u64,
}

impl JitSplitPlaneQuery {
    /// Translates an absolute `[abs_lo, abs_hi]` filter and `SUM(scale_a * x_i + add_c)`
    /// over `x_i = block_base + delta_i` into delta-domain JIT query constants.
    pub fn for_absolute_range(
        block_base: u32,
        abs_lo: u32,
        abs_hi: u32,
        scale_a: u32,
        add_c: u64,
    ) -> Self {
        if abs_lo > abs_hi || abs_hi < block_base {
            return Self {
                delta_lo: 4096,
                delta_hi: 0,
                scale_a,
                add_c,
            };
        }
        let delta_lo = abs_lo.saturating_sub(block_base);
        let delta_hi = abs_hi - block_base;
        let effective_add_c = (scale_a as u64)
            .wrapping_mul(block_base as u64)
            .wrapping_add(add_c);
        Self {
            delta_lo,
            delta_hi,
            scale_a,
            add_c: effective_add_c,
        }
    }
}

/// Output written directly by the JIT-compiled `JitSplitPlaneFilterSum` kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SplitPlaneQueryResult {
    /// Number of tuples matching `delta_lo <= delta_i <= delta_hi`.
    pub count: u64,
    /// Exact sum of matching 12-bit deltas (`256 * sum(H_i) + sum(L_i)`).
    pub delta_sum: u64,
    /// Exact linear aggregation `scale_a * delta_sum + add_c * count`.
    pub transformed_sum: u64,
    /// Number of 32-byte `low_bytes` sub-vectors actually loaded from DRAM (out of `8 * num_blocks_256`).
    pub low_subvectors_touched: u64,
}

type RawSplitPlaneJitFn = unsafe extern "win64" fn(
    high_nibbles_ptr: *const u8,
    low_bytes_ptr: *const u8,
    num_blocks_256: usize,
    out_ptr: *mut SplitPlaneQueryResult,
) -> u64;

/// Runtime-compiled `W^X` x86-64 AVX2 machine-code kernel for `8+4` Split-Plane range filter + sum.
pub struct JitSplitPlaneFilterSum {
    query: JitSplitPlaneQuery,
    exec: ExecutableBuffer,
    fn_ptr: RawSplitPlaneJitFn,
}

impl JitSplitPlaneFilterSum {
    /// Compiles a specialized AVX2 machine-code kernel with `query` constants baked directly into instructions.
    pub fn compile(query: JitSplitPlaneQuery) -> Result<Self, JitError> {
        let mut asm = X64Assembler::new();

        // Windows x64 ABI entry registers:
        //   rcx = high_nibbles_ptr (*const u8)
        //   rdx = low_bytes_ptr    (*const u8)
        //   r8  = num_blocks_256   (usize)
        //   r9  = out_ptr          (*mut SplitPlaneQueryResult)

        // Constant-fold unsatisfiable predicate ranges at JIT compile time!
        if query.delta_lo > query.delta_hi || query.delta_lo > 0x0FFF {
            asm.xor_zero_gpr(Rax);
            asm.store_mem64(R9, 0, Rax);
            asm.store_mem64(R9, 8, Rax);
            asm.store_mem64(R9, 16, Rax);
            asm.store_mem64(R9, 24, Rax);
            asm.ret();
            let exec = asm.finalize()?;
            let fn_ptr = unsafe { exec.as_fn::<RawSplitPlaneJitFn>() };
            return Ok(Self {
                query,
                exec,
                fn_ptr,
            });
        }

        let eff_hi = query.delta_hi.min(0x0FFF);
        let lo_h = (query.delta_lo >> 8) as u8; // 0..=15
        let lo_l = (query.delta_lo & 0xFF) as u8; // 0..=255
        let hi_h = (eff_hi >> 8) as u8; // 0..=15
        let hi_l = (eff_hi & 0xFF) as u8; // 0..=255

        let c_nibble_0f = asm.add_splat_u8(0x0F);
        let c_lo_h_m1 = if lo_h > 0 {
            Some(asm.add_splat_u8(lo_h - 1))
        } else {
            None
        };
        let c_hi_h_p1 = if hi_h < 15 {
            Some(asm.add_splat_u8(hi_h + 1))
        } else {
            None
        };
        let c_lo_h = if lo_l > 0 {
            Some(asm.add_splat_u8(lo_h))
        } else {
            None
        };
        let c_lo_l = if lo_l > 0 {
            Some(asm.add_splat_u8(lo_l))
        } else {
            None
        };
        let c_hi_h = if hi_l < 255 {
            Some(asm.add_splat_u8(hi_h))
        } else {
            None
        };
        let c_hi_l = if hi_l < 255 {
            Some(asm.add_splat_u8(hi_l))
        } else {
            None
        };

        // Zero volatile accumulators:
        //   r10  = total match count
        //   r11  = low_subvectors_touched
        //   ymm3 = acc_high_sum (4 x u64)
        //   ymm4 = acc_low_sum  (4 x u64)
        asm.xor_zero_gpr(R10);
        asm.xor_zero_gpr(R11);
        asm.vpxor_zero(Ymm3);
        asm.vpxor_zero(Ymm4);

        let epilogue_label = asm.create_label();
        asm.test_gpr64(R8, R8);
        asm.jz(epilogue_label);

        // Each 256-tuple block consists of 4 x 64-tuple sub-chunks (32B high_nibbles + 64B low_bytes).
        asm.shl_imm_gpr64(R8, 2);

        let loop_label = asm.create_label();
        asm.bind_label(loop_label);

        // Emit Half 0 (elements 0..32: low nibbles of [rcx], low bytes at [rdx + 0])
        // and Half 1 (elements 32..64: high nibbles of [rcx], low bytes at [rdx + 32]).
        for half in 0..2 {
            let low_disp = half * 32;
            asm.vmovdqu_load(Ymm1, Rcx, 0);
            if half == 1 {
                asm.vpsrlw_imm(Ymm1, Ymm1, 4);
            }
            asm.vpand_rc(Ymm1, Ymm1, c_nibble_0f); // Ymm1 = H (32 bytes in 0..=15)

            let skip_half = asm.create_label();

            // High-nibble range filter: lo_h <= H <= hi_h -> Ymm2 = cand
            match (c_lo_h_m1, c_hi_h_p1) {
                (Some(c_lo), Some(c_hi)) => {
                    asm.vpcmpgtb_rc(Ymm2, Ymm1, c_lo); // H > lo_h - 1  <=> H >= lo_h
                    asm.vmovdqa_const(Ymm0, c_hi);
                    asm.vpcmpgtb_rr(Ymm0, Ymm0, Ymm1); // hi_h + 1 > H  <=> H <= hi_h
                    asm.vpand_rr(Ymm2, Ymm2, Ymm0);
                    asm.vptest(Ymm2, Ymm2);
                    asm.jz(skip_half);
                }
                (Some(c_lo), None) => {
                    asm.vpcmpgtb_rc(Ymm2, Ymm1, c_lo);
                    asm.vptest(Ymm2, Ymm2);
                    asm.jz(skip_half);
                }
                (None, Some(c_hi)) => {
                    asm.vmovdqa_const(Ymm2, c_hi);
                    asm.vpcmpgtb_rr(Ymm2, Ymm2, Ymm1);
                    asm.vptest(Ymm2, Ymm2);
                    asm.jz(skip_half);
                }
                (None, None) => {
                    // 0 <= H <= 15 is unconditionally true for all 4-bit nibbles!
                    asm.vpcmpeqb_rr(Ymm2, Ymm2, Ymm2);
                }
            }

            // Surviving sub-vector: touch corresponding 32-byte low_bytes slice!
            asm.inc_gpr64(R11);
            asm.vmovdqu_load(Ymm0, Rdx, low_disp); // Ymm0 = L

            // Specialized lower boundary refinement (emitted ONLY if lo_l > 0!)
            if let (Some(clh), Some(cll)) = (c_lo_h, c_lo_l) {
                asm.vpmaxub_rc(Ymm5, Ymm0, cll);
                asm.vpcmpeqb_rr(Ymm5, Ymm5, Ymm0); // Ymm5 = (L >= lo_l)
                asm.vpcmpgtb_rc(Ymm0, Ymm1, clh); // Ymm0 = (H > lo_h)
                asm.vpor_rr(Ymm5, Ymm5, Ymm0); // Ymm5 = (H > lo_h) | (L >= lo_l)
                asm.vpand_rr(Ymm2, Ymm2, Ymm5);
                asm.vmovdqu_load(Ymm0, Rdx, low_disp);
            }

            // Specialized upper boundary refinement (emitted ONLY if hi_l < 255!)
            if let (Some(chh), Some(chl)) = (c_hi_h, c_hi_l) {
                asm.vpmaxub_rc(Ymm5, Ymm0, chl);
                asm.vpcmpeqb_rc(Ymm5, Ymm5, chl); // Ymm5 = (L <= hi_l)
                asm.vmovdqa_const(Ymm0, chh);
                asm.vpcmpgtb_rr(Ymm0, Ymm0, Ymm1); // Ymm0 = (hi_h > H) = (H < hi_h)
                asm.vpor_rr(Ymm5, Ymm5, Ymm0); // Ymm5 = (H < hi_h) | (L <= hi_l)
                asm.vpand_rr(Ymm2, Ymm2, Ymm5);
                asm.vmovdqu_load(Ymm0, Rdx, low_disp);
            }

            // Exact count via vpmovmskb + hardware popcnt
            asm.vpmovmskb(Rax, Ymm2);
            asm.popcnt_gpr32(Rax, Rax);
            asm.add_gpr64(R10, Rax);

            // Branchless homomorphic sum accumulation: SAD(H & mask) and SAD(L & mask)
            asm.vpxor_zero(Ymm5);
            asm.vpand_rr(Ymm1, Ymm1, Ymm2);
            asm.vpsadbw_rr(Ymm1, Ymm1, Ymm5);
            asm.vpaddq_rr(Ymm3, Ymm3, Ymm1);

            asm.vpand_rr(Ymm0, Ymm0, Ymm2);
            asm.vpsadbw_rr(Ymm0, Ymm0, Ymm5);
            asm.vpaddq_rr(Ymm4, Ymm4, Ymm0);

            asm.bind_label(skip_half);
        }

        asm.add_imm_gpr64(Rcx, 32);
        asm.add_imm_gpr64(Rdx, 64);
        asm.sub_imm_gpr64(R8, 1);
        asm.jnz(loop_label);

        asm.bind_label(epilogue_label);

        // Horizontal reduction: delta_sum = (hsum(Ymm3) << 8) + hsum(Ymm4)
        asm.emit_hsum_u64_ymm(Ymm3, Ymm0, Ymm1, Rax);
        asm.shl_imm_gpr64(Rax, 8);
        asm.emit_hsum_u64_ymm(Ymm4, Ymm0, Ymm1, Rcx);
        asm.add_gpr64(Rax, Rcx); // Rax = delta_sum

        // Write count and delta_sum
        asm.store_mem64(R9, 0, R10);
        asm.store_mem64(R9, 8, Rax);

        // Compute transformed_sum = delta_sum * scale_a + count * add_c with baked 64-bit immediates
        asm.mov_imm64(Rcx, query.scale_a as u64);
        asm.imul_gpr64(Rcx, Rax);
        asm.mov_imm64(Rdx, query.add_c);
        asm.imul_gpr64(Rdx, R10);
        asm.add_gpr64(Rcx, Rdx);
        asm.store_mem64(R9, 16, Rcx);
        asm.store_mem64(R9, 24, R11);

        asm.mov_gpr64(Rax, R10);
        asm.vzeroupper();
        asm.ret();

        let exec = asm.finalize()?;
        let fn_ptr = unsafe { exec.as_fn::<RawSplitPlaneJitFn>() };
        Ok(Self {
            query,
            exec,
            fn_ptr,
        })
    }

    /// Underlying `W^X` executable buffer (for `VirtualQuery` inspection and metrics).
    #[inline]
    pub fn executable_buffer(&self) -> &ExecutableBuffer {
        &self.exec
    }

    /// Query constants baked into this compiled kernel.
    #[inline]
    pub fn query(&self) -> JitSplitPlaneQuery {
        self.query
    }

    /// Executes the compiled machine-code kernel over `num_blocks_256` full 256-tuple blocks.
    ///
    /// # Safety
    /// `high_nibbles_ptr` must be valid for `num_blocks_256 * 128` bytes and `low_bytes_ptr`
    /// must be valid for `num_blocks_256 * 256` bytes.
    #[inline]
    pub unsafe fn execute_raw_blocks(
        &self,
        high_nibbles_ptr: *const u8,
        low_bytes_ptr: *const u8,
        num_blocks_256: usize,
    ) -> SplitPlaneQueryResult {
        let mut out = SplitPlaneQueryResult::default();
        (self.fn_ptr)(high_nibbles_ptr, low_bytes_ptr, num_blocks_256, &mut out);
        out
    }

    /// Safe execution over [`SplitPlane8_4Blocks`], including exact scalar tail handling for `len % 256 != 0`.
    pub fn execute(&self, blocks: &SplitPlane8_4Blocks) -> SplitPlaneQueryResult {
        if !std::is_x86_feature_detected!("avx2") {
            return scalar_split_plane_filter_sum(blocks, self.query);
        }
        let full_blocks = blocks.num_full_blocks_256();
        let mut res = if full_blocks > 0 {
            unsafe {
                self.execute_raw_blocks(
                    blocks.high_nibbles().as_ptr(),
                    blocks.low_bytes().as_ptr(),
                    full_blocks,
                )
            }
        } else {
            SplitPlaneQueryResult::default()
        };

        // Handle any partial tail elements (full_blocks * 256 .. blocks.len()) cleanly.
        let tail_start = full_blocks * SPLIT_PLANE_BLOCK_LEN;
        if tail_start < blocks.len() && self.query.delta_lo <= self.query.delta_hi {
            let base = blocks.base();
            for idx in tail_start..blocks.len() {
                let delta = blocks.get(idx) - base;
                if delta >= self.query.delta_lo && delta <= self.query.delta_hi {
                    res.count += 1;
                    res.delta_sum += delta as u64;
                    res.transformed_sum = res.transformed_sum.wrapping_add(
                        (self.query.scale_a as u64)
                            .wrapping_mul(delta as u64)
                            .wrapping_add(self.query.add_c),
                    );
                }
            }
        }
        res
    }
}

/// Scalar reference evaluator for [`SplitPlane8_4Blocks`] (100% ground-truth oracle for fuzz testing).
pub fn scalar_split_plane_filter_sum(
    blocks: &SplitPlane8_4Blocks,
    query: JitSplitPlaneQuery,
) -> SplitPlaneQueryResult {
    if query.delta_lo > query.delta_hi || query.delta_lo > 0x0FFF {
        return SplitPlaneQueryResult::default();
    }
    let base = blocks.base();
    let mut count = 0u64;
    let mut delta_sum = 0u64;
    for idx in 0..blocks.len() {
        let delta = blocks.get(idx) - base;
        if delta >= query.delta_lo && delta <= query.delta_hi {
            count += 1;
            delta_sum += delta as u64;
        }
    }
    let transformed_sum = delta_sum
        .wrapping_mul(query.scale_a as u64)
        .wrapping_add(count.wrapping_mul(query.add_c));
    SplitPlaneQueryResult {
        count,
        delta_sum,
        transformed_sum,
        low_subvectors_touched: 0,
    }
}
