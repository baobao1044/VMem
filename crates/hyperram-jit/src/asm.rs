// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Type-Safe Windows x64 + 3-Byte VEX AVX2 Machine-Code Emitter (`X64Assembler`).
//!
//! Enforces **Windows x64 ABI volatile-register discipline** at the Rust type level:
//! - Only volatile GPRs (`rax, rcx, rdx, r8, r9, r10, r11`) are representable ([`VolatileGpr`]).
//!   Non-volatile `rbx, rbp, rsi, rdi, r12..r15` and `rsp` cannot be encoded or clobbered!
//!   Furthermore, `(gpr as u8) & 7` is strictly in `{0, 1, 2, 3}`, eliminating all ModR/M
//!   `rm=4` (SIB escape) and `rm=5` (RIP/disp32 escape) edge cases by construction.
//! - Only volatile YMM registers (`ymm0..ymm5`) are representable ([`VolatileYmm`]).
//!   Non-volatile `xmm6..xmm15` (`ymm6..ymm15`) are never touched!

use crate::wx_mem::{ExecutableBuffer, JitError};

/// Volatile 64-bit general-purpose registers in the Microsoft Windows x64 calling convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum VolatileGpr {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
}

impl VolatileGpr {
    #[inline]
    pub const fn enc(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn is_ext(self) -> bool {
        (self as u8) >= 8
    }

    #[inline]
    pub const fn low3(self) -> u8 {
        (self as u8) & 7
    }
}

/// Volatile 256-bit AVX2 vector registers in the Microsoft Windows x64 calling convention (`ymm0..ymm5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum VolatileYmm {
    Ymm0 = 0,
    Ymm1 = 1,
    Ymm2 = 2,
    Ymm3 = 3,
    Ymm4 = 4,
    Ymm5 = 5,
}

impl VolatileYmm {
    #[inline]
    pub const fn enc(self) -> u8 {
        self as u8
    }
}

/// Handle to a deduplicated 32-byte aligned vector constant placed in the RIP-relative constant pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstId(usize);

/// Handle to a forward or backward branch target label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

struct BranchFixup {
    disp32_offset: usize,
    label_id: usize,
}

struct ConstFixup {
    disp32_offset: usize,
    const_idx: usize,
}

/// Lightweight x86-64 + AVX2 VEX assembler with automatic 32-byte aligned RIP-relative constant pooling.
pub struct X64Assembler {
    code: Vec<u8>,
    consts: Vec<[u8; 32]>,
    labels: Vec<Option<usize>>,
    branch_fixups: Vec<BranchFixup>,
    const_fixups: Vec<ConstFixup>,
}

impl Default for X64Assembler {
    fn default() -> Self {
        Self::new()
    }
}

impl X64Assembler {
    pub fn new() -> Self {
        Self {
            code: Vec::with_capacity(512),
            consts: Vec::with_capacity(8),
            labels: Vec::with_capacity(16),
            branch_fixups: Vec::with_capacity(16),
            const_fixups: Vec::with_capacity(16),
        }
    }

    /// Current byte offset in the instruction stream.
    #[inline]
    pub fn current_offset(&self) -> usize {
        self.code.len()
    }

    /// Registers (or deduplicates) a 32-byte aligned vector constant for `[rip + disp32]` addressing.
    pub fn add_const256(&mut self, value: [u8; 32]) -> ConstId {
        if let Some(pos) = self.consts.iter().position(|c| *c == value) {
            return ConstId(pos);
        }
        let idx = self.consts.len();
        self.consts.push(value);
        ConstId(idx)
    }

    /// Registers a 32-byte broadcast byte constant `[byte; 32]`.
    #[inline]
    pub fn add_splat_u8(&mut self, byte: u8) -> ConstId {
        self.add_const256([byte; 32])
    }

    /// Allocates an unbound jump target [`Label`].
    pub fn create_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    /// Binds `label` to the current instruction offset.
    pub fn bind_label(&mut self, label: Label) {
        assert!(
            self.labels[label.0].is_none(),
            "Label #{} bound multiple times",
            label.0
        );
        self.labels[label.0] = Some(self.code.len());
    }

    #[inline]
    fn rex(w: bool, r_ext: bool, x_ext: bool, b_ext: bool) -> u8 {
        0x40 | ((w as u8) << 3) | ((r_ext as u8) << 2) | ((x_ext as u8) << 1) | (b_ext as u8)
    }

    #[inline]
    fn emit_vex3(
        &mut self,
        r_ext: bool,
        b_ext: bool,
        mmmmm: u8,
        w: bool,
        vvvv: u8,
        l_256: bool,
        pp: u8,
    ) {
        let r_inv = if r_ext { 0x00 } else { 0x80 };
        let x_inv = 0x40; // no SIB index register ever used
        let b_inv = if b_ext { 0x00 } else { 0x20 };
        let byte1 = r_inv | x_inv | b_inv | (mmmmm & 0x1F);

        let w_bit = if w { 0x80 } else { 0x00 };
        let v_inv = ((!vvvv) & 0x0F) << 3;
        let l_bit = if l_256 { 0x04 } else { 0x00 };
        let byte2 = w_bit | v_inv | l_bit | (pp & 0x03);

        self.code.push(0xC4);
        self.code.push(byte1);
        self.code.push(byte2);
    }

    #[inline]
    fn emit_mem_modrm_disp(&mut self, reg_low3: u8, base: VolatileGpr, disp: i32) {
        let rm = base.low3();
        debug_assert!(rm < 4, "VolatileGpr low3 must be in 0..=3");
        if disp == 0 {
            self.code.push((reg_low3 << 3) | rm);
        } else if (-128..=127).contains(&disp) {
            self.code.push(0x40 | (reg_low3 << 3) | rm);
            self.code.push(disp as i8 as u8);
        } else {
            self.code.push(0x80 | (reg_low3 << 3) | rm);
            self.code.extend_from_slice(&disp.to_le_bytes());
        }
    }

    #[inline]
    fn emit_rip_const_modrm(&mut self, reg_low3: u8, c: ConstId) {
        // mod = 00, rm = 101 -> [rip + disp32]
        self.code.push((reg_low3 << 3) | 0b101);
        let disp32_offset = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        self.const_fixups.push(ConstFixup {
            disp32_offset,
            const_idx: c.0,
        });
    }

    // ==================== Scalar x86-64 Instructions ====================

    /// `xor dst32, dst32` (zeros full 64-bit `dst`).
    pub fn xor_zero_gpr(&mut self, dst: VolatileGpr) {
        if dst.is_ext() {
            self.code.push(Self::rex(false, true, false, true));
        }
        self.code.push(0x31);
        self.code.push(0xC0 | (dst.low3() << 3) | dst.low3());
    }

    /// `mov dst64, src64` (`REX.W + 89 /r`).
    pub fn mov_gpr64(&mut self, dst: VolatileGpr, src: VolatileGpr) {
        self.code
            .push(Self::rex(true, src.is_ext(), false, dst.is_ext()));
        self.code.push(0x89);
        self.code.push(0xC0 | (src.low3() << 3) | dst.low3());
    }

    /// `mov dst64, imm64` (optimizes `0` to `xor dst32, dst32`).
    pub fn mov_imm64(&mut self, dst: VolatileGpr, imm: u64) {
        if imm == 0 {
            self.xor_zero_gpr(dst);
            return;
        }
        self.code.push(Self::rex(true, false, false, dst.is_ext()));
        self.code.push(0xB8 + dst.low3());
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    /// `add dst64, src64` (`REX.W + 01 /r`).
    pub fn add_gpr64(&mut self, dst: VolatileGpr, src: VolatileGpr) {
        self.code
            .push(Self::rex(true, src.is_ext(), false, dst.is_ext()));
        self.code.push(0x01);
        self.code.push(0xC0 | (src.low3() << 3) | dst.low3());
    }

    /// `add dst64, imm` (`REX.W + 83 /0 ib` or `81 /0 id`).
    pub fn add_imm_gpr64(&mut self, dst: VolatileGpr, imm: i32) {
        if imm == 0 {
            return;
        }
        self.code.push(Self::rex(true, false, false, dst.is_ext()));
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xC0 | dst.low3());
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xC0 | dst.low3());
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    /// `sub dst64, imm` (`REX.W + 83 /5 ib` or `81 /5 id`, updates `ZF`/`CF`).
    pub fn sub_imm_gpr64(&mut self, dst: VolatileGpr, imm: i32) {
        self.code.push(Self::rex(true, false, false, dst.is_ext()));
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xC0 | (5 << 3) | dst.low3());
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xC0 | (5 << 3) | dst.low3());
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    /// `inc dst64` (`REX.W + FF /0`).
    pub fn inc_gpr64(&mut self, dst: VolatileGpr) {
        self.code.push(Self::rex(true, false, false, dst.is_ext()));
        self.code.push(0xFF);
        self.code.push(0xC0 | dst.low3());
    }

    /// `shl dst64, imm8` (`REX.W + C1 /4 ib`).
    pub fn shl_imm_gpr64(&mut self, dst: VolatileGpr, shift: u8) {
        if shift == 0 {
            return;
        }
        self.code.push(Self::rex(true, false, false, dst.is_ext()));
        self.code.push(0xC1);
        self.code.push(0xC0 | (4 << 3) | dst.low3());
        self.code.push(shift);
    }

    /// `shr dst64, imm8` (`REX.W + C1 /5 ib`).
    pub fn shr_imm_gpr64(&mut self, dst: VolatileGpr, shift: u8) {
        if shift == 0 {
            return;
        }
        self.code.push(Self::rex(true, false, false, dst.is_ext()));
        self.code.push(0xC1);
        self.code.push(0xC0 | (5 << 3) | dst.low3());
        self.code.push(shift);
    }

    /// `imul dst64, src64` (`REX.W + 0F AF /r`, where `dst` is `ModR/M.reg` and `src` is `ModR/M.rm`).
    pub fn imul_gpr64(&mut self, dst: VolatileGpr, src: VolatileGpr) {
        self.code
            .push(Self::rex(true, dst.is_ext(), false, src.is_ext()));
        self.code.push(0x0F);
        self.code.push(0xAF);
        self.code.push(0xC0 | (dst.low3() << 3) | src.low3());
    }

    /// `test a64, b64` (`REX.W + 85 /r`).
    pub fn test_gpr64(&mut self, a: VolatileGpr, b: VolatileGpr) {
        self.code
            .push(Self::rex(true, b.is_ext(), false, a.is_ext()));
        self.code.push(0x85);
        self.code.push(0xC0 | (b.low3() << 3) | a.low3());
    }

    /// `cmp reg64, imm` (`REX.W + 83 /7 ib` or `81 /7 id`).
    pub fn cmp_imm_gpr64(&mut self, reg: VolatileGpr, imm: i32) {
        self.code.push(Self::rex(true, false, false, reg.is_ext()));
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xC0 | (7 << 3) | reg.low3());
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xC0 | (7 << 3) | reg.low3());
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    /// `mov qword ptr [base + disp], src64` (`REX.W + 89 /r`).
    pub fn store_mem64(&mut self, base: VolatileGpr, disp: i32, src: VolatileGpr) {
        self.code
            .push(Self::rex(true, src.is_ext(), false, base.is_ext()));
        self.code.push(0x89);
        self.emit_mem_modrm_disp(src.low3(), base, disp);
    }

    /// `popcnt dst32, src32` (`F3 [REX] 0F B8 /r`, zero-extending result into 64-bit `dst`).
    pub fn popcnt_gpr32(&mut self, dst: VolatileGpr, src: VolatileGpr) {
        // Mandatory prefix 0xF3 MUST precede any REX prefix in x86-64.
        self.code.push(0xF3);
        if dst.is_ext() || src.is_ext() {
            self.code
                .push(Self::rex(false, dst.is_ext(), false, src.is_ext()));
        }
        self.code.push(0x0F);
        self.code.push(0xB8);
        self.code.push(0xC0 | (dst.low3() << 3) | src.low3());
    }

    /// `jz label` (`0F 84 rel32`).
    pub fn jz(&mut self, label: Label) {
        self.code.push(0x0F);
        self.code.push(0x84);
        let disp32_offset = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        self.branch_fixups.push(BranchFixup {
            disp32_offset,
            label_id: label.0,
        });
    }

    /// `jnz label` (`0F 85 rel32`).
    pub fn jnz(&mut self, label: Label) {
        self.code.push(0x0F);
        self.code.push(0x85);
        let disp32_offset = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        self.branch_fixups.push(BranchFixup {
            disp32_offset,
            label_id: label.0,
        });
    }

    /// `jb label` (unsigned `<`, `0F 82 rel32`).
    pub fn jb(&mut self, label: Label) {
        self.code.push(0x0F);
        self.code.push(0x82);
        let disp32_offset = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        self.branch_fixups.push(BranchFixup {
            disp32_offset,
            label_id: label.0,
        });
    }

    /// `jmp label` (`E9 rel32`).
    pub fn jmp(&mut self, label: Label) {
        self.code.push(0xE9);
        let disp32_offset = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        self.branch_fixups.push(BranchFixup {
            disp32_offset,
            label_id: label.0,
        });
    }

    /// `ret` (`C3`).
    pub fn ret(&mut self) {
        self.code.push(0xC3);
    }

    // ==================== VEX AVX2 Instructions ====================

    /// `vzeroupper` (`C5 F8 77`) — mandatory before returning from AVX2 JIT code to SSE/Windows ABI callers.
    pub fn vzeroupper(&mut self) {
        self.code.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }

    /// `vmovdqu dst_ymm, ymmword ptr [base + disp]` (`VEX.256.F3.0F.WIG 6F /r`).
    pub fn vmovdqu_load(&mut self, dst: VolatileYmm, base: VolatileGpr, disp: i32) {
        self.emit_vex3(false, base.is_ext(), 0x01, false, 0, true, 0x02);
        self.code.push(0x6F);
        self.emit_mem_modrm_disp(dst.enc(), base, disp);
    }

    /// `vmovdqu ymmword ptr [base + disp], src_ymm` (`VEX.256.F3.0F.WIG 7F /r`).
    pub fn vmovdqu_store(&mut self, base: VolatileGpr, disp: i32, src: VolatileYmm) {
        self.emit_vex3(false, base.is_ext(), 0x01, false, 0, true, 0x02);
        self.code.push(0x7F);
        self.emit_mem_modrm_disp(src.enc(), base, disp);
    }

    /// `vmovdqa dst_ymm, ymmword ptr [rip + const_id]` (`VEX.256.66.0F.WIG 6F /r`).
    pub fn vmovdqa_const(&mut self, dst: VolatileYmm, c: ConstId) {
        self.emit_vex3(false, false, 0x01, false, 0, true, 0x01);
        self.code.push(0x6F);
        self.emit_rip_const_modrm(dst.enc(), c);
    }

    #[inline]
    fn emit_avx2_binop_rr(
        &mut self,
        opcode: u8,
        dst: VolatileYmm,
        s1: VolatileYmm,
        s2: VolatileYmm,
    ) {
        self.emit_vex3(false, false, 0x01, false, s1.enc(), true, 0x01);
        self.code.push(opcode);
        self.code.push(0xC0 | (dst.enc() << 3) | s2.enc());
    }

    #[inline]
    fn emit_avx2_binop_rc(
        &mut self,
        opcode: u8,
        dst: VolatileYmm,
        s1: VolatileYmm,
        c: ConstId,
    ) {
        self.emit_vex3(false, false, 0x01, false, s1.enc(), true, 0x01);
        self.code.push(opcode);
        self.emit_rip_const_modrm(dst.enc(), c);
    }

    pub fn vpxor_zero(&mut self, dst: VolatileYmm) {
        self.emit_avx2_binop_rr(0xEF, dst, dst, dst);
    }

    pub fn vpand_rr(&mut self, dst: VolatileYmm, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_avx2_binop_rr(0xDB, dst, s1, s2);
    }

    pub fn vpand_rc(&mut self, dst: VolatileYmm, s1: VolatileYmm, c: ConstId) {
        self.emit_avx2_binop_rc(0xDB, dst, s1, c);
    }

    /// `vpandn dst, s1, s2` -> `(!s1) & s2`.
    pub fn vpandn_rr(&mut self, dst: VolatileYmm, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_avx2_binop_rr(0xDF, dst, s1, s2);
    }

    pub fn vpor_rr(&mut self, dst: VolatileYmm, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_avx2_binop_rr(0xEB, dst, s1, s2);
    }

    pub fn vpsubb_rr(&mut self, dst: VolatileYmm, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_avx2_binop_rr(0xF8, dst, s1, s2);
    }

    pub fn vpsubb_rc(&mut self, dst: VolatileYmm, s1: VolatileYmm, c: ConstId) {
        self.emit_avx2_binop_rc(0xF8, dst, s1, c);
    }

    pub fn vpaddb_rr(&mut self, dst: VolatileYmm, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_avx2_binop_rr(0xFC, dst, s1, s2);
    }

    pub fn vpaddq_rr(&mut self, dst: VolatileYmm, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_avx2_binop_rr(0xD4, dst, s1, s2);
    }

    pub fn vpcmpeqb_rr(&mut self, dst: VolatileYmm, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_avx2_binop_rr(0x74, dst, s1, s2);
    }

    pub fn vpcmpeqb_rc(&mut self, dst: VolatileYmm, s1: VolatileYmm, c: ConstId) {
        self.emit_avx2_binop_rc(0x74, dst, s1, c);
    }

    /// `vpcmpgtb dst, s1, s2` -> signed `s1 >_i8 s2`.
    pub fn vpcmpgtb_rr(&mut self, dst: VolatileYmm, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_avx2_binop_rr(0x64, dst, s1, s2);
    }

    /// `vpcmpgtb dst, s1, [rip + c]` -> signed `s1 >_i8 c`.
    pub fn vpcmpgtb_rc(&mut self, dst: VolatileYmm, s1: VolatileYmm, c: ConstId) {
        self.emit_avx2_binop_rc(0x64, dst, s1, c);
    }

    pub fn vpmaxub_rr(&mut self, dst: VolatileYmm, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_avx2_binop_rr(0xDE, dst, s1, s2);
    }

    pub fn vpmaxub_rc(&mut self, dst: VolatileYmm, s1: VolatileYmm, c: ConstId) {
        self.emit_avx2_binop_rc(0xDE, dst, s1, c);
    }

    pub fn vpminub_rc(&mut self, dst: VolatileYmm, s1: VolatileYmm, c: ConstId) {
        self.emit_avx2_binop_rc(0xDA, dst, s1, c);
    }

    pub fn vpsadbw_rr(&mut self, dst: VolatileYmm, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_avx2_binop_rr(0xF6, dst, s1, s2);
    }

    /// `vpsrlw dst, src, imm8` (`VEX.256.66.0F.WIG 71 /2 ib`).
    pub fn vpsrlw_imm(&mut self, dst: VolatileYmm, src: VolatileYmm, imm8: u8) {
        self.emit_vex3(false, false, 0x01, false, dst.enc(), true, 0x01);
        self.code.push(0x71);
        self.code.push(0xC0 | (2 << 3) | src.enc());
        self.code.push(imm8);
    }

    /// `vptest a, b` (`VEX.256.66.0F38.W0 17 /r`, sets `ZF = 1` iff `(a & b) == 0`).
    pub fn vptest(&mut self, a: VolatileYmm, b: VolatileYmm) {
        self.emit_vex3(false, false, 0x02, false, 0, true, 0x01);
        self.code.push(0x17);
        self.code.push(0xC0 | (a.enc() << 3) | b.enc());
    }

    /// `vpmovmskb dst_gpr, src_ymm` (`VEX.256.66.0F.WIG D7 /r`).
    pub fn vpmovmskb(&mut self, dst: VolatileGpr, src: VolatileYmm) {
        self.emit_vex3(dst.is_ext(), false, 0x01, false, 0, true, 0x01);
        self.code.push(0xD7);
        self.code.push(0xC0 | (dst.low3() << 3) | src.enc());
    }

    /// Horizontally sums the 4 x `u64` lanes of `src` into `dst_gpr` using only volatile `scratch0` and `scratch1`.
    pub fn emit_hsum_u64_ymm(
        &mut self,
        src: VolatileYmm,
        scratch0: VolatileYmm,
        scratch1: VolatileYmm,
        dst_gpr: VolatileGpr,
    ) {
        debug_assert_ne!(src, scratch0);
        debug_assert_ne!(scratch0, scratch1);

        // 1. vextracti128 xmm_scratch0, ymm_src, 1 (VEX.256.66.0F3A.W0 39 /r ib)
        self.emit_vex3(false, false, 0x03, false, 0, true, 0x01);
        self.code.push(0x39);
        self.code.push(0xC0 | (src.enc() << 3) | scratch0.enc());
        self.code.push(1);

        // 2. vpaddq xmm_scratch0, xmm_scratch0, xmm_src (VEX.128.66.0F.WIG D4 /r)
        self.emit_vex3(false, false, 0x01, false, scratch0.enc(), false, 0x01);
        self.code.push(0xD4);
        self.code.push(0xC0 | (scratch0.enc() << 3) | src.enc());

        // 3. vpsrldq xmm_scratch1, xmm_scratch0, 8 (VEX.128.66.0F.WIG 73 /3 ib)
        self.emit_vex3(false, false, 0x01, false, scratch1.enc(), false, 0x01);
        self.code.push(0x73);
        self.code.push(0xC0 | (3 << 3) | scratch0.enc());
        self.code.push(8);

        // 4. vpaddq xmm_scratch0, xmm_scratch0, xmm_scratch1 (VEX.128.66.0F.WIG D4 /r)
        self.emit_vex3(false, false, 0x01, false, scratch0.enc(), false, 0x01);
        self.code.push(0xD4);
        self.code.push(0xC0 | (scratch0.enc() << 3) | scratch1.enc());

        // 5. vmovq dst_gpr, xmm_scratch0 (VEX.128.66.0F.W1 7E /r)
        self.emit_vex3(false, dst_gpr.is_ext(), 0x01, true, 0, false, 0x01);
        self.code.push(0x7E);
        self.code.push(0xC0 | (scratch0.enc() << 3) | dst_gpr.low3());
    }

    /// Resolves all branch labels and 32-byte aligned RIP-relative constant relocations,
    /// then seals the output into a strict `W^X` [`ExecutableBuffer`] (`PAGE_EXECUTE_READ`).
    pub fn finalize(mut self) -> Result<ExecutableBuffer, JitError> {
        let code_bytes_len = self.code.len();
        if code_bytes_len == 0 {
            return Err(JitError::EmptyCodeBuffer);
        }

        // Resolve all near-branch rel32 fixups.
        for fix in &self.branch_fixups {
            let target = self.labels[fix.label_id].ok_or(JitError::UnboundLabel(fix.label_id))?;
            let next_ip = fix.disp32_offset + 4;
            let rel = (target as isize) - (next_ip as isize);
            let rel32 = i32::try_from(rel).map_err(|_| JitError::RelocationOverflow)?;
            self.code[fix.disp32_offset..fix.disp32_offset + 4]
                .copy_from_slice(&rel32.to_le_bytes());
        }

        // Pad with 0xCC (INT3) up to a 32-byte boundary and append the 32-byte aligned constant pool.
        if !self.consts.is_empty() {
            while (self.code.len() & 31) != 0 {
                self.code.push(0xCC);
            }
            let const_base = self.code.len();
            for c in &self.consts {
                self.code.extend_from_slice(c);
            }

            for fix in &self.const_fixups {
                let target = const_base + fix.const_idx * 32;
                let next_ip = fix.disp32_offset + 4;
                let rel = (target as isize) - (next_ip as isize);
                let rel32 = i32::try_from(rel).map_err(|_| JitError::RelocationOverflow)?;
                self.code[fix.disp32_offset..fix.disp32_offset + 4]
                    .copy_from_slice(&rel32.to_le_bytes());
            }
        }

        ExecutableBuffer::seal_from_bytes(&self.code, code_bytes_len)
    }
}
