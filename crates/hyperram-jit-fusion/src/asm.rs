// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Type-Safe Windows x64 + 3-Byte VEX AVX2 Machine-Code Emitter (`X64Assembler`).
//!
//! Enforces **Microsoft Windows x64 ABI volatile-register discipline** at the Rust type level:
//! - Only volatile GPRs (`rax, rcx, rdx, r8, r9, r10, r11`) are representable ([`VolatileGpr`]).
//!   Non-volatile `rbx, rbp, rsi, rdi, r12..r15` and `rsp` cannot be encoded or clobbered!
//!   Furthermore, `(gpr as u8) & 7` is strictly in `{0, 1, 2, 3}`, eliminating all ModR/M & SIB
//!   `rm=4` (`rsp`) and `rm=5` (`rbp`/`r13`) escape edge cases by construction!
//! - Only volatile YMM registers (`ymm0..ymm5`) are representable ([`VolatileYmm`]).
//!   Non-volatile `xmm6..xmm15` (`ymm6..ymm15`) are never touched!

use crate::wx_mem::{ExecutableBuffer, JitFusionError};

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

/// Handle to a deduplicated 32-byte aligned vector constant in the RIP-relative constant pool.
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

    /// Registers a 32-byte broadcast `u8` constant `[byte; 32]`.
    #[inline]
    pub fn add_splat_u8(&mut self, byte: u8) -> ConstId {
        self.add_const256([byte; 32])
    }

    /// Registers a 32-byte broadcast `i16` constant `[word; 16]`.
    #[inline]
    pub fn add_splat_i16(&mut self, word: i16) -> ConstId {
        let b = word.to_le_bytes();
        let mut arr = [0u8; 32];
        for i in 0..16 {
            arr[i * 2] = b[0];
            arr[i * 2 + 1] = b[1];
        }
        self.add_const256(arr)
    }

    pub fn create_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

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
        let x_inv = 0x40;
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
        debug_assert!(rm < 4);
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
    fn emit_sib_mod00(
        &mut self,
        reg_low3: u8,
        base: VolatileGpr,
        index: VolatileGpr,
        scale_shift: u8,
    ) {
        debug_assert!(scale_shift <= 3);
        debug_assert!(base.low3() < 4 && index.low3() < 4);
        self.code.push((reg_low3 << 3) | 0b100);
        self.code
            .push((scale_shift << 6) | (index.low3() << 3) | base.low3());
    }

    #[inline]
    fn emit_rip_const_modrm(&mut self, reg_low3: u8, c: ConstId) {
        self.code.push((reg_low3 << 3) | 0b101);
        let disp32_offset = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        self.const_fixups.push(ConstFixup {
            disp32_offset,
            const_idx: c.0,
        });
    }

    // ==================== Scalar & SIB Memory Instructions ====================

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

    /// `mov dst64, qword ptr [base + disp]` (`REX.W + 8B /r`).
    pub fn load_mem64(&mut self, dst: VolatileGpr, base: VolatileGpr, disp: i32) {
        self.code
            .push(Self::rex(true, dst.is_ext(), false, base.is_ext()));
        self.code.push(0x8B);
        self.emit_mem_modrm_disp(dst.low3(), base, disp);
    }

    /// `mov qword ptr [base + disp], src64` (`REX.W + 89 /r`).
    pub fn store_mem64(&mut self, base: VolatileGpr, disp: i32, src: VolatileGpr) {
        self.code
            .push(Self::rex(true, src.is_ext(), false, base.is_ext()));
        self.code.push(0x89);
        self.emit_mem_modrm_disp(src.low3(), base, disp);
    }

    /// `add dst64, src64` (`REX.W + 01 /r`).
    pub fn add_gpr64(&mut self, dst: VolatileGpr, src: VolatileGpr) {
        self.code
            .push(Self::rex(true, src.is_ext(), false, dst.is_ext()));
        self.code.push(0x01);
        self.code.push(0xC0 | (src.low3() << 3) | dst.low3());
    }

    /// `sub dst64, src64` (`REX.W + 29 /r`).
    pub fn sub_gpr64(&mut self, dst: VolatileGpr, src: VolatileGpr) {
        self.code
            .push(Self::rex(true, src.is_ext(), false, dst.is_ext()));
        self.code.push(0x29);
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

    /// `sub dst64, imm` (`REX.W + 83 /5 ib` or `81 /5 id`).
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

    /// `and dst32, imm8` (`[REX] + 83 /4 ib`, positive `imm8 in 0..=127`, zero-extending to 64-bit).
    pub fn and_imm_gpr32(&mut self, dst: VolatileGpr, imm8: i8) {
        debug_assert!(imm8 >= 0);
        if dst.is_ext() {
            self.code.push(Self::rex(false, false, false, true));
        }
        self.code.push(0x83);
        self.code.push(0xC0 | (4 << 3) | dst.low3());
        self.code.push(imm8 as u8);
    }

    /// `test a32, b32` (`[REX] + 85 /r`).
    pub fn test_gpr32(&mut self, a: VolatileGpr, b: VolatileGpr) {
        if a.is_ext() || b.is_ext() {
            self.code
                .push(Self::rex(false, b.is_ext(), false, a.is_ext()));
        }
        self.code.push(0x85);
        self.code.push(0xC0 | (b.low3() << 3) | a.low3());
    }

    /// `test a64, b64` (`REX.W + 85 /r`).
    pub fn test_gpr64(&mut self, a: VolatileGpr, b: VolatileGpr) {
        self.code
            .push(Self::rex(true, b.is_ext(), false, a.is_ext()));
        self.code.push(0x85);
        self.code.push(0xC0 | (b.low3() << 3) | a.low3());
    }

    /// `cmp a64, b64` (`REX.W + 39 /r` -> flags for `a - b`).
    pub fn cmp_gpr64(&mut self, a: VolatileGpr, b: VolatileGpr) {
        self.code
            .push(Self::rex(true, b.is_ext(), false, a.is_ext()));
        self.code.push(0x39);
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

    /// `tzcnt dst32, src32` (`F3 [REX] 0F BC /r`, degrades cleanly to `bsf` when `src32 != 0`).
    pub fn tzcnt_gpr32(&mut self, dst: VolatileGpr, src: VolatileGpr) {
        self.code.push(0xF3);
        if dst.is_ext() || src.is_ext() {
            self.code
                .push(Self::rex(false, dst.is_ext(), false, src.is_ext()));
        }
        self.code.push(0x0F);
        self.code.push(0xBC);
        self.code.push(0xC0 | (dst.low3() << 3) | src.low3());
    }

    /// Clears the lowest set bit of `val32` (`val &= val - 1`) using `scratch32` and sets `ZF = 1`
    /// iff `val32` becomes `0` (`lea scratch32, [val - 1]; and val32, scratch32`).
    pub fn clear_lowest_bit_gpr32(&mut self, val: VolatileGpr, scratch: VolatileGpr) {
        debug_assert_ne!(val, scratch);
        if scratch.is_ext() || val.is_ext() {
            self.code
                .push(Self::rex(false, scratch.is_ext(), false, val.is_ext()));
        }
        self.code.push(0x8D);
        self.code.push(0x40 | (scratch.low3() << 3) | val.low3());
        self.code.push(0xFF); // disp8 = -1

        if scratch.is_ext() || val.is_ext() {
            self.code
                .push(Self::rex(false, scratch.is_ext(), false, val.is_ext()));
        }
        self.code.push(0x21);
        self.code.push(0xC0 | (scratch.low3() << 3) | val.low3());
    }

    /// `movzx dst32, byte ptr [base + index * 1]` (`[REX] 0F B6 /r`).
    pub fn movzx_u8_sib(&mut self, dst: VolatileGpr, base: VolatileGpr, index: VolatileGpr) {
        if dst.is_ext() || index.is_ext() || base.is_ext() {
            self.code.push(Self::rex(
                false,
                dst.is_ext(),
                index.is_ext(),
                base.is_ext(),
            ));
        }
        self.code.push(0x0F);
        self.code.push(0xB6);
        self.emit_sib_mod00(dst.low3(), base, index, 0);
    }

    /// `movzx dst32, word ptr [base + index * 2]` (`[REX] 0F B7 /r`).
    pub fn movzx_u16_sib2(&mut self, dst: VolatileGpr, base: VolatileGpr, index: VolatileGpr) {
        if dst.is_ext() || index.is_ext() || base.is_ext() {
            self.code.push(Self::rex(
                false,
                dst.is_ext(),
                index.is_ext(),
                base.is_ext(),
            ));
        }
        self.code.push(0x0F);
        self.code.push(0xB7);
        self.emit_sib_mod00(dst.low3(), base, index, 1);
    }

    /// `mov dst32, dword ptr [base + index * 4]` (`[REX] 8B /r`, zero-extends to 64-bit `dst`).
    pub fn mov_u32_sib4(&mut self, dst: VolatileGpr, base: VolatileGpr, index: VolatileGpr) {
        if dst.is_ext() || index.is_ext() || base.is_ext() {
            self.code.push(Self::rex(
                false,
                dst.is_ext(),
                index.is_ext(),
                base.is_ext(),
            ));
        }
        self.code.push(0x8B);
        self.emit_sib_mod00(dst.low3(), base, index, 2);
    }

    /// `add qword ptr [base + index * 8], imm8` (`REX.W 83 /0 ib`).
    pub fn add_mem64_sib8_imm8(&mut self, base: VolatileGpr, index: VolatileGpr, imm8: i8) {
        self.code
            .push(Self::rex(true, false, index.is_ext(), base.is_ext()));
        self.code.push(0x83);
        self.emit_sib_mod00(0, base, index, 3);
        self.code.push(imm8 as u8);
    }

    /// `add qword ptr [base + index * 8], src64` (`REX.W 01 /r`).
    pub fn add_mem64_sib8_gpr(&mut self, base: VolatileGpr, index: VolatileGpr, src: VolatileGpr) {
        self.code
            .push(Self::rex(true, src.is_ext(), index.is_ext(), base.is_ext()));
        self.code.push(0x01);
        self.emit_sib_mod00(src.low3(), base, index, 3);
    }

    /// `jz label` (`0F 84 rel32`).
    pub fn jz(&mut self, label: Label) {
        self.emit_jcc(0x84, label);
    }

    /// `jnz label` (`0F 85 rel32`).
    pub fn jnz(&mut self, label: Label) {
        self.emit_jcc(0x85, label);
    }

    /// `jb label` (unsigned `<`, `0F 82 rel32`).
    pub fn jb(&mut self, label: Label) {
        self.emit_jcc(0x82, label);
    }

    /// `jae label` (unsigned `>=`, `0F 83 rel32`).
    pub fn jae(&mut self, label: Label) {
        self.emit_jcc(0x83, label);
    }

    #[inline]
    fn emit_jcc(&mut self, cc_byte: u8, label: Label) {
        self.code.push(0x0F);
        self.code.push(cc_byte);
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

    /// `vzeroupper` (`C5 F8 77`) — mandatory before returning from AVX2 JIT code to Windows ABI callers.
    pub fn vzeroupper(&mut self) {
        self.code.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }

    /// `vmovdqu dst_ymm, ymmword ptr [base + disp]` (`VEX.256.F3.0F.WIG 6F /r`).
    pub fn vmovdqu_load(&mut self, dst: VolatileYmm, base: VolatileGpr, disp: i32) {
        self.emit_vex3(false, base.is_ext(), 0x01, false, 0, true, 0x02);
        self.code.push(0x6F);
        self.emit_mem_modrm_disp(dst.enc(), base, disp);
    }

    /// `vmovdqa dst_ymm, ymmword ptr [rip + const_id]` (`VEX.256.66.0F.WIG 6F /r`).
    pub fn vmovdqa_const(&mut self, dst: VolatileYmm, c: ConstId) {
        self.emit_vex3(false, false, 0x01, false, 0, true, 0x01);
        self.code.push(0x6F);
        self.emit_rip_const_modrm(dst.enc(), c);
    }

    /// `vmovq xmm_dst, gpr_src` (`VEX.128.66.0F.W1 6E /r`).
    pub fn vmovq_xmm_from_gpr(&mut self, dst: VolatileYmm, src: VolatileGpr) {
        self.emit_vex3(false, src.is_ext(), 0x01, true, 0, false, 0x01);
        self.code.push(0x6E);
        self.code.push(0xC0 | (dst.enc() << 3) | src.low3());
    }

    /// `vmovq gpr_dst, xmm_src` (`VEX.128.66.0F.W1 7E /r`).
    pub fn vmovq_gpr_from_xmm(&mut self, dst: VolatileGpr, src: VolatileYmm) {
        self.emit_vex3(false, dst.is_ext(), 0x01, true, 0, false, 0x01);
        self.code.push(0x7E);
        self.code.push(0xC0 | (src.enc() << 3) | dst.low3());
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

    pub fn vpsubb_rr(&mut self, dst: VolatileYmm, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_avx2_binop_rr(0xF8, dst, s1, s2);
    }

    pub fn vpsubb_rc(&mut self, dst: VolatileYmm, s1: VolatileYmm, c: ConstId) {
        self.emit_avx2_binop_rc(0xF8, dst, s1, c);
    }

    pub fn vpaddd_rr(&mut self, dst: VolatileYmm, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_avx2_binop_rr(0xFE, dst, s1, s2);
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

    pub fn vpmaxub_rc(&mut self, dst: VolatileYmm, s1: VolatileYmm, c: ConstId) {
        self.emit_avx2_binop_rc(0xDE, dst, s1, c);
    }

    pub fn vpsadbw_rr(&mut self, dst: VolatileYmm, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_avx2_binop_rr(0xF6, dst, s1, s2);
    }

    /// `vpmaddubsw dst_i16, s1_u8, s2_i8` (`VEX.256.66.0F38.WIG 04 /r`).
    pub fn vpmaddubsw_rr(&mut self, dst: VolatileYmm, s1_u8: VolatileYmm, s2_i8: VolatileYmm) {
        self.emit_vex3(false, false, 0x02, false, s1_u8.enc(), true, 0x01);
        self.code.push(0x04);
        self.code.push(0xC0 | (dst.enc() << 3) | s2_i8.enc());
    }

    /// `vpmaddwd dst_i32, s1_i16, ymmword ptr [rip + c_i16]` (`VEX.256.66.0F.WIG F5 /r`).
    pub fn vpmaddwd_rc(&mut self, dst: VolatileYmm, s1_i16: VolatileYmm, c_i16: ConstId) {
        self.emit_avx2_binop_rc(0xF5, dst, s1_i16, c_i16);
    }

    /// `vpsrlw dst, src, imm8` (`VEX.256.66.0F.WIG 71 /2 ib`).
    pub fn vpsrlw_imm(&mut self, dst: VolatileYmm, src: VolatileYmm, imm8: u8) {
        self.emit_vex3(false, false, 0x01, false, dst.enc(), true, 0x01);
        self.code.push(0x71);
        self.code.push(0xC0 | (2 << 3) | src.enc());
        self.code.push(imm8);
    }

    /// `vpmovmskb dst_gpr, src_ymm` (`VEX.256.66.0F.WIG D7 /r`).
    pub fn vpmovmskb(&mut self, dst: VolatileGpr, src: VolatileYmm) {
        self.emit_vex3(dst.is_ext(), false, 0x01, false, 0, true, 0x01);
        self.code.push(0xD7);
        self.code.push(0xC0 | (dst.low3() << 3) | src.enc());
    }

    /// `vptest s1_ymm, s2_ymm` (`VEX.256.66.0F38.W0 17 /r`) — sets `ZF = 1` iff `(s1 & s2) == 0`.
    pub fn vptest_rr(&mut self, s1: VolatileYmm, s2: VolatileYmm) {
        self.emit_vex3(false, false, 0x02, false, 0, true, 0x01);
        self.code.push(0x17);
        self.code.push(0xC0 | (s1.enc() << 3) | s2.enc());
    }

    /// Horizontally sums the `4 x u64` lanes of `src` into `dst_gpr` using volatile `scratch0`/`scratch1`.
    pub fn emit_hsum_u64_ymm(
        &mut self,
        src: VolatileYmm,
        scratch0: VolatileYmm,
        scratch1: VolatileYmm,
        dst_gpr: VolatileGpr,
    ) {
        debug_assert_ne!(src, scratch0);
        debug_assert_ne!(scratch0, scratch1);

        // 1. vextracti128 xmm_scratch0, ymm_src, 1
        self.emit_vex3(false, false, 0x03, false, 0, true, 0x01);
        self.code.push(0x39);
        self.code.push(0xC0 | (src.enc() << 3) | scratch0.enc());
        self.code.push(1);

        // 2. vpaddq xmm_scratch0, xmm_scratch0, xmm_src
        self.emit_vex3(false, false, 0x01, false, scratch0.enc(), false, 0x01);
        self.code.push(0xD4);
        self.code.push(0xC0 | (scratch0.enc() << 3) | src.enc());

        // 3. vpsrldq xmm_scratch1, xmm_scratch0, 8
        self.emit_vex3(false, false, 0x01, false, scratch1.enc(), false, 0x01);
        self.code.push(0x73);
        self.code.push(0xC0 | (3 << 3) | scratch0.enc());
        self.code.push(8);

        // 4. vpaddq xmm_scratch0, xmm_scratch0, xmm_scratch1
        self.emit_vex3(false, false, 0x01, false, scratch0.enc(), false, 0x01);
        self.code.push(0xD4);
        self.code.push(0xC0 | (scratch0.enc() << 3) | scratch1.enc());

        // 5. vmovq dst_gpr, xmm_scratch0
        self.vmovq_gpr_from_xmm(dst_gpr, scratch0);
    }

    /// Horizontally sums the `8 x i32` lanes of `src` (within a bounded batch) and sign-extends
    /// the exact 32-bit signed sum to 64-bit `i64` in `dst_gpr`.
    pub fn emit_hsum_i32_to_i64_ymm(
        &mut self,
        src: VolatileYmm,
        scratch0: VolatileYmm,
        scratch1: VolatileYmm,
        dst_gpr: VolatileGpr,
    ) {
        debug_assert_ne!(src, scratch0);
        debug_assert_ne!(scratch0, scratch1);

        // 1. vextracti128 xmm_s0, ymm_src, 1
        self.emit_vex3(false, false, 0x03, false, 0, true, 0x01);
        self.code.push(0x39);
        self.code.push(0xC0 | (src.enc() << 3) | scratch0.enc());
        self.code.push(1);

        // 2. vpaddd xmm_s0, xmm_s0, xmm_src
        self.emit_vex3(false, false, 0x01, false, scratch0.enc(), false, 0x01);
        self.code.push(0xFE);
        self.code.push(0xC0 | (scratch0.enc() << 3) | src.enc());

        // 3. vpsrldq xmm_s1, xmm_s0, 8
        self.emit_vex3(false, false, 0x01, false, scratch1.enc(), false, 0x01);
        self.code.push(0x73);
        self.code.push(0xC0 | (3 << 3) | scratch0.enc());
        self.code.push(8);

        // 4. vpaddd xmm_s0, xmm_s0, xmm_s1
        self.emit_vex3(false, false, 0x01, false, scratch0.enc(), false, 0x01);
        self.code.push(0xFE);
        self.code.push(0xC0 | (scratch0.enc() << 3) | scratch1.enc());

        // 5. vpsrldq xmm_s1, xmm_s0, 4
        self.emit_vex3(false, false, 0x01, false, scratch1.enc(), false, 0x01);
        self.code.push(0x73);
        self.code.push(0xC0 | (3 << 3) | scratch0.enc());
        self.code.push(4);

        // 6. vpaddd xmm_s0, xmm_s0, xmm_s1
        self.emit_vex3(false, false, 0x01, false, scratch0.enc(), false, 0x01);
        self.code.push(0xFE);
        self.code.push(0xC0 | (scratch0.enc() << 3) | scratch1.enc());

        // 7. vmovd dst32, xmm_s0 (VEX.128.66.0F.W0 7E /r)
        self.emit_vex3(false, dst_gpr.is_ext(), 0x01, false, 0, false, 0x01);
        self.code.push(0x7E);
        self.code.push(0xC0 | (scratch0.enc() << 3) | dst_gpr.low3());

        // 8. movsxd dst64, dst32 (REX.W + 63 /r)
        self.code
            .push(Self::rex(true, dst_gpr.is_ext(), false, dst_gpr.is_ext()));
        self.code.push(0x63);
        self.code.push(0xC0 | (dst_gpr.low3() << 3) | dst_gpr.low3());
    }

    /// Emits a baked `u8` inclusive range check `lo <= src_u8 <= hi` into `dst_mask`
    /// (`0xFF` matched, `0x00` unmatched), strength-reducing tautologies, single-sided bounds,
    /// and exact-point (`lo == hi`) predicates at JIT compile time.
    pub fn emit_baked_range_u8(
        &mut self,
        dst_mask: VolatileYmm,
        src_u8: VolatileYmm,
        lo: u8,
        hi: u8,
    ) {
        debug_assert!(lo <= hi);
        debug_assert_ne!(dst_mask, src_u8);
        if lo == 0 && hi == 255 {
            self.vpcmpeqb_rr(dst_mask, dst_mask, dst_mask);
        } else if lo == hi {
            let c_pt = self.add_splat_u8(lo);
            self.vpcmpeqb_rc(dst_mask, src_u8, c_pt);
        } else if lo > 0 && hi == 255 {
            let c_lo = self.add_splat_u8(lo);
            self.vpmaxub_rc(dst_mask, src_u8, c_lo);
            self.vpcmpeqb_rr(dst_mask, dst_mask, src_u8);
        } else if lo == 0 && hi < 255 {
            let c_hi = self.add_splat_u8(hi);
            self.vpmaxub_rc(dst_mask, src_u8, c_hi);
            self.vpcmpeqb_rc(dst_mask, dst_mask, c_hi);
        } else {
            let c_lo = self.add_splat_u8(lo);
            let c_span = self.add_splat_u8(hi - lo);
            self.vpsubb_rc(dst_mask, src_u8, c_lo);
            self.vpmaxub_rc(dst_mask, dst_mask, c_span);
            self.vpcmpeqb_rc(dst_mask, dst_mask, c_span);
        }
    }

    /// Resolves all branch labels and 32-byte aligned RIP-relative constant relocations,
    /// then seals the output into a strict `W^X` [`ExecutableBuffer`] (`PAGE_EXECUTE_READ`).
    pub fn finalize(mut self) -> Result<ExecutableBuffer, JitFusionError> {
        let code_bytes_len = self.code.len();
        if code_bytes_len == 0 {
            return Err(JitFusionError::EmptyCodeBuffer);
        }

        for fix in &self.branch_fixups {
            let target = self.labels[fix.label_id]
                .ok_or(JitFusionError::UnboundLabel(fix.label_id))?;
            let next_ip = fix.disp32_offset + 4;
            let rel = (target as isize) - (next_ip as isize);
            let rel32 = i32::try_from(rel).map_err(|_| JitFusionError::RelocationOverflow)?;
            self.code[fix.disp32_offset..fix.disp32_offset + 4]
                .copy_from_slice(&rel32.to_le_bytes());
        }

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
                let rel32 = i32::try_from(rel).map_err(|_| JitFusionError::RelocationOverflow)?;
                self.code[fix.disp32_offset..fix.disp32_offset + 4]
                    .copy_from_slice(&rel32.to_le_bytes());
            }
        }

        ExecutableBuffer::seal_from_bytes(&self.code, code_bytes_len)
    }
}
