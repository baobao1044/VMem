// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Unified x86-64 + 3-Byte VEX (`16 YMM`) + 4-Byte `EVEX` (`32 ZMM`, `AVX-512F/BW/VNNI/VPOPCNTDQ/VBMI`)
//! Machine-Code Emitter (`X64Assembler`) with Strict Windows x64 ABI Stack Prologue/Epilogue.
//!
//! ### v5 Hardware-Ceiling Upgrades
//! 1. **Full 16-GPR `ModR/M + SIB` Encoding ([`Gpr`])**:
//!    Correctly encodes `rm = 4` (`rsp` / `r12` -> mandatory `SIB = 0x24`) and `rm = 5`
//!    (`rbp` / `r13` with `disp == 0` -> `mod = 01, disp8 = 0x00`, avoiding `[rip + disp32]` /
//!    `[index * scale + disp32]` collisions). Backwards-compatible with [`VolatileGpr`].
//! 2. **Full 16-YMM Register File ([`Ymm`: `Ymm0..Ymm15`]) + [`Win64Frame`] Prologue/Epilogue**:
//!    Safely unlocks `ymm6..ymm15` for hoisted loop constants and multi-accumulator unrolling by
//!    saving 128-bit `xmm6..xmm15` (`vmovdqa`) and any non-volatile GPRs onto a 16-byte-aligned
//!    Win64 stack frame and restoring them before `vzeroupper; ret` (preserving all 17 Win64
//!    non-volatile register canaries!). Backwards-compatible with [`VolatileYmm`].
//! 3. **4-Byte `EVEX` (`0x62 P0 P1 P2`) Emitter ([`Zmm`: `Zmm0..Zmm31`], [`Opmask`: `K0..K7`])**:
//!    Emits verified 512-bit `AVX-512F`, `AVX-512BW`, `AVX-512VNNI` (`vpdpbusd`),
//!    `AVX-512VPOPCNTDQ` (`vpopcntd`, `vpopcntq`), and `AVX-512VBMI` (`vpermb`) instructions with
//!    compressed `disp8 * 64` tuple scaling and runtime CPUID guards ([`EvexCapabilities`]).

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

/// Full 16-register x86-64 general-purpose register file (`rax..r15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Gpr {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Gpr {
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

    /// Returns `true` if `self` is non-volatile under the Microsoft Windows x64 ABI.
    #[inline]
    pub const fn is_win64_nonvolatile(self) -> bool {
        matches!(
            self,
            Self::Rbx
                | Self::Rbp
                | Self::Rsi
                | Self::Rdi
                | Self::Rsp
                | Self::R12
                | Self::R13
                | Self::R14
                | Self::R15
        )
    }
}

impl From<VolatileGpr> for Gpr {
    #[inline]
    fn from(v: VolatileGpr) -> Self {
        match v {
            VolatileGpr::Rax => Self::Rax,
            VolatileGpr::Rcx => Self::Rcx,
            VolatileGpr::Rdx => Self::Rdx,
            VolatileGpr::R8 => Self::R8,
            VolatileGpr::R9 => Self::R9,
            VolatileGpr::R10 => Self::R10,
            VolatileGpr::R11 => Self::R11,
        }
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

/// Full 16-register 256-bit AVX2 vector register file (`ymm0..ymm15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Ymm {
    Ymm0 = 0,
    Ymm1 = 1,
    Ymm2 = 2,
    Ymm3 = 3,
    Ymm4 = 4,
    Ymm5 = 5,
    Ymm6 = 6,
    Ymm7 = 7,
    Ymm8 = 8,
    Ymm9 = 9,
    Ymm10 = 10,
    Ymm11 = 11,
    Ymm12 = 12,
    Ymm13 = 13,
    Ymm14 = 14,
    Ymm15 = 15,
}

impl Ymm {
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

    #[inline]
    pub const fn is_win64_nonvolatile(self) -> bool {
        (self as u8) >= 6
    }
}

impl From<VolatileYmm> for Ymm {
    #[inline]
    fn from(v: VolatileYmm) -> Self {
        match v {
            VolatileYmm::Ymm0 => Self::Ymm0,
            VolatileYmm::Ymm1 => Self::Ymm1,
            VolatileYmm::Ymm2 => Self::Ymm2,
            VolatileYmm::Ymm3 => Self::Ymm3,
            VolatileYmm::Ymm4 => Self::Ymm4,
            VolatileYmm::Ymm5 => Self::Ymm5,
        }
    }
}

/// Full 32-register 512-bit AVX-512 EVEX vector register file (`zmm0..zmm31`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Zmm {
    Zmm0 = 0,
    Zmm1 = 1,
    Zmm2 = 2,
    Zmm3 = 3,
    Zmm4 = 4,
    Zmm5 = 5,
    Zmm6 = 6,
    Zmm7 = 7,
    Zmm8 = 8,
    Zmm9 = 9,
    Zmm10 = 10,
    Zmm11 = 11,
    Zmm12 = 12,
    Zmm13 = 13,
    Zmm14 = 14,
    Zmm15 = 15,
    Zmm16 = 16,
    Zmm17 = 17,
    Zmm18 = 18,
    Zmm19 = 19,
    Zmm20 = 20,
    Zmm21 = 21,
    Zmm22 = 22,
    Zmm23 = 23,
    Zmm24 = 24,
    Zmm25 = 25,
    Zmm26 = 26,
    Zmm27 = 27,
    Zmm28 = 28,
    Zmm29 = 29,
    Zmm30 = 30,
    Zmm31 = 31,
}

impl Zmm {
    #[inline]
    pub const fn from_index(idx: u8) -> Self {
        assert!(idx < 32, "ZMM register index must be in 0..32");
        // SAFETY: `Zmm` is `#[repr(u8)]` covering every `0..=31` contiguously.
        unsafe { core::mem::transmute(idx) }
    }

    #[inline]
    pub const fn enc(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn low3(self) -> u8 {
        (self as u8) & 7
    }

    #[inline]
    pub const fn bit3(self) -> bool {
        ((self as u8) & 8) != 0
    }

    #[inline]
    pub const fn bit4(self) -> bool {
        ((self as u8) & 16) != 0
    }
}

/// AVX-512 EVEX opmask registers (`k0..k7`, where `K0` means unmasked).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Opmask {
    K0 = 0,
    K1 = 1,
    K2 = 2,
    K3 = 3,
    K4 = 4,
    K5 = 5,
    K6 = 6,
    K7 = 7,
}

/// Runtime x86-64 AVX-512 EVEX silicon feature snapshot via CPUID + OS XSAVE/ZMM state check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvexCapabilities {
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vnni: bool,
    pub avx512vpopcntdq: bool,
    pub avx512vbmi: bool,
}

impl EvexCapabilities {
    /// Detects live host CPU + OS `ZMM` context-switch support via `std::is_x86_feature_detected!`.
    pub fn detect() -> Self {
        Self {
            avx512f: std::is_x86_feature_detected!("avx512f"),
            avx512bw: std::is_x86_feature_detected!("avx512bw"),
            avx512vnni: std::is_x86_feature_detected!("avx512vnni"),
            avx512vpopcntdq: std::is_x86_feature_detected!("avx512vpopcntdq"),
            avx512vbmi: std::is_x86_feature_detected!("avx512vbmi"),
        }
    }
}

const EVEX_REQ_F: u8 = 1 << 0;
const EVEX_REQ_BW: u8 = 1 << 1;
const EVEX_REQ_VNNI: u8 = 1 << 2;
const EVEX_REQ_VPOPCNTDQ: u8 = 1 << 3;
const EVEX_REQ_VBMI: u8 = 1 << 4;

/// Saved Win64 non-volatile register frame emitted by [`X64Assembler::emit_win64_prologue`].
#[derive(Clone, Debug)]
pub struct Win64Frame {
    saved_gprs: Vec<Gpr>,
    saved_xmms: Vec<Ymm>,
    sub_rsp_bytes: i32,
}

/// Handle to a deduplicated 32-byte aligned vector constant placed in the RIP-relative constant pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstId(usize);

/// Handle to a deduplicated 64-byte aligned 512-bit EVEX constant in the RIP-relative constant pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Const512Id(usize);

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
    is_512: bool,
}

/// Unified x86-64 + VEX (`16 YMM`) + EVEX (`32 ZMM`) machine-code assembler.
pub struct X64Assembler {
    code: Vec<u8>,
    consts256: Vec<[u8; 32]>,
    consts512: Vec<[u8; 64]>,
    labels: Vec<Option<usize>>,
    branch_fixups: Vec<BranchFixup>,
    const_fixups: Vec<ConstFixup>,
    evex_required_mask: u8,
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
            consts256: Vec::with_capacity(8),
            consts512: Vec::new(),
            labels: Vec::with_capacity(16),
            branch_fixups: Vec::with_capacity(16),
            const_fixups: Vec::with_capacity(16),
            evex_required_mask: 0,
        }
    }

    /// Current byte offset in the instruction stream (also usable as a secondary entry offset).
    #[inline]
    pub fn current_offset(&self) -> usize {
        self.code.len()
    }

    /// Aligns the current instruction offset to `align` (power of 2) using `0xCC` (`INT3`) padding
    /// between independent functions inside the same `W^X` page.
    pub fn align_with_int3(&mut self, align: usize) {
        assert!(align.is_power_of_two());
        while (self.code.len() & (align - 1)) != 0 {
            self.code.push(0xCC);
        }
    }

    /// Registers (or deduplicates) a 32-byte aligned vector constant for `[rip + disp32]` addressing.
    pub fn add_const256(&mut self, value: [u8; 32]) -> ConstId {
        if let Some(pos) = self.consts256.iter().position(|c| *c == value) {
            return ConstId(pos);
        }
        let idx = self.consts256.len();
        self.consts256.push(value);
        ConstId(idx)
    }

    /// Registers (or deduplicates) a 64-byte aligned 512-bit constant for EVEX `[rip + disp32]`.
    pub fn add_const512(&mut self, value: [u8; 64]) -> Const512Id {
        if let Some(pos) = self.consts512.iter().position(|c| *c == value) {
            return Const512Id(pos);
        }
        let idx = self.consts512.len();
        self.consts512.push(value);
        Const512Id(idx)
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
        x_ext: bool,
        b_ext: bool,
        mmmmm: u8,
        w: bool,
        vvvv: u8,
        l_256: bool,
        pp: u8,
    ) {
        let r_inv = if r_ext { 0x00 } else { 0x80 };
        let x_inv = if x_ext { 0x00 } else { 0x40 };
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

    /// Emits a 4-byte Intel SDM `EVEX` prefix (`0x62 P0 P1 P2`).
    ///
    /// Note on `x_bit`:
    /// - For register-to-register (`ModR/M.mod == 0b11`), `P0.X` carries inverted `rm_zmm.bit4()`!
    /// - For memory addressing, `P0.X` carries inverted `sib_index.is_ext()` (`false` -> `P0.X = 1` when no SIB index).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn emit_evex(
        &mut self,
        r_bit3: bool,
        r_bit4: bool,
        x_bit: bool,
        b_bit3: bool,
        mmm: u8,
        w: bool,
        vvvv5: u8,
        pp: u8,
        ll: u8,
        b_bcast: bool,
        aaa: Opmask,
        z_zeroing: bool,
    ) {
        let r_inv = if r_bit3 { 0x00 } else { 0x80 };
        let x_inv = if x_bit { 0x00 } else { 0x40 };
        let b_inv = if b_bit3 { 0x00 } else { 0x20 };
        let rp_inv = if r_bit4 { 0x00 } else { 0x10 };
        let p0 = r_inv | x_inv | b_inv | rp_inv | (mmm & 0x07);

        let w_bit = if w { 0x80 } else { 0x00 };
        let v_inv = ((!vvvv5) & 0x0F) << 3;
        let p1 = w_bit | v_inv | 0x04 | (pp & 0x03);

        let z_bit = if z_zeroing { 0x80 } else { 0x00 };
        let ll_bits = (ll & 0x03) << 5;
        let b_bit = if b_bcast { 0x10 } else { 0x00 };
        let vp_inv = if (vvvv5 & 0x10) != 0 { 0x00 } else { 0x08 };
        let p2 = z_bit | ll_bits | b_bit | vp_inv | ((aaa as u8) & 0x07);

        self.code.extend_from_slice(&[0x62, p0, p1, p2]);
    }

    /// Full 16-GPR `[base + disp]` `ModR/M (+ optional SIB 0x24)` emitter:
    /// - `rm == 4` (`rsp` / `r12`): emits mandatory `SIB = 0x24` (`index = none(4), base = 4`).
    /// - `rm == 5` (`rbp` / `r13`) with `disp == 0`: emits `mod = 01, disp8 = 0x00` to avoid `[rip + disp32]`.
    #[inline]
    fn emit_mem_modrm_disp_gpr(&mut self, reg_low3: u8, base: Gpr, disp: i32) {
        let rm = base.low3();
        let reg_bits = (reg_low3 & 7) << 3;

        if rm == 4 {
            // rsp or r12 requires SIB byte 0x24 (scale=0, index=100 none, base=100)
            if disp == 0 {
                self.code.push(reg_bits | 0x04);
                self.code.push(0x24);
            } else if (-128..=127).contains(&disp) {
                self.code.push(0x40 | reg_bits | 0x04);
                self.code.push(0x24);
                self.code.push(disp as i8 as u8);
            } else {
                self.code.push(0x80 | reg_bits | 0x04);
                self.code.push(0x24);
                self.code.extend_from_slice(&disp.to_le_bytes());
            }
        } else if disp == 0 && rm != 5 {
            self.code.push(reg_bits | rm);
        } else if (-128..=127).contains(&disp) {
            // Also handles `disp == 0 && rm == 5` (`rbp` / `r13` -> `mod = 01, disp8 = 0x00`)!
            self.code.push(0x40 | reg_bits | rm);
            self.code.push(disp as i8 as u8);
        } else {
            self.code.push(0x80 | reg_bits | rm);
            self.code.extend_from_slice(&disp.to_le_bytes());
        }
    }

    /// EVEX `[base + disp]` `ModR/M (+ SIB 0x24)` emitter accounting for EVEX compressed `disp8 * tuple_bytes` scaling!
    #[inline]
    fn emit_evex_mem_modrm_disp(&mut self, reg_low3: u8, base: Gpr, disp: i32, tuple_bytes: i32) {
        let rm = base.low3();
        let reg_bits = (reg_low3 & 7) << 3;
        let can_disp8 = disp % tuple_bytes == 0 && (-128..=127).contains(&(disp / tuple_bytes));
        let scaled_disp8 = if can_disp8 {
            (disp / tuple_bytes) as i8 as u8
        } else {
            0
        };

        if rm == 4 {
            if disp == 0 {
                self.code.push(reg_bits | 0x04);
                self.code.push(0x24);
            } else if can_disp8 {
                self.code.push(0x40 | reg_bits | 0x04);
                self.code.push(0x24);
                self.code.push(scaled_disp8);
            } else {
                self.code.push(0x80 | reg_bits | 0x04);
                self.code.push(0x24);
                self.code.extend_from_slice(&disp.to_le_bytes());
            }
        } else if disp == 0 && rm != 5 {
            self.code.push(reg_bits | rm);
        } else if can_disp8 {
            // Includes `disp == 0 && rm == 5` (`rbp` / `r13` -> `mod = 01, disp8 = 0x00`, `0 * N == 0`)!
            self.code.push(0x40 | reg_bits | rm);
            self.code.push(scaled_disp8);
        } else {
            self.code.push(0x80 | reg_bits | rm);
            self.code.extend_from_slice(&disp.to_le_bytes());
        }
    }

    /// Full 16-GPR SIB `[base + index * (1 << scale_shift)]` emitter (handles `rbp`/`r13` base via `mod=01 disp8=0`).
    #[inline]
    pub fn emit_sib_gpr(&mut self, reg_low3: u8, base: Gpr, index: Gpr, scale_shift: u8) {
        assert!(scale_shift <= 3, "SIB scale_shift must be in 0..=3");
        assert_ne!(index, Gpr::Rsp, "rsp cannot be used as an x86-64 SIB index");
        let reg_bits = (reg_low3 & 7) << 3;
        let sib = (scale_shift << 6) | (index.low3() << 3) | base.low3();
        if base.low3() == 5 {
            // mod=00 with SIB.base=5 encodes [index*scale + disp32] (no base!), so rbp/r13 requires mod=01 disp8=0.
            self.code.push(0x40 | reg_bits | 0x04);
            self.code.push(sib);
            self.code.push(0x00);
        } else {
            self.code.push(reg_bits | 0x04);
            self.code.push(sib);
        }
    }

    #[inline]
    fn emit_rip_const_modrm(&mut self, reg_low3: u8, const_idx: usize, is_512: bool) {
        self.code.push(((reg_low3 & 7) << 3) | 0b101);
        let disp32_offset = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        self.const_fixups.push(ConstFixup {
            disp32_offset,
            const_idx,
            is_512,
        });
    }

    // ==================== Win64 ABI Prologue / Epilogue ====================

    /// `push reg64` (`[REX.B] + 50+rd`).
    pub fn push_gpr64(&mut self, reg: impl Into<Gpr>) {
        let r = reg.into();
        assert_ne!(r, Gpr::Rsp, "do not push rsp in JIT prologue");
        if r.is_ext() {
            self.code.push(Self::rex(false, false, false, true));
        }
        self.code.push(0x50 + r.low3());
    }

    /// `pop reg64` (`[REX.B] + 58+rd`).
    pub fn pop_gpr64(&mut self, reg: impl Into<Gpr>) {
        let r = reg.into();
        assert_ne!(r, Gpr::Rsp, "do not pop rsp in JIT epilogue");
        if r.is_ext() {
            self.code.push(Self::rex(false, false, false, true));
        }
        self.code.push(0x58 + r.low3());
    }

    /// `vmovdqa xmmword ptr [base + disp], xmm_src` (`VEX.128.66.0F.WIG 7F /r`).
    pub fn vmovdqa128_store(&mut self, base: impl Into<Gpr>, disp: i32, src: impl Into<Ymm>) {
        let b = base.into();
        let s = src.into();
        self.emit_vex3(s.is_ext(), false, b.is_ext(), 0x01, false, 0, false, 0x01);
        self.code.push(0x7F);
        self.emit_mem_modrm_disp_gpr(s.low3(), b, disp);
    }

    /// `vmovdqa xmm_dst, xmmword ptr [base + disp]` (`VEX.128.66.0F.WIG 6F /r`).
    pub fn vmovdqa128_load(&mut self, dst: impl Into<Ymm>, base: impl Into<Gpr>, disp: i32) {
        let d = dst.into();
        let b = base.into();
        self.emit_vex3(d.is_ext(), false, b.is_ext(), 0x01, false, 0, false, 0x01);
        self.code.push(0x6F);
        self.emit_mem_modrm_disp_gpr(d.low3(), b, disp);
    }

    /// Emits a strict Microsoft Windows x64 ABI prologue saving any requested non-volatile GPRs
    /// (`rbx, rbp, rsi, rdi, r12..r15`) and non-volatile vector registers (`xmm6..xmm15`, 128-bit)
    /// onto a 16-byte-aligned stack frame.
    pub fn emit_win64_prologue(
        &mut self,
        saved_gprs: &[Gpr],
        used_ymms: &[Ymm],
    ) -> Win64Frame {
        let mut gprs = Vec::with_capacity(saved_gprs.len());
        for &g in saved_gprs {
            assert_ne!(g, Gpr::Rsp);
            if !gprs.contains(&g) {
                self.push_gpr64(g);
                gprs.push(g);
            }
        }

        let mut xmms = Vec::new();
        for &y in used_ymms {
            if y.is_win64_nonvolatile() && !xmms.contains(&y) {
                xmms.push(y);
            }
        }

        let sub_rsp_bytes = if xmms.is_empty() {
            // Only align rsp if odd/even pushes require 16B alignment (leaf JIT makes no sub-calls,
            // so 0 stack allocation is needed when no XMMs are saved).
            0
        } else {
            // Entry `rsp % 16 == 8`. After `p = gprs.len()` 8B pushes:
            // - if `p` is even, `rsp % 16 == 8` -> add 8B pad so `rsp % 16 == 0`!
            // - if `p` is odd,  `rsp % 16 == 0` -> add 0B pad!
            let pad = if gprs.len() % 2 == 0 { 8 } else { 0 };
            (xmms.len() as i32) * 16 + pad
        };

        if sub_rsp_bytes > 0 {
            self.sub_imm_gpr64(Gpr::Rsp, sub_rsp_bytes);
            for (i, &y) in xmms.iter().enumerate() {
                self.vmovdqa128_store(Gpr::Rsp, (i as i32) * 16, y);
            }
        }

        Win64Frame {
            saved_gprs: gprs,
            saved_xmms: xmms,
            sub_rsp_bytes,
        }
    }

    /// Restores all non-volatile `xmm6..xmm15` and GPRs saved by `frame`, emits `vzeroupper`, and `ret`.
    pub fn emit_win64_epilogue(&mut self, frame: &Win64Frame) {
        if frame.sub_rsp_bytes > 0 {
            for (i, &y) in frame.saved_xmms.iter().enumerate() {
                self.vmovdqa128_load(y, Gpr::Rsp, (i as i32) * 16);
            }
            self.add_imm_gpr64(Gpr::Rsp, frame.sub_rsp_bytes);
        }
        for &g in frame.saved_gprs.iter().rev() {
            self.pop_gpr64(g);
        }
        self.vzeroupper();
        self.ret();
    }

    // ==================== Scalar x86-64 Instructions ====================

    /// `xor dst32, dst32` (zeros full 64-bit `dst`).
    pub fn xor_zero_gpr(&mut self, dst: impl Into<Gpr>) {
        let d = dst.into();
        if d.is_ext() {
            self.code.push(Self::rex(false, true, false, true));
        }
        self.code.push(0x31);
        self.code.push(0xC0 | (d.low3() << 3) | d.low3());
    }

    /// `mov dst64, src64` (`REX.W + 89 /r`).
    pub fn mov_gpr64(&mut self, dst: impl Into<Gpr>, src: impl Into<Gpr>) {
        let d = dst.into();
        let s = src.into();
        self.code
            .push(Self::rex(true, s.is_ext(), false, d.is_ext()));
        self.code.push(0x89);
        self.code.push(0xC0 | (s.low3() << 3) | d.low3());
    }

    /// `mov dst64, imm64` (optimizes `0` to `xor dst32, dst32`).
    pub fn mov_imm64(&mut self, dst: impl Into<Gpr>, imm: u64) {
        let d = dst.into();
        if imm == 0 {
            self.xor_zero_gpr(d);
            return;
        }
        self.code.push(Self::rex(true, false, false, d.is_ext()));
        self.code.push(0xB8 + d.low3());
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    /// `mov dst64, qword ptr [base + disp]` (`REX.W + 8B /r`).
    pub fn load_mem64(&mut self, dst: impl Into<Gpr>, base: impl Into<Gpr>, disp: i32) {
        let d = dst.into();
        let b = base.into();
        self.code
            .push(Self::rex(true, d.is_ext(), false, b.is_ext()));
        self.code.push(0x8B);
        self.emit_mem_modrm_disp_gpr(d.low3(), b, disp);
    }

    /// `mov qword ptr [base + disp], src64` (`REX.W + 89 /r`).
    pub fn store_mem64(&mut self, base: impl Into<Gpr>, disp: i32, src: impl Into<Gpr>) {
        let b = base.into();
        let s = src.into();
        self.code
            .push(Self::rex(true, s.is_ext(), false, b.is_ext()));
        self.code.push(0x89);
        self.emit_mem_modrm_disp_gpr(s.low3(), b, disp);
    }

    /// `add dst64, src64` (`REX.W + 01 /r`).
    pub fn add_gpr64(&mut self, dst: impl Into<Gpr>, src: impl Into<Gpr>) {
        let d = dst.into();
        let s = src.into();
        self.code
            .push(Self::rex(true, s.is_ext(), false, d.is_ext()));
        self.code.push(0x01);
        self.code.push(0xC0 | (s.low3() << 3) | d.low3());
    }

    /// `add dst64, imm` (`REX.W + 83 /0 ib` or `81 /0 id`).
    pub fn add_imm_gpr64(&mut self, dst: impl Into<Gpr>, imm: i32) {
        if imm == 0 {
            return;
        }
        let d = dst.into();
        self.code.push(Self::rex(true, false, false, d.is_ext()));
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xC0 | d.low3());
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xC0 | d.low3());
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    /// `sub dst64, imm` (`REX.W + 83 /5 ib` or `81 /5 id`, updates `ZF`/`CF`).
    pub fn sub_imm_gpr64(&mut self, dst: impl Into<Gpr>, imm: i32) {
        let d = dst.into();
        self.code.push(Self::rex(true, false, false, d.is_ext()));
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xC0 | (5 << 3) | d.low3());
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xC0 | (5 << 3) | d.low3());
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    /// `inc dst64` (`REX.W + FF /0`).
    pub fn inc_gpr64(&mut self, dst: impl Into<Gpr>) {
        let d = dst.into();
        self.code.push(Self::rex(true, false, false, d.is_ext()));
        self.code.push(0xFF);
        self.code.push(0xC0 | d.low3());
    }

    /// `shl dst64, imm8` (`REX.W + C1 /4 ib`).
    pub fn shl_imm_gpr64(&mut self, dst: impl Into<Gpr>, shift: u8) {
        if shift == 0 {
            return;
        }
        let d = dst.into();
        self.code.push(Self::rex(true, false, false, d.is_ext()));
        self.code.push(0xC1);
        self.code.push(0xC0 | (4 << 3) | d.low3());
        self.code.push(shift);
    }

    /// `shr dst64, imm8` (`REX.W + C1 /5 ib`).
    pub fn shr_imm_gpr64(&mut self, dst: impl Into<Gpr>, shift: u8) {
        if shift == 0 {
            return;
        }
        let d = dst.into();
        self.code.push(Self::rex(true, false, false, d.is_ext()));
        self.code.push(0xC1);
        self.code.push(0xC0 | (5 << 3) | d.low3());
        self.code.push(shift);
    }

    /// `imul dst64, src64` (`REX.W + 0F AF /r`).
    pub fn imul_gpr64(&mut self, dst: impl Into<Gpr>, src: impl Into<Gpr>) {
        let d = dst.into();
        let s = src.into();
        self.code
            .push(Self::rex(true, d.is_ext(), false, s.is_ext()));
        self.code.push(0x0F);
        self.code.push(0xAF);
        self.code.push(0xC0 | (d.low3() << 3) | s.low3());
    }

    /// `test a64, b64` (`REX.W + 85 /r`).
    pub fn test_gpr64(&mut self, a: impl Into<Gpr>, b: impl Into<Gpr>) {
        let a = a.into();
        let b = b.into();
        self.code
            .push(Self::rex(true, b.is_ext(), false, a.is_ext()));
        self.code.push(0x85);
        self.code.push(0xC0 | (b.low3() << 3) | a.low3());
    }

    /// `cmp a64, b64` (`REX.W + 39 /r`).
    pub fn cmp_gpr64(&mut self, a: impl Into<Gpr>, b: impl Into<Gpr>) {
        let a = a.into();
        let b = b.into();
        self.code
            .push(Self::rex(true, b.is_ext(), false, a.is_ext()));
        self.code.push(0x39);
        self.code.push(0xC0 | (b.low3() << 3) | a.low3());
    }

    /// `sub dst64, src64` (`REX.W + 29 /r`).
    pub fn sub_gpr64(&mut self, dst: impl Into<Gpr>, src: impl Into<Gpr>) {
        let d = dst.into();
        let s = src.into();
        self.code
            .push(Self::rex(true, s.is_ext(), false, d.is_ext()));
        self.code.push(0x29);
        self.code.push(0xC0 | (s.low3() << 3) | d.low3());
    }

    /// `and dst64, imm32_sign_ext` (`REX.W + 81 /4 id` or `83 /4 ib`).
    pub fn and_imm_gpr64(&mut self, dst: impl Into<Gpr>, imm: i32) {
        let d = dst.into();
        self.code.push(Self::rex(true, false, false, d.is_ext()));
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xC0 | (4 << 3) | d.low3());
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xC0 | (4 << 3) | d.low3());
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    /// `cmp reg64, imm` (`REX.W + 83 /7 ib` or `81 /7 id`).
    pub fn cmp_imm_gpr64(&mut self, reg: impl Into<Gpr>, imm: i32) {
        let r = reg.into();
        self.code.push(Self::rex(true, false, false, r.is_ext()));
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xC0 | (7 << 3) | r.low3());
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xC0 | (7 << 3) | r.low3());
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    /// `popcnt dst32, src32` (`F3 [REX] 0F B8 /r`).
    pub fn popcnt_gpr32(&mut self, dst: impl Into<Gpr>, src: impl Into<Gpr>) {
        let d = dst.into();
        let s = src.into();
        self.code.push(0xF3);
        if d.is_ext() || s.is_ext() {
            self.code
                .push(Self::rex(false, d.is_ext(), false, s.is_ext()));
        }
        self.code.push(0x0F);
        self.code.push(0xB8);
        self.code.push(0xC0 | (d.low3() << 3) | s.low3());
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
    fn emit_jcc(&mut self, cc: u8, label: Label) {
        self.code.push(0x0F);
        self.code.push(cc);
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

    // ==================== VEX AVX2 Instructions (`Ymm0..Ymm15`) ====================

    /// `vzeroupper` (`C5 F8 77`) — clears upper bits `[MAXVL-1:128]` while preserving `xmm0..xmm15`.
    pub fn vzeroupper(&mut self) {
        self.code.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }

    /// `vmovdqu dst_ymm, ymmword ptr [base + disp]` (`VEX.256.F3.0F.WIG 6F /r`).
    pub fn vmovdqu_load(&mut self, dst: impl Into<Ymm>, base: impl Into<Gpr>, disp: i32) {
        let d = dst.into();
        let b = base.into();
        self.emit_vex3(d.is_ext(), false, b.is_ext(), 0x01, false, 0, true, 0x02);
        self.code.push(0x6F);
        self.emit_mem_modrm_disp_gpr(d.low3(), b, disp);
    }

    /// `vmovdqu ymmword ptr [base + disp], src_ymm` (`VEX.256.F3.0F.WIG 7F /r`).
    pub fn vmovdqu_store(&mut self, base: impl Into<Gpr>, disp: i32, src: impl Into<Ymm>) {
        let b = base.into();
        let s = src.into();
        self.emit_vex3(s.is_ext(), false, b.is_ext(), 0x01, false, 0, true, 0x02);
        self.code.push(0x7F);
        self.emit_mem_modrm_disp_gpr(s.low3(), b, disp);
    }

    /// `vmovdqa dst_ymm, ymmword ptr [rip + const_id]` (`VEX.256.66.0F.WIG 6F /r`).
    pub fn vmovdqa_const(&mut self, dst: impl Into<Ymm>, c: ConstId) {
        let d = dst.into();
        self.emit_vex3(d.is_ext(), false, false, 0x01, false, 0, true, 0x01);
        self.code.push(0x6F);
        self.emit_rip_const_modrm(d.low3(), c.0, false);
    }

    #[inline]
    fn emit_avx2_binop_rr(
        &mut self,
        opcode: u8,
        dst: impl Into<Ymm>,
        s1: impl Into<Ymm>,
        s2: impl Into<Ymm>,
    ) {
        let d = dst.into();
        let s1 = s1.into();
        let s2 = s2.into();
        self.emit_vex3(d.is_ext(), false, s2.is_ext(), 0x01, false, s1.enc(), true, 0x01);
        self.code.push(opcode);
        self.code.push(0xC0 | (d.low3() << 3) | s2.low3());
    }

    #[inline]
    fn emit_avx2_binop_rc(
        &mut self,
        opcode: u8,
        dst: impl Into<Ymm>,
        s1: impl Into<Ymm>,
        c: ConstId,
    ) {
        let d = dst.into();
        let s1 = s1.into();
        self.emit_vex3(d.is_ext(), false, false, 0x01, false, s1.enc(), true, 0x01);
        self.code.push(opcode);
        self.emit_rip_const_modrm(d.low3(), c.0, false);
    }

    pub fn vpxor_zero(&mut self, dst: impl Into<Ymm>) {
        let d = dst.into();
        self.emit_avx2_binop_rr(0xEF, d, d, d);
    }

    pub fn vpand_rr(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, s2: impl Into<Ymm>) {
        self.emit_avx2_binop_rr(0xDB, dst, s1, s2);
    }

    pub fn vpand_rc(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, c: ConstId) {
        self.emit_avx2_binop_rc(0xDB, dst, s1, c);
    }

    pub fn vpandn_rr(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, s2: impl Into<Ymm>) {
        self.emit_avx2_binop_rr(0xDF, dst, s1, s2);
    }

    pub fn vpor_rr(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, s2: impl Into<Ymm>) {
        self.emit_avx2_binop_rr(0xEB, dst, s1, s2);
    }

    pub fn vpsubb_rr(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, s2: impl Into<Ymm>) {
        self.emit_avx2_binop_rr(0xF8, dst, s1, s2);
    }

    pub fn vpsubb_rc(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, c: ConstId) {
        self.emit_avx2_binop_rc(0xF8, dst, s1, c);
    }

    pub fn vpaddb_rr(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, s2: impl Into<Ymm>) {
        self.emit_avx2_binop_rr(0xFC, dst, s1, s2);
    }

    pub fn vpaddq_rr(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, s2: impl Into<Ymm>) {
        self.emit_avx2_binop_rr(0xD4, dst, s1, s2);
    }

    pub fn vpcmpeqb_rr(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, s2: impl Into<Ymm>) {
        self.emit_avx2_binop_rr(0x74, dst, s1, s2);
    }

    pub fn vpcmpeqb_rc(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, c: ConstId) {
        self.emit_avx2_binop_rc(0x74, dst, s1, c);
    }

    pub fn vpcmpgtb_rr(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, s2: impl Into<Ymm>) {
        self.emit_avx2_binop_rr(0x64, dst, s1, s2);
    }

    pub fn vpcmpgtb_rc(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, c: ConstId) {
        self.emit_avx2_binop_rc(0x64, dst, s1, c);
    }

    pub fn vpmaxub_rr(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, s2: impl Into<Ymm>) {
        self.emit_avx2_binop_rr(0xDE, dst, s1, s2);
    }

    pub fn vpmaxub_rc(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, c: ConstId) {
        self.emit_avx2_binop_rc(0xDE, dst, s1, c);
    }

    pub fn vpminub_rr(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, s2: impl Into<Ymm>) {
        self.emit_avx2_binop_rr(0xDA, dst, s1, s2);
    }

    pub fn vpminub_rc(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, c: ConstId) {
        self.emit_avx2_binop_rc(0xDA, dst, s1, c);
    }

    pub fn vpsadbw_rr(&mut self, dst: impl Into<Ymm>, s1: impl Into<Ymm>, s2: impl Into<Ymm>) {
        self.emit_avx2_binop_rr(0xF6, dst, s1, s2);
    }

    /// `vpsrlw dst, src, imm8` (`VEX.256.66.0F.WIG 71 /2 ib`).
    pub fn vpsrlw_imm(&mut self, dst: impl Into<Ymm>, src: impl Into<Ymm>, imm8: u8) {
        let d = dst.into();
        let s = src.into();
        self.emit_vex3(false, false, s.is_ext(), 0x01, false, d.enc(), true, 0x01);
        self.code.push(0x71);
        self.code.push(0xC0 | (2 << 3) | s.low3());
        self.code.push(imm8);
    }

    /// `vptest a, b` (`VEX.256.66.0F38.W0 17 /r`, sets `ZF = 1` iff `(a & b) == 0`).
    pub fn vptest(&mut self, a: impl Into<Ymm>, b: impl Into<Ymm>) {
        let a = a.into();
        let b = b.into();
        self.emit_vex3(a.is_ext(), false, b.is_ext(), 0x02, false, 0, true, 0x01);
        self.code.push(0x17);
        self.code.push(0xC0 | (a.low3() << 3) | b.low3());
    }

    /// `vpmovmskb dst_gpr, src_ymm` (`VEX.256.66.0F.WIG D7 /r`).
    pub fn vpmovmskb(&mut self, dst: impl Into<Gpr>, src: impl Into<Ymm>) {
        let d = dst.into();
        let s = src.into();
        self.emit_vex3(d.is_ext(), false, s.is_ext(), 0x01, false, 0, true, 0x01);
        self.code.push(0xD7);
        self.code.push(0xC0 | (d.low3() << 3) | s.low3());
    }

    /// Horizontally sums the `4 x u64` lanes of `src` into `dst_gpr` using `scratch0` and `scratch1`.
    pub fn emit_hsum_u64_ymm(
        &mut self,
        src: impl Into<Ymm>,
        scratch0: impl Into<Ymm>,
        scratch1: impl Into<Ymm>,
        dst_gpr: impl Into<Gpr>,
    ) {
        let src = src.into();
        let scratch0 = scratch0.into();
        let scratch1 = scratch1.into();
        let dst_gpr = dst_gpr.into();
        debug_assert_ne!(src, scratch0);
        debug_assert_ne!(scratch0, scratch1);

        // 1. vextracti128 xmm_scratch0, ymm_src, 1 (VEX.256.66.0F3A.W0 39 /r ib)
        self.emit_vex3(
            src.is_ext(),
            false,
            scratch0.is_ext(),
            0x03,
            false,
            0,
            true,
            0x01,
        );
        self.code.push(0x39);
        self.code.push(0xC0 | (src.low3() << 3) | scratch0.low3());
        self.code.push(1);

        // 2. vpaddq xmm_scratch0, xmm_scratch0, xmm_src (VEX.128.66.0F.WIG D4 /r)
        self.emit_vex3(
            scratch0.is_ext(),
            false,
            src.is_ext(),
            0x01,
            false,
            scratch0.enc(),
            false,
            0x01,
        );
        self.code.push(0xD4);
        self.code.push(0xC0 | (scratch0.low3() << 3) | src.low3());

        // 3. vpsrldq xmm_scratch1, xmm_scratch0, 8 (VEX.128.66.0F.WIG 73 /3 ib)
        self.emit_vex3(
            false,
            false,
            scratch0.is_ext(),
            0x01,
            false,
            scratch1.enc(),
            false,
            0x01,
        );
        self.code.push(0x73);
        self.code.push(0xC0 | (3 << 3) | scratch0.low3());
        self.code.push(8);

        // 4. vpaddq xmm_scratch0, xmm_scratch0, xmm_scratch1 (VEX.128.66.0F.WIG D4 /r)
        self.emit_vex3(
            scratch0.is_ext(),
            false,
            scratch1.is_ext(),
            0x01,
            false,
            scratch0.enc(),
            false,
            0x01,
        );
        self.code.push(0xD4);
        self.code
            .push(0xC0 | (scratch0.low3() << 3) | scratch1.low3());

        // 5. vmovq dst_gpr, xmm_scratch0 (VEX.128.66.0F.W1 7E /r)
        self.emit_vex3(
            scratch0.is_ext(),
            false,
            dst_gpr.is_ext(),
            0x01,
            true,
            0,
            false,
            0x01,
        );
        self.code.push(0x7E);
        self.code
            .push(0xC0 | (scratch0.low3() << 3) | dst_gpr.low3());
    }

    // ==================== 4-Byte EVEX AVX-512 Instructions (`Zmm0..Zmm31`) ====================

    /// `vmovdqu32 zmm_dst, zmmword ptr [base + disp]` (`EVEX.512.F3.0F.W0 6F /r`, `AVX-512F`, `disp8*64`).
    pub fn evex_vmovdqu32_load(&mut self, dst: Zmm, base: impl Into<Gpr>, disp: i32) {
        self.evex_required_mask |= EVEX_REQ_F;
        let b = base.into();
        self.emit_evex(
            dst.bit3(),
            dst.bit4(),
            false,
            b.is_ext(),
            0x01,
            false,
            0,
            0x02, // F3
            0b10, // 512-bit
            false,
            Opmask::K0,
            false,
        );
        self.code.push(0x6F);
        self.emit_evex_mem_modrm_disp(dst.low3(), b, disp, 64);
    }

    /// `vmovdqu32 zmmword ptr [base + disp], zmm_src` (`EVEX.512.F3.0F.W0 7F /r`, `AVX-512F`, `disp8*64`).
    pub fn evex_vmovdqu32_store(&mut self, base: impl Into<Gpr>, disp: i32, src: Zmm) {
        self.evex_required_mask |= EVEX_REQ_F;
        let b = base.into();
        self.emit_evex(
            src.bit3(),
            src.bit4(),
            false,
            b.is_ext(),
            0x01,
            false,
            0,
            0x02,
            0b10,
            false,
            Opmask::K0,
            false,
        );
        self.code.push(0x7F);
        self.emit_evex_mem_modrm_disp(src.low3(), b, disp, 64);
    }

    /// `vmovdqa64 zmm_dst, zmmword ptr [rip + const512]` (`EVEX.512.66.0F.W1 6F /r`, `AVX-512F`).
    pub fn evex_vmovdqa64_const(&mut self, dst: Zmm, c: Const512Id) {
        self.evex_required_mask |= EVEX_REQ_F;
        self.emit_evex(
            dst.bit3(),
            dst.bit4(),
            false,
            false,
            0x01,
            true,
            0,
            0x01,
            0b10,
            false,
            Opmask::K0,
            false,
        );
        self.code.push(0x6F);
        self.emit_rip_const_modrm(dst.low3(), c.0, true);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn emit_evex512_rr(
        &mut self,
        req_flag: u8,
        mmm: u8,
        w: bool,
        pp: u8,
        opcode: u8,
        dst: Zmm,
        s1_opt: Option<Zmm>,
        s2: Zmm,
        mask: Opmask,
        zeroing: bool,
    ) {
        self.evex_required_mask |= EVEX_REQ_F | req_flag;
        let v5 = s1_opt.map_or(0, |z| z.enc());
        self.emit_evex(
            dst.bit3(),
            dst.bit4(),
            s2.bit4(), // P0.X carries inverted rm[4] for register-direct ZMM 16..31!
            s2.bit3(),
            mmm,
            w,
            v5,
            pp,
            0b10,
            false,
            mask,
            zeroing && mask != Opmask::K0,
        );
        self.code.push(opcode);
        self.code.push(0xC0 | (dst.low3() << 3) | s2.low3());
    }

    /// `vpxorq zmm_dst, zmm_s1, zmm_s2` (`EVEX.512.66.0F.W1 EF /r`, `AVX-512F`).
    pub fn evex_vpxorq_rr(&mut self, dst: Zmm, s1: Zmm, s2: Zmm) {
        self.emit_evex512_rr(EVEX_REQ_F, 0x01, true, 0x01, 0xEF, dst, Some(s1), s2, Opmask::K0, false);
    }

    /// `vpandq zmm_dst, zmm_s1, zmm_s2` (`EVEX.512.66.0F.W1 DB /r`, `AVX-512F`).
    pub fn evex_vpandq_rr(&mut self, dst: Zmm, s1: Zmm, s2: Zmm) {
        self.emit_evex512_rr(EVEX_REQ_F, 0x01, true, 0x01, 0xDB, dst, Some(s1), s2, Opmask::K0, false);
    }

    /// `vpaddd zmm_dst, zmm_s1, zmm_s2` (`EVEX.512.66.0F.W0 FE /r`, `AVX-512F`).
    pub fn evex_vpaddd_rr(&mut self, dst: Zmm, s1: Zmm, s2: Zmm) {
        self.emit_evex512_rr(EVEX_REQ_F, 0x01, false, 0x01, 0xFE, dst, Some(s1), s2, Opmask::K0, false);
    }

    /// `vpaddq zmm_dst, zmm_s1, zmm_s2` (`EVEX.512.66.0F.W1 D4 /r`, `AVX-512F`).
    pub fn evex_vpaddq_rr(&mut self, dst: Zmm, s1: Zmm, s2: Zmm) {
        self.emit_evex512_rr(EVEX_REQ_F, 0x01, true, 0x01, 0xD4, dst, Some(s1), s2, Opmask::K0, false);
    }

    /// `vpsubb zmm_dst, zmm_s1, zmm_s2` (`EVEX.512.66.0F.WIG F8 /r`, `AVX-512BW`).
    pub fn evex_vpsubb_rr(&mut self, dst: Zmm, s1: Zmm, s2: Zmm) {
        self.emit_evex512_rr(EVEX_REQ_BW, 0x01, false, 0x01, 0xF8, dst, Some(s1), s2, Opmask::K0, false);
    }

    /// `vpmaxub zmm_dst, zmm_s1, zmm_s2` (`EVEX.512.66.0F.WIG DE /r`, `AVX-512BW`).
    pub fn evex_vpmaxub_rr(&mut self, dst: Zmm, s1: Zmm, s2: Zmm) {
        self.emit_evex512_rr(EVEX_REQ_BW, 0x01, false, 0x01, 0xDE, dst, Some(s1), s2, Opmask::K0, false);
    }

    /// `vpsadbw zmm_dst, zmm_s1, zmm_s2` (`EVEX.512.66.0F.WIG F6 /r`, `AVX-512BW`).
    pub fn evex_vpsadbw_rr(&mut self, dst: Zmm, s1: Zmm, s2: Zmm) {
        self.emit_evex512_rr(EVEX_REQ_BW, 0x01, false, 0x01, 0xF6, dst, Some(s1), s2, Opmask::K0, false);
    }

    /// `vpdpbusd zmm_dst_i32, zmm_src1_u8, zmm_src2_i8` (`EVEX.512.66.0F38.W0 50 /r`, `AVX-512VNNI`):
    /// multiplies 64 unsigned `u8` lanes by 64 signed `i8` lanes and horizontally accumulates groups of 4 into `16 x i32`!
    pub fn evex_vpdpbusd_rr(&mut self, dst: Zmm, src1_u8: Zmm, src2_i8: Zmm) {
        self.emit_evex512_rr(
            EVEX_REQ_VNNI,
            0x02,
            false,
            0x01,
            0x50,
            dst,
            Some(src1_u8),
            src2_i8,
            Opmask::K0,
            false,
        );
    }

    /// Masked `vpdpbusd zmm_dst {k}{z}, zmm_src1_u8, zmm_src2_i8` (`AVX-512VNNI`).
    pub fn evex_vpdpbusd_masked(
        &mut self,
        dst: Zmm,
        mask: Opmask,
        zeroing: bool,
        src1_u8: Zmm,
        src2_i8: Zmm,
    ) {
        self.emit_evex512_rr(
            EVEX_REQ_VNNI,
            0x02,
            false,
            0x01,
            0x50,
            dst,
            Some(src1_u8),
            src2_i8,
            mask,
            zeroing,
        );
    }

    /// `vpopcntd zmm_dst, zmm_src` (`EVEX.512.66.0F38.W0 55 /r`, `AVX-512VPOPCNTDQ`).
    pub fn evex_vpopcntd_rr(&mut self, dst: Zmm, src: Zmm) {
        self.emit_evex512_rr(
            EVEX_REQ_VPOPCNTDQ,
            0x02,
            false,
            0x01,
            0x55,
            dst,
            None,
            src,
            Opmask::K0,
            false,
        );
    }

    /// `vpopcntq zmm_dst, zmm_src` (`EVEX.512.66.0F38.W1 55 /r`, `AVX-512VPOPCNTDQ`).
    pub fn evex_vpopcntq_rr(&mut self, dst: Zmm, src: Zmm) {
        self.emit_evex512_rr(
            EVEX_REQ_VPOPCNTDQ,
            0x02,
            true,
            0x01,
            0x55,
            dst,
            None,
            src,
            Opmask::K0,
            false,
        );
    }

    /// `vpermb zmm_dst, zmm_idx, zmm_src` (`EVEX.512.66.0F38.W0 8D /r`, `AVX-512VBMI`):
    /// full 64-byte cross-lane table lookup (`64` x 6-bit indices in `zmm_idx`).
    pub fn evex_vpermb_rr(&mut self, dst: Zmm, idx: Zmm, src: Zmm) {
        self.emit_evex512_rr(
            EVEX_REQ_VBMI,
            0x02,
            false,
            0x01,
            0x8D,
            dst,
            Some(idx),
            src,
            Opmask::K0,
            false,
        );
    }

    // ==================== Relocation & CPUID-Guarded W^X Sealing ====================

    /// Validates that `caps` satisfies every `EVEX` sub-feature emitted into this buffer.
    pub fn check_evex_support_against(&self, caps: EvexCapabilities) -> Result<(), JitError> {
        let req = self.evex_required_mask;
        if req == 0 {
            return Ok(());
        }
        if (req & EVEX_REQ_F) != 0 && !caps.avx512f {
            return Err(JitError::Avx512Unsupported("avx512f"));
        }
        if (req & EVEX_REQ_BW) != 0 && !caps.avx512bw {
            return Err(JitError::Avx512Unsupported("avx512bw"));
        }
        if (req & EVEX_REQ_VNNI) != 0 && !caps.avx512vnni {
            return Err(JitError::Avx512Unsupported("avx512vnni"));
        }
        if (req & EVEX_REQ_VPOPCNTDQ) != 0 && !caps.avx512vpopcntdq {
            return Err(JitError::Avx512Unsupported("avx512vpopcntdq"));
        }
        if (req & EVEX_REQ_VBMI) != 0 && !caps.avx512vbmi {
            return Err(JitError::Avx512Unsupported("avx512vbmi"));
        }
        Ok(())
    }

    /// Resolves all branch labels and aligned constant relocations into a raw `(payload, code_bytes_len)`
    /// vector without `VirtualAlloc` sealing (enabling byte-exact ISA verification on any host CPU).
    pub fn encode_unsealed(mut self) -> Result<(Vec<u8>, usize), JitError> {
        let code_bytes_len = self.code.len();
        if code_bytes_len == 0 {
            return Err(JitError::EmptyCodeBuffer);
        }

        for fix in &self.branch_fixups {
            let target = self.labels[fix.label_id].ok_or(JitError::UnboundLabel(fix.label_id))?;
            let next_ip = fix.disp32_offset + 4;
            let rel = (target as isize) - (next_ip as isize);
            let rel32 = i32::try_from(rel).map_err(|_| JitError::RelocationOverflow)?;
            self.code[fix.disp32_offset..fix.disp32_offset + 4]
                .copy_from_slice(&rel32.to_le_bytes());
        }

        let mut const512_base = 0usize;
        if !self.consts512.is_empty() {
            while (self.code.len() & 63) != 0 {
                self.code.push(0xCC);
            }
            const512_base = self.code.len();
            for c in &self.consts512 {
                self.code.extend_from_slice(c);
            }
        }

        let mut const256_base = 0usize;
        if !self.consts256.is_empty() {
            while (self.code.len() & 31) != 0 {
                self.code.push(0xCC);
            }
            const256_base = self.code.len();
            for c in &self.consts256 {
                self.code.extend_from_slice(c);
            }
        }

        for fix in &self.const_fixups {
            let target = if fix.is_512 {
                const512_base + fix.const_idx * 64
            } else {
                const256_base + fix.const_idx * 32
            };
            let next_ip = fix.disp32_offset + 4;
            let rel = (target as isize) - (next_ip as isize);
            let rel32 = i32::try_from(rel).map_err(|_| JitError::RelocationOverflow)?;
            self.code[fix.disp32_offset..fix.disp32_offset + 4]
                .copy_from_slice(&rel32.to_le_bytes());
        }

        Ok((self.code, code_bytes_len))
    }

    /// Checks runtime CPUID guards (including `EVEX` sub-features if emitted), resolves all relocations,
    /// and seals the machine code into a strict `W^X` [`ExecutableBuffer`] (`PAGE_EXECUTE_READ`).
    pub fn finalize(self) -> Result<ExecutableBuffer, JitError> {
        self.check_evex_support_against(EvexCapabilities::detect())?;
        let (payload, code_bytes_len) = self.encode_unsealed()?;
        ExecutableBuffer::seal_from_bytes(&payload, code_bytes_len)
    }
}
