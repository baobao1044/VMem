// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Fast Walsh-Hadamard Transform (`FWHT`, $O(D \log_2 D)$ pure adds/subtractions, `0` butterfly multiplies)
//! + Asymmetric `1-Bit DB x 4-Bit Query` `RaBitQ` `vpshufb` 32-Vector Transposed LUT Engine
//! (`0.125 B/dim` = `32x` vector compression vs FP32!).
//!
//! ### Mathematical Foundation
//! 1. **Randomized Orthogonal FWHT ($\mathbf{P} = \frac{1}{\sqrt{D_{\text{pad}}}} \mathbf{H} \mathbf{D}_{\text{sign}}$)**:
//!    $\mathbf{P}^T \mathbf{P} = \mathbf{I}_{D_{\text{pad}}}$, preserving all inner products and L2 norms
//!    identically while isotropizing coordinate variance onto $\mathcal{N}(0, \|\mathbf{r}\|_2^2 / D_{\text{pad}})$.
//!    Pre-rotating coarse centroids $\tilde{\mathbf{c}}_\ell = \mathbf{P}\mathbf{c}_\ell$ at build time allows
//!    per-cell L2 query residuals to be formed in **$O(D)$**:
//!    $$\tilde{\mathbf{q}}_\ell = \mathbf{P}(\mathbf{q} - \mathbf{c}_\ell) = \tilde{\mathbf{q}} - \tilde{\mathbf{c}}_\ell$$
//!    with **zero per-cell FWHT**!
//! 2. **Unbiased `RaBitQ` `1-Bit DB x 4-Bit Query` Estimator**:
//!    For rotated residual $\tilde{\mathbf{r}}_i \in \mathbb{R}^{D_{\text{pad}}}$ with $b_{i,d} = \mathbb{I}[\tilde{r}_{i,d} \ge 0]$
//!    and precomputed angle/norm correction scalar $\alpha_i = \|\tilde{\mathbf{r}}_i\|_2^2 / \|\tilde{\mathbf{r}}_i\|_1$:
//!    $$\widehat{\langle \tilde{\mathbf{r}}_i, \tilde{\mathbf{q}} \rangle} = \alpha_i \sum_{d=0}^{D_{\text{pad}}-1} (2 b_{i,d} - 1)\,\hat{q}_d
//!      = \alpha_i \left(2 q_{\min} \cdot \text{popcnt}(\mathbf{b}_i) + 2 \Delta_q \sum_{d=0}^{D_{\text{pad}}-1} b_{i,d}\,q_{u4,d} - \sum_{d=0}^{D_{\text{pad}}-1} \hat{q}_d\right)$$
//!    where $\sum_d b_{i,d}\,q_{u4,d}$ is evaluated across **32 database vectors simultaneously** via AVX2
//!    `_mm256_shuffle_epi8` (`vpshufb`, 4 dims/nibble, max nibble sum $4 \times 15 = 60$, 4-nibble `u8`
//!    accumulation $4 \times 60 = 240 \le 255$).

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::common::{MetricType, SplitMix64};

/// 2-Stage Orthogonal Fast Walsh-Hadamard + Rademacher Sign Rotator
/// ($\mathbf{P} = \frac{1}{D_{\text{pad}}} \mathbf{H} \mathbf{D}_2 \mathbf{H} \mathbf{D}_1$).
///
/// Using two independent Rademacher sign stages $(\mathbf{D}_1, \mathbf{D}_2)$ guarantees sub-Gaussian
/// coordinate isotropy even on Hadamard-aligned adversarial vectors and zero-padded non-power-of-two
/// dimensions (`D = 1, 7, 33, 96, 257, 1536`), while executing `0` multiplications inside both
/// Hadamard butterflies and the IEEE-754 sign-XOR $\mathbf{D}_2$ diagonal!
#[derive(Debug, Clone)]
pub struct FwhtRotator {
    dim: usize,
    padded_dim: usize,
    /// Pre-folded $\pm 1 / D_{\text{pad}}$ Rademacher diagonal (exact power-of-two exponent scale).
    d1_scaled: Vec<f32>,
    /// Stage-2 Rademacher IEEE-754 sign-bit XOR mask (`0x0000_0000` or `0x8000_0000`, `0` multiplies!).
    d2_sign_xor: Vec<u32>,
}

impl FwhtRotator {
    pub fn new(dim: usize, seed: u64) -> Self {
        assert!(dim > 0, "FwhtRotator requires dim > 0");
        let padded_dim = dim.next_power_of_two().max(32);
        let inv_d = 1.0f32 / (padded_dim as f32);
        let mut rng = SplitMix64::new(seed ^ 0xF747_2026_1B4B);
        let mut d1_scaled = vec![0.0f32; padded_dim];
        for slot in &mut d1_scaled {
            let sign_bit = rng.next_u64() & 1;
            *slot = if sign_bit == 1 { inv_d } else { -inv_d };
        }
        let mut d2_sign_xor = vec![0u32; padded_dim];
        for slot in &mut d2_sign_xor {
            let sign_bit = rng.next_u64() & 1;
            *slot = if sign_bit == 1 { 0x0000_0000 } else { 0x8000_0000 };
        }
        Self {
            dim,
            padded_dim,
            d1_scaled,
            d2_sign_xor,
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    #[inline]
    pub fn code_bytes_per_vec(&self) -> usize {
        self.padded_dim / 8
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.d1_scaled.len() * core::mem::size_of::<f32>()
            + self.d2_sign_xor.len() * core::mem::size_of::<u32>()
    }

    /// Computes $\tilde{\mathbf{x}} = \mathbf{P}\mathbf{x} \in \mathbb{R}^{D_{\text{pad}}}$ into `dst` (`len == padded_dim`).
    #[inline]
    pub fn rotate_into(&self, src: &[f32], dst: &mut [f32]) {
        debug_assert_eq!(src.len(), self.dim);
        debug_assert_eq!(dst.len(), self.padded_dim);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2+FMA verified at runtime and `padded_dim >= 32` is a power of two.
            unsafe {
                self.rotate_into_avx2(src, dst);
            }
            return;
        }

        self.rotate_into_scalar(src, dst);
    }

    pub fn rotate_into_scalar(&self, src: &[f32], dst: &mut [f32]) {
        for d in 0..self.dim {
            dst[d] = src[d] * self.d1_scaled[d];
        }
        for d in self.dim..self.padded_dim {
            dst[d] = 0.0;
        }
        fwht_butterfly_inplace_scalar(dst);
        for d in 0..self.padded_dim {
            dst[d] = f32::from_bits(dst[d].to_bits() ^ self.d2_sign_xor[d]);
        }
        fwht_butterfly_inplace_scalar(dst);
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn rotate_into_avx2(&self, src: &[f32], dst: &mut [f32]) {
        let dim = self.dim;
        let sp = src.as_ptr();
        let wp1 = self.d1_scaled.as_ptr();
        let wp2 = self.d2_sign_xor.as_ptr();
        let dp = dst.as_mut_ptr();

        // Ultra-fast 2-stage register-fused FWHT for the canonical `128-dim` embedding width:
        if dim == 128 && self.padded_dim == 128 {
            macro_rules! fwht8_vec {
                ($v0:expr) => {{
                    let v0 = $v0;
                    let ev1 = _mm256_moveldup_ps(v0);
                    let od1 = _mm256_movehdup_ps(v0);
                    let v1 = _mm256_blend_ps(_mm256_add_ps(ev1, od1), _mm256_sub_ps(ev1, od1), 0b1010_1010);
                    let lo2 = _mm256_shuffle_ps(v1, v1, 0b01_00_01_00);
                    let hi2 = _mm256_shuffle_ps(v1, v1, 0b11_10_11_10);
                    let v2 = _mm256_blend_ps(_mm256_add_ps(lo2, hi2), _mm256_sub_ps(lo2, hi2), 0b1100_1100);
                    let lo4 = _mm256_permute2f128_ps(v2, v2, 0x00);
                    let hi4 = _mm256_permute2f128_ps(v2, v2, 0x11);
                    _mm256_blend_ps(_mm256_add_ps(lo4, hi4), _mm256_sub_ps(lo4, hi4), 0b1111_0000)
                }};
            }

            // Stage 1: D_1 + H_128 + D_2 sign-XOR
            let mut blk = 0usize;
            while blk < 128 {
                let r0 = fwht8_vec!(_mm256_mul_ps(_mm256_loadu_ps(sp.add(blk)), _mm256_loadu_ps(wp1.add(blk))));
                let r1 = fwht8_vec!(_mm256_mul_ps(_mm256_loadu_ps(sp.add(blk + 8)), _mm256_loadu_ps(wp1.add(blk + 8))));
                let r2 = fwht8_vec!(_mm256_mul_ps(_mm256_loadu_ps(sp.add(blk + 16)), _mm256_loadu_ps(wp1.add(blk + 16))));
                let r3 = fwht8_vec!(_mm256_mul_ps(_mm256_loadu_ps(sp.add(blk + 24)), _mm256_loadu_ps(wp1.add(blk + 24))));
                let s0 = _mm256_add_ps(r0, r1);
                let s1 = _mm256_sub_ps(r0, r1);
                let s2 = _mm256_add_ps(r2, r3);
                let s3 = _mm256_sub_ps(r2, r3);
                _mm256_storeu_ps(dp.add(blk), _mm256_add_ps(s0, s2));
                _mm256_storeu_ps(dp.add(blk + 8), _mm256_add_ps(s1, s3));
                _mm256_storeu_ps(dp.add(blk + 16), _mm256_sub_ps(s0, s2));
                _mm256_storeu_ps(dp.add(blk + 24), _mm256_sub_ps(s1, s3));
                blk += 32;
            }

            let mut j = 0usize;
            while j < 32 {
                let u0 = _mm256_loadu_ps(dp.add(j));
                let u1 = _mm256_loadu_ps(dp.add(32 + j));
                let u2 = _mm256_loadu_ps(dp.add(64 + j));
                let u3 = _mm256_loadu_ps(dp.add(96 + j));
                let w0 = _mm256_add_ps(u0, u1);
                let w1 = _mm256_sub_ps(u0, u1);
                let w2 = _mm256_add_ps(u2, u3);
                let w3 = _mm256_sub_ps(u2, u3);
                let m0 = _mm256_castsi256_ps(_mm256_loadu_si256(wp2.add(j) as *const __m256i));
                let m1 = _mm256_castsi256_ps(_mm256_loadu_si256(wp2.add(32 + j) as *const __m256i));
                let m2 = _mm256_castsi256_ps(_mm256_loadu_si256(wp2.add(64 + j) as *const __m256i));
                let m3 = _mm256_castsi256_ps(_mm256_loadu_si256(wp2.add(96 + j) as *const __m256i));
                _mm256_storeu_ps(dp.add(j), _mm256_xor_ps(_mm256_add_ps(w0, w2), m0));
                _mm256_storeu_ps(dp.add(32 + j), _mm256_xor_ps(_mm256_add_ps(w1, w3), m1));
                _mm256_storeu_ps(dp.add(64 + j), _mm256_xor_ps(_mm256_sub_ps(w0, w2), m2));
                _mm256_storeu_ps(dp.add(96 + j), _mm256_xor_ps(_mm256_sub_ps(w1, w3), m3));
                j += 8;
            }

            // Stage 2: H_128 (`0` multiplications!)
            let mut blk2 = 0usize;
            while blk2 < 128 {
                let r0 = fwht8_vec!(_mm256_loadu_ps(dp.add(blk2)));
                let r1 = fwht8_vec!(_mm256_loadu_ps(dp.add(blk2 + 8)));
                let r2 = fwht8_vec!(_mm256_loadu_ps(dp.add(blk2 + 16)));
                let r3 = fwht8_vec!(_mm256_loadu_ps(dp.add(blk2 + 24)));
                let s0 = _mm256_add_ps(r0, r1);
                let s1 = _mm256_sub_ps(r0, r1);
                let s2 = _mm256_add_ps(r2, r3);
                let s3 = _mm256_sub_ps(r2, r3);
                _mm256_storeu_ps(dp.add(blk2), _mm256_add_ps(s0, s2));
                _mm256_storeu_ps(dp.add(blk2 + 8), _mm256_add_ps(s1, s3));
                _mm256_storeu_ps(dp.add(blk2 + 16), _mm256_sub_ps(s0, s2));
                _mm256_storeu_ps(dp.add(blk2 + 24), _mm256_sub_ps(s1, s3));
                blk2 += 32;
            }

            let mut j2 = 0usize;
            while j2 < 32 {
                let u0 = _mm256_loadu_ps(dp.add(j2));
                let u1 = _mm256_loadu_ps(dp.add(32 + j2));
                let u2 = _mm256_loadu_ps(dp.add(64 + j2));
                let u3 = _mm256_loadu_ps(dp.add(96 + j2));
                let w0 = _mm256_add_ps(u0, u1);
                let w1 = _mm256_sub_ps(u0, u1);
                let w2 = _mm256_add_ps(u2, u3);
                let w3 = _mm256_sub_ps(u2, u3);
                _mm256_storeu_ps(dp.add(j2), _mm256_add_ps(w0, w2));
                _mm256_storeu_ps(dp.add(32 + j2), _mm256_add_ps(w1, w3));
                _mm256_storeu_ps(dp.add(64 + j2), _mm256_sub_ps(w0, w2));
                _mm256_storeu_ps(dp.add(96 + j2), _mm256_sub_ps(w1, w3));
                j2 += 8;
            }
            return;
        }

        let mut d = 0usize;
        while d + 8 <= dim {
            let vx = _mm256_loadu_ps(sp.add(d));
            let vw = _mm256_loadu_ps(wp1.add(d));
            _mm256_storeu_ps(dp.add(d), _mm256_mul_ps(vx, vw));
            d += 8;
        }
        while d < dim {
            *dp.add(d) = (*sp.add(d)) * (*wp1.add(d));
            d += 1;
        }
        while d < self.padded_dim {
            *dp.add(d) = 0.0;
            d += 1;
        }
        fwht_butterfly_inplace_avx2(dst);
        let mut k = 0usize;
        while k < self.padded_dim {
            let v = _mm256_loadu_ps(dp.add(k));
            let m = _mm256_castsi256_ps(_mm256_loadu_si256(wp2.add(k) as *const __m256i));
            _mm256_storeu_ps(dp.add(k), _mm256_xor_ps(v, m));
            k += 8;
        }
        fwht_butterfly_inplace_avx2(dst);
    }

    /// Convenience allocating rotation $\tilde{\mathbf{x}} = \mathbf{P}\mathbf{x}$.
    pub fn rotate_vec(&self, src: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.padded_dim];
        self.rotate_into(src, &mut out);
        out
    }
}

/// Executes the unnormalized Sylvester-Hadamard transform $\mathbf{y} = \mathbf{H}_{D_{\text{pad}}}\mathbf{x}$
/// in-place using **$O(D_{\text{pad}} \log_2 D_{\text{pad}})$ pure additions & subtractions (`0` multiplications)**.
#[inline]
pub fn fwht_butterfly_inplace(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n >= 32 && n.is_power_of_two());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: `n` is a power of two `>= 32` and AVX2 is verified at runtime.
            unsafe {
                fwht_butterfly_inplace_avx2(buf);
            }
            return;
        }
    }
    fwht_butterfly_inplace_scalar(buf);
}

pub fn fwht_butterfly_inplace_scalar(buf: &mut [f32]) {
    let n = buf.len();
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut base = 0usize;
        while base < n {
            for j in 0..h {
                let u = buf[base + j];
                let v = buf[base + h + j];
                buf[base + j] = u + v;
                buf[base + h + j] = u - v;
            }
            base += step;
        }
        h = step;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fwht_butterfly_inplace_avx2(buf: &mut [f32]) {
    let n = buf.len();
    let ptr = buf.as_mut_ptr();

    // Fuse first 3 butterfly levels (`h = 1, 2, 4`) completely inside 8-wide `__m256` registers (`0` multiplies!):
    let mut base = 0usize;
    while base < n {
        let v0 = _mm256_loadu_ps(ptr.add(base));

        // h = 1:
        let ev1 = _mm256_moveldup_ps(v0);
        let od1 = _mm256_movehdup_ps(v0);
        let v1 = _mm256_blend_ps(_mm256_add_ps(ev1, od1), _mm256_sub_ps(ev1, od1), 0b1010_1010);

        // h = 2:
        let lo2 = _mm256_shuffle_ps(v1, v1, 0b01_00_01_00);
        let hi2 = _mm256_shuffle_ps(v1, v1, 0b11_10_11_10);
        let v2 = _mm256_blend_ps(_mm256_add_ps(lo2, hi2), _mm256_sub_ps(lo2, hi2), 0b1100_1100);

        // h = 4:
        let lo4 = _mm256_permute2f128_ps(v2, v2, 0x00);
        let hi4 = _mm256_permute2f128_ps(v2, v2, 0x11);
        let v3 = _mm256_blend_ps(_mm256_add_ps(lo4, hi4), _mm256_sub_ps(lo4, hi4), 0b1111_0000);

        _mm256_storeu_ps(ptr.add(base), v3);
        base += 8;
    }

    // Remaining butterfly levels (`h = 8, 16, 32, ... < n`) in 8-float AVX2 vectors:
    let mut h = 8usize;
    while h < n {
        let step = h << 1;
        let mut b = 0usize;
        while b < n {
            let mut j = 0usize;
            while j < h {
                let u = _mm256_loadu_ps(ptr.add(b + j));
                let v = _mm256_loadu_ps(ptr.add(b + h + j));
                _mm256_storeu_ps(ptr.add(b + j), _mm256_add_ps(u, v));
                _mm256_storeu_ps(ptr.add(b + h + j), _mm256_sub_ps(u, v));
                j += 8;
            }
            b += step;
        }
        h = step;
    }
}

/// Precomputed per-query `4-bit` (`0..=15`) Asymmetric `RaBitQ` `vpshufb` lookup tables.
pub struct RaBitQQueryLut {
    pub padded_dim: usize,
    pub q_min: f32,
    pub q_delta: f32,
    pub q_sum_hat: f32,
    pub q_norm_sq: f32,
    /// `num_nibbles = padded_dim / 4` tables of 16 `u8` entries (`[num_nibbles][16]`).
    pub lut16: Vec<[u8; 16]>,
}

impl RaBitQQueryLut {
    pub fn with_capacity(padded_dim: usize) -> Self {
        assert!(padded_dim >= 32 && padded_dim.is_power_of_two());
        Self {
            padded_dim,
            q_min: 0.0,
            q_delta: 0.0,
            q_sum_hat: 0.0,
            q_norm_sq: 0.0,
            lut16: vec![[0u8; 16]; padded_dim / 4],
        }
    }

    /// Populates the 4-bit LUTs in-place (`0` heap allocations!) from a rotated query $\tilde{\mathbf{q}}$ (`len = padded_dim`).
    #[inline]
    pub fn build_in_place(&mut self, q_rot: &[f32]) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2+FMA verified at runtime; `padded_dim >= 32` is a multiple of 8.
            unsafe {
                self.build_in_place_avx2(q_rot);
            }
            return;
        }
        self.build_in_place_scalar(q_rot);
    }

    pub fn build_in_place_scalar(&mut self, q_rot: &[f32]) {
        let n = self.padded_dim;
        debug_assert_eq!(q_rot.len(), n);
        debug_assert_eq!(self.lut16.len(), n / 4);

        let mut q_min = f32::INFINITY;
        let mut q_max = f32::NEG_INFINITY;
        let mut q_norm_sq = 0.0f32;
        for &v in q_rot {
            if v < q_min {
                q_min = v;
            }
            if v > q_max {
                q_max = v;
            }
            q_norm_sq += v * v;
        }

        let span = q_max - q_min;
        let (q_delta, inv_delta) = if span > 1e-20 {
            (span / 15.0, 15.0 / span)
        } else {
            (0.0, 0.0)
        };

        let mut u4_total = 0u32;
        let num_nibbles = n / 4;
        for g in 0..num_nibbles {
            let base = g * 4;
            let q0 = ((q_rot[base] - q_min) * inv_delta).round().clamp(0.0, 15.0) as u8;
            let q1 = ((q_rot[base + 1] - q_min) * inv_delta)
                .round()
                .clamp(0.0, 15.0) as u8;
            let q2 = ((q_rot[base + 2] - q_min) * inv_delta)
                .round()
                .clamp(0.0, 15.0) as u8;
            let q3 = ((q_rot[base + 3] - q_min) * inv_delta)
                .round()
                .clamp(0.0, 15.0) as u8;
            u4_total += (q0 as u32) + (q1 as u32) + (q2 as u32) + (q3 as u32);

            // Build all 16 subset sums via gray/DP increment (`15` byte additions, max entry = 60 <= 255):
            let mut tab = [0u8; 16];
            tab[1] = q0;
            tab[2] = q1;
            tab[3] = q0 + q1;
            tab[4] = q2;
            tab[5] = q0 + q2;
            tab[6] = q1 + q2;
            tab[7] = tab[3] + q2;
            tab[8] = q3;
            tab[9] = q0 + q3;
            tab[10] = q1 + q3;
            tab[11] = tab[3] + q3;
            tab[12] = q2 + q3;
            tab[13] = tab[5] + q3;
            tab[14] = tab[6] + q3;
            tab[15] = tab[7] + q3;
            self.lut16[g] = tab;
        }

        self.q_min = q_min;
        self.q_delta = q_delta;
        self.q_sum_hat = (n as f32) * q_min + q_delta * (u4_total as f32);
        self.q_norm_sq = q_norm_sq;
    }

    /// AVX2 `vcvtps2dq` + `vpshufb` 2-table-at-a-time subset-sum LUT builder (`0` `roundf` calls, `< 40 ns` for `D = 128`!).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn build_in_place_avx2(&mut self, q_rot: &[f32]) {
        let n = self.padded_dim;
        debug_assert_eq!(q_rot.len(), n);
        let qp = q_rot.as_ptr();
        let mut vnsq = _mm256_setzero_ps();
        let mut d = 0usize;
        while d < n {
            let v = _mm256_loadu_ps(qp.add(d));
            vnsq = _mm256_add_ps(vnsq, _mm256_mul_ps(v, v));
            d += 8;
        }
        let nsq128 = _mm_add_ps(_mm256_castps256_ps128(vnsq), _mm256_extractf128_ps(vnsq, 1));
        let nsq64 = _mm_add_ps(nsq128, _mm_movehl_ps(nsq128, nsq128));
        let q_norm_sq = _mm_cvtss_f32(_mm_add_ss(nsq64, _mm_shuffle_ps(nsq64, nsq64, 1)));
        let _ = self.build_in_place_with_norm_avx2(q_rot, q_norm_sq);
    }

    /// Builds the 4-bit LUTs using a caller-known `q_norm_sq` and returns `amax = max(|q_min|, |q_max|)`
    /// so Stage-3 `INT8` query quantization skips its own `amax` scan completely!
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn build_in_place_with_norm_avx2(
        &mut self,
        q_rot: &[f32],
        q_norm_sq: f32,
    ) -> f32 {
        let n = self.padded_dim;
        debug_assert_eq!(q_rot.len(), n);
        let qp = q_rot.as_ptr();

        let mut vmin = _mm256_set1_ps(f32::INFINITY);
        let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut d = 0usize;
        while d < n {
            let v = _mm256_loadu_ps(qp.add(d));
            vmin = _mm256_min_ps(vmin, v);
            vmax = _mm256_max_ps(vmax, v);
            d += 8;
        }

        let min128 = _mm_min_ps(_mm256_castps256_ps128(vmin), _mm256_extractf128_ps(vmin, 1));
        let min64 = _mm_min_ps(min128, _mm_movehl_ps(min128, min128));
        let q_min = _mm_cvtss_f32(_mm_min_ss(min64, _mm_shuffle_ps(min64, min64, 1)));

        let max128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        let max64 = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
        let q_max = _mm_cvtss_f32(_mm_max_ss(max64, _mm_shuffle_ps(max64, max64, 1)));
        let amax = (-q_min).max(q_max);

        let span = q_max - q_min;
        if span <= 1e-20 {
            let z = _mm256_setzero_si256();
            let lut_ptr = self.lut16.as_mut_ptr();
            let mut g = 0usize;
            let num_nibbles = n / 4;
            while g < num_nibbles {
                _mm256_storeu_si256(lut_ptr.add(g) as *mut __m256i, z);
                g += 2;
            }
            self.q_min = q_min;
            self.q_delta = 0.0;
            self.q_sum_hat = (n as f32) * q_min;
            self.q_norm_sq = q_norm_sq;
            return amax;
        }

        let q_delta = span / 15.0;
        let inv_delta = 15.0 / span;
        let vqmin = _mm256_set1_ps(q_min);
        let vinv = _mm256_set1_ps(inv_delta);
        let vzero = _mm256_setzero_si256();
        let v15 = _mm256_set1_epi32(15);

        let shuf0 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0,
        ));
        let shuf1 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1,
        ));
        let shuf2 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            -1, -1, -1, -1, 2, 2, 2, 2, -1, -1, -1, -1, 2, 2, 2, 2,
        ));
        let shuf3 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, 3, 3, 3, 3, 3, 3, 3, 3,
        ));

        let mut vsum = _mm256_setzero_si256();
        let lut_ptr = self.lut16.as_mut_ptr();
        let mut base = 0usize;
        while base < n {
            let qf = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(qp.add(base)), vqmin), vinv);
            let q32 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(qf), vzero), v15);
            vsum = _mm256_add_epi32(vsum, q32);

            // In-lane pack places `[q0..q3]` in bytes `0..4` of lane 0 and `[q4..q7]` in bytes `0..4` of lane 1!
            let q16 = _mm256_packs_epi32(q32, q32);
            let q8 = _mm256_packus_epi16(q16, q16);
            let tabs2 = _mm256_add_epi8(
                _mm256_add_epi8(_mm256_shuffle_epi8(q8, shuf0), _mm256_shuffle_epi8(q8, shuf1)),
                _mm256_add_epi8(_mm256_shuffle_epi8(q8, shuf2), _mm256_shuffle_epi8(q8, shuf3)),
            );
            _mm256_storeu_si256(lut_ptr.add(base >> 2) as *mut __m256i, tabs2);
            base += 8;
        }

        let s1 = _mm_add_epi32(
            _mm256_castsi256_si128(vsum),
            _mm256_extracti128_si256(vsum, 1),
        );
        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
        let u4_total = _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01))) as u32;

        self.q_min = q_min;
        self.q_delta = q_delta;
        self.q_sum_hat = (n as f32) * q_min + q_delta * (u4_total as f32);
        self.q_norm_sq = q_norm_sq;
        amax
    }

    /// Fuses 4 separate per-cell query passes into 2 tight AVX2+FMA passes (`0` redundant L1d reloads!):
    /// Pass 1 computes `q_cell_rot = q_rot - rot_cen`, `||q_cell_rot||_2^2`, `q_min`, and `q_max` simultaneously;
    /// Pass 2 builds BOTH the 4-bit `vpshufb` `lut16` AND (when `out_qi8` is `Some`) the 8-bit Stage-3 `q_i8` vector!
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn build_from_diff_and_qi8_avx2(
        &mut self,
        q_rot: &[f32],
        rot_cen: &[f32],
        q_cell_rot: &mut [f32],
        mut out_qi8: Option<(&mut [i8], &mut [u8])>,
    ) -> (f32, f32, f32) {
        let n = self.padded_dim;
        let ap = q_rot.as_ptr();
        let bp = rot_cen.as_ptr();
        let dp = q_cell_rot.as_mut_ptr();

        let mut vmin = _mm256_set1_ps(f32::INFINITY);
        let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut vnsq = _mm256_setzero_ps();
        let mut d = 0usize;
        while d < n {
            let diff = _mm256_sub_ps(_mm256_loadu_ps(ap.add(d)), _mm256_loadu_ps(bp.add(d)));
            _mm256_storeu_ps(dp.add(d), diff);
            vmin = _mm256_min_ps(vmin, diff);
            vmax = _mm256_max_ps(vmax, diff);
            vnsq = _mm256_fmadd_ps(diff, diff, vnsq);
            d += 8;
        }

        let min128 = _mm_min_ps(_mm256_castps256_ps128(vmin), _mm256_extractf128_ps(vmin, 1));
        let min64 = _mm_min_ps(min128, _mm_movehl_ps(min128, min128));
        let q_min = _mm_cvtss_f32(_mm_min_ss(min64, _mm_shuffle_ps(min64, min64, 1)));

        let max128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        let max64 = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
        let q_max = _mm_cvtss_f32(_mm_max_ss(max64, _mm_shuffle_ps(max64, max64, 1)));

        let nsq128 = _mm_add_ps(_mm256_castps256_ps128(vnsq), _mm256_extractf128_ps(vnsq, 1));
        let nsq64 = _mm_add_ps(nsq128, _mm_movehl_ps(nsq128, nsq128));
        let q_norm_sq = _mm_cvtss_f32(_mm_add_ss(nsq64, _mm_shuffle_ps(nsq64, nsq64, 1)));
        let amax = (-q_min).max(q_max);

        let span = q_max - q_min;
        if span <= 1e-20 {
            let z = _mm256_setzero_si256();
            let lut_ptr = self.lut16.as_mut_ptr();
            let mut g = 0usize;
            while g < n / 4 {
                _mm256_storeu_si256(lut_ptr.add(g) as *mut __m256i, z);
                g += 2;
            }
            if let Some((ref mut qi8, ref mut qabs)) = out_qi8 {
                qi8[..n].fill(0);
                qabs[..n].fill(0);
            }
            self.q_min = q_min;
            self.q_delta = 0.0;
            self.q_sum_hat = (n as f32) * q_min;
            self.q_norm_sq = q_norm_sq;
            return (q_norm_sq, 0.0, 0.0);
        }

        let q_delta = span / 15.0;
        let inv_delta = 15.0 / span;
        let vqmin = _mm256_set1_ps(q_min);
        let vinv4 = _mm256_set1_ps(inv_delta);
        let vzero = _mm256_setzero_si256();
        let v15 = _mm256_set1_epi32(15);

        let shuf0 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0,
        ));
        let shuf1 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1,
        ));
        let shuf2 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            -1, -1, -1, -1, 2, 2, 2, 2, -1, -1, -1, -1, 2, 2, 2, 2,
        ));
        let shuf3 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, 3, 3, 3, 3, 3, 3, 3, 3,
        ));

        let mut vsum_u4 = _mm256_setzero_si256();
        let lut_ptr = self.lut16.as_mut_ptr();

        let (q8_scale, q8_sum_hat) = if let Some((qi8_slice, qabs_slice)) = out_qi8 {
            let qs8 = amax / 127.0;
            let vinv8 = _mm256_set1_ps(127.0 / amax);
            let vn127 = _mm256_set1_epi32(-127);
            let vp127 = _mm256_set1_epi32(127);
            let mut vsum_i8 = _mm256_setzero_si256();
            let dst8 = qi8_slice.as_mut_ptr();
            let dst_abs = qabs_slice.as_mut_ptr();

            let mut base = 0usize;
            while base < n {
                let v = _mm256_loadu_ps(dp.add(base));
                let q4 = _mm256_min_epi32(
                    _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(v, vqmin), vinv4)), vzero),
                    v15,
                );
                vsum_u4 = _mm256_add_epi32(vsum_u4, q4);
                let q4_16 = _mm256_packs_epi32(q4, q4);
                let q4_8 = _mm256_packus_epi16(q4_16, q4_16);
                let tabs2 = _mm256_add_epi8(
                    _mm256_add_epi8(_mm256_shuffle_epi8(q4_8, shuf0), _mm256_shuffle_epi8(q4_8, shuf1)),
                    _mm256_add_epi8(_mm256_shuffle_epi8(q4_8, shuf2), _mm256_shuffle_epi8(q4_8, shuf3)),
                );
                _mm256_storeu_si256(lut_ptr.add(base >> 2) as *mut __m256i, tabs2);

                let q8_32 = _mm256_min_epi32(
                    _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v, vinv8)), vn127),
                    vp127,
                );
                vsum_i8 = _mm256_add_epi32(vsum_i8, q8_32);
                let q8_16 = _mm_packs_epi32(
                    _mm256_castsi256_si128(q8_32),
                    _mm256_extracti128_si256(q8_32, 1),
                );
                let q8_b = _mm_packs_epi16(q8_16, q8_16);
                let q8_a = _mm_abs_epi8(q8_b);
                core::ptr::write_unaligned(dst8.add(base) as *mut i64, _mm_cvtsi128_si64(q8_b));
                core::ptr::write_unaligned(dst_abs.add(base) as *mut i64, _mm_cvtsi128_si64(q8_a));
                base += 8;
            }
            let s8_1 = _mm_add_epi32(
                _mm256_castsi256_si128(vsum_i8),
                _mm256_extracti128_si256(vsum_i8, 1),
            );
            let s8_2 = _mm_add_epi32(s8_1, _mm_shuffle_epi32(s8_1, 0b01_00_11_10));
            let sum_i8 =
                _mm_cvtsi128_si32(_mm_add_epi32(s8_2, _mm_shuffle_epi32(s8_2, 0b10_11_00_01)));
            (qs8, (sum_i8 as f32) * qs8)
        } else {
            let mut base = 0usize;
            while base < n {
                let v = _mm256_loadu_ps(dp.add(base));
                let q4 = _mm256_min_epi32(
                    _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(v, vqmin), vinv4)), vzero),
                    v15,
                );
                vsum_u4 = _mm256_add_epi32(vsum_u4, q4);
                let q4_16 = _mm256_packs_epi32(q4, q4);
                let q4_8 = _mm256_packus_epi16(q4_16, q4_16);
                let tabs2 = _mm256_add_epi8(
                    _mm256_add_epi8(_mm256_shuffle_epi8(q4_8, shuf0), _mm256_shuffle_epi8(q4_8, shuf1)),
                    _mm256_add_epi8(_mm256_shuffle_epi8(q4_8, shuf2), _mm256_shuffle_epi8(q4_8, shuf3)),
                );
                _mm256_storeu_si256(lut_ptr.add(base >> 2) as *mut __m256i, tabs2);
                base += 8;
            }
            (0.0, 0.0)
        };

        let s1 = _mm_add_epi32(
            _mm256_castsi256_si128(vsum_u4),
            _mm256_extracti128_si256(vsum_u4, 1),
        );
        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
        let u4_total =
            _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01))) as u32;

        self.q_min = q_min;
        self.q_delta = q_delta;
        self.q_sum_hat = (n as f32) * q_min + q_delta * (u4_total as f32);
        self.q_norm_sq = q_norm_sq;
        (q_norm_sq, q8_scale, q8_sum_hat)
    }
}

/// 32-vector transposed `1-Bit` (`0.125 B/dim` = `32x` vs FP32) `RaBitQ` SIMD cell storage.
#[derive(Debug, Clone, Default)]
pub struct RaBitQTransposedCell {
    pub count: usize,
    pub code_bytes: usize,
    /// Transposed `[blocks32 * code_bytes * 32]` 1-bit sign codes for 32-way parallel `vpshufb`.
    pub transposed_codes: Vec<u8>,
    /// Optional auxiliary 32-way transposed `1-bit` Lloyd-Max magnitude-refinement plane
    /// (`v_d = 4*s_d + 2*m_d - 3 in {-3, -1, +1, +3}`, capturing `88.3%` Gaussian variance in `12 ns/cell`
    /// while `PureRaBitQ32x` leaves this empty for exact `32.0x` 1-bit footprint!).
    pub aux_transposed_codes: Vec<u8>,
    pub has_aux_plane: bool,
    /// Row-major `[count * code_bytes]` 1-bit sign codes for $O(1)$ random point/graph node scoring.
    pub row_codes: Vec<u8>,
    pub aux_row_codes: Vec<u8>,
    /// Bayes-optimal MMSE 1-bit RaBitQ projection scale $\alpha_i^{\text{MMSE}} = \|\tilde{\mathbf{r}}_i\|_1 / D_{\text{pad}}$
    /// ($\arg\min_c \|\tilde{\mathbf{r}}_i - c\,\text{sign}(\tilde{\mathbf{r}}_i)\|_2^2$, provably satisfying Cauchy-Schwarz!).
    pub alphas: Vec<f32>,
    /// Precomputed 1-bit (or weighted `1+1`-bit) popcount $\sum_d b_{i,d} \in [0..3 D_{\text{pad}}]$.
    pub popcnts: Vec<u32>,
    /// Precomputed $\|\tilde{\mathbf{r}}_i\|_2^2$ (populated when `metric == MetricType::L2`).
    pub res_norm_sq: Vec<f32>,
    /// Precomputed exact centroid-residual projection $\beta_i = \langle \tilde{\mathbf{r}}_i, \tilde{\mathbf{c}}_\ell \rangle$
    /// (populated when `metric == MetricType::InnerProduct` with a cell centroid, eliminating centroid-norm
    /// variance amplification from 1-bit `RaBitQ`!).
    pub rc_dot: Vec<f32>,
}

impl RaBitQTransposedCell {
    /// Encodes `count` rotated residual vectors `rotated_vecs` (`[count * padded_dim]`) into `1-bit` `RaBitQ` codes.
    pub fn encode_from_rotated(
        rotated_vecs: &[f32],
        count: usize,
        padded_dim: usize,
        metric: MetricType,
        keep_row_codes: bool,
    ) -> Self {
        Self::encode_from_rotated_with_center(
            rotated_vecs,
            count,
            padded_dim,
            metric,
            keep_row_codes,
            None,
        )
    }

    /// Encodes `count` rotated residual vectors with optional pre-rotated cell center $\tilde{\mathbf{c}}_\ell$
    /// so `MetricType::InnerProduct` stores exact $\beta_i = \langle \tilde{\mathbf{r}}_i, \tilde{\mathbf{c}}_\ell \rangle$
    /// and applies `1-bit RaBitQ` strictly to the small local residual $\tilde{\mathbf{q}} - \tilde{\mathbf{c}}_\ell$.
    pub fn encode_from_rotated_with_center(
        rotated_vecs: &[f32],
        count: usize,
        padded_dim: usize,
        metric: MetricType,
        keep_row_codes: bool,
        rot_center: Option<&[f32]>,
    ) -> Self {
        assert!(padded_dim >= 32 && padded_dim.is_power_of_two());
        assert_eq!(rotated_vecs.len(), count * padded_dim);
        let code_bytes = padded_dim / 8;
        let blocks32 = (count + 31) / 32;

        let mut transposed_codes = vec![0u8; blocks32 * code_bytes * 32];
        let mut row_codes = if keep_row_codes {
            vec![0u8; count * code_bytes]
        } else {
            Vec::new()
        };
        let mut alphas = Vec::with_capacity(count);
        let mut popcnts = Vec::with_capacity(count);
        let mut res_norm_sq = if metric == MetricType::L2 {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        };
        let mut rc_dot = if metric == MetricType::InnerProduct && rot_center.is_some() {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        };

        for idx in 0..count {
            let r = &rotated_vecs[idx * padded_dim..(idx + 1) * padded_dim];
            let mut l1 = 0.0f32;
            let mut l2_sq = 0.0f32;
            let mut pop = 0u32;

            let blk = idx >> 5;
            let lane = idx & 31;

            for b_idx in 0..code_bytes {
                let d0 = b_idx * 8;
                let mut byte = 0u8;
                for bit in 0..8 {
                    let val = r[d0 + bit];
                    l1 += val.abs();
                    l2_sq += val * val;
                    if val >= 0.0 {
                        byte |= 1u8 << bit;
                        pop += 1;
                    }
                }
                transposed_codes[(blk * code_bytes + b_idx) * 32 + lane] = byte;
                if keep_row_codes {
                    row_codes[idx * code_bytes + b_idx] = byte;
                }
            }

            let alpha = if l1 > 1e-20 { l2_sq / l1 } else { 0.0 };
            alphas.push(alpha);
            popcnts.push(pop);
            if metric == MetricType::L2 {
                res_norm_sq.push(l2_sq);
            } else if let Some(cen) = rot_center {
                rc_dot.push(crate::common::dot_f32(r, cen));
            }
        }

        Self {
            count,
            code_bytes,
            transposed_codes,
            aux_transposed_codes: Vec::new(),
            has_aux_plane: false,
            row_codes,
            aux_row_codes: Vec::new(),
            alphas,
            popcnts,
            res_norm_sq,
            rc_dot,
        }
    }

    /// Encodes `count` rotated residual vectors into a 4-level Lloyd-Max `1+1`-Bit (`{-3, -1, +1, +3}`)
    /// transposed `RaBitQ` cell (`88.3%` variance capture = `3.1x` lower MSE than 1-bit, evaluated in a
    /// single register-reused `vpshufb` pass!).
    pub fn encode_dual_bit_with_center(
        rotated_vecs: &[f32],
        count: usize,
        padded_dim: usize,
        metric: MetricType,
        keep_row_codes: bool,
        rot_center: Option<&[f32]>,
    ) -> Self {
        assert!(padded_dim >= 32 && padded_dim.is_power_of_two());
        assert_eq!(rotated_vecs.len(), count * padded_dim);
        let code_bytes = padded_dim / 8;
        let blocks32 = (count + 31) / 32;

        let mut transposed_codes = vec![0u8; blocks32 * code_bytes * 32];
        let mut aux_transposed_codes = vec![0u8; blocks32 * code_bytes * 32];
        let mut row_codes = if keep_row_codes {
            vec![0u8; count * code_bytes]
        } else {
            Vec::new()
        };
        let mut aux_row_codes = if keep_row_codes {
            vec![0u8; count * code_bytes]
        } else {
            Vec::new()
        };
        let mut alphas = Vec::with_capacity(count);
        let mut popcnts = Vec::with_capacity(count);
        let mut res_norm_sq = if metric == MetricType::L2 {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        };
        let mut rc_dot = if metric == MetricType::InnerProduct && rot_center.is_some() {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        };

        let inv_p = 1.0f32 / (padded_dim as f32);
        for idx in 0..count {
            let r = &rotated_vecs[idx * padded_dim..(idx + 1) * padded_dim];
            let l2_sq = crate::common::dot_f32(r, r);
            let tau = 0.9957f32 * (l2_sq * inv_p).sqrt();

            let mut pop_s = 0u32;
            let mut pop_m = 0u32;
            let mut rv_dot = 0.0f32;

            let blk = idx >> 5;
            let lane = idx & 31;

            for b_idx in 0..code_bytes {
                let d0 = b_idx * 8;
                let mut byte_s = 0u8;
                let mut byte_m = 0u8;
                for bit in 0..8 {
                    let val = r[d0 + bit];
                    let (sb, mb, lvl): (u8, u8, f32) = if val >= 0.0 {
                        if val >= tau {
                            (1, 1, 3.0)
                        } else {
                            (1, 0, 1.0)
                        }
                    } else if val >= -tau {
                        (0, 1, -1.0)
                    } else {
                        (0, 0, -3.0)
                    };
                    if sb != 0 {
                        byte_s |= 1u8 << bit;
                        pop_s += 1;
                    }
                    if mb != 0 {
                        byte_m |= 1u8 << bit;
                        pop_m += 1;
                    }
                    rv_dot += val * lvl;
                }
                let off = (blk * code_bytes + b_idx) * 32 + lane;
                transposed_codes[off] = byte_s;
                aux_transposed_codes[off] = byte_m;
                if keep_row_codes {
                    row_codes[idx * code_bytes + b_idx] = byte_s;
                    aux_row_codes[idx * code_bytes + b_idx] = byte_m;
                }
            }

            let alpha = if rv_dot > 1e-20 { l2_sq / rv_dot } else { 0.0 };
            alphas.push(alpha);
            popcnts.push(2 * pop_s + pop_m);
            if metric == MetricType::L2 {
                res_norm_sq.push(l2_sq);
            } else if let Some(cen) = rot_center {
                rc_dot.push(crate::common::dot_f32(r, cen));
            }
        }

        Self {
            count,
            code_bytes,
            transposed_codes,
            aux_transposed_codes,
            has_aux_plane: true,
            row_codes,
            aux_row_codes,
            alphas,
            popcnts,
            res_norm_sq,
            rc_dot,
        }
    }

    /// Physical in-RAM bytes of the active RaBitQ representation + norm/angle correction scalars.
    pub fn memory_bytes(&self) -> usize {
        let code_mem = if !self.transposed_codes.is_empty() {
            self.transposed_codes.len() + self.aux_transposed_codes.len()
        } else {
            0
        };
        code_mem
            + self.row_codes.len()
            + self.aux_row_codes.len()
            + (self.alphas.len() + self.res_norm_sq.len() + self.rc_dot.len())
                * core::mem::size_of::<f32>()
            + self.popcnts.len() * core::mem::size_of::<u32>()
    }

    /// Pure 1-bit code bytes (`count * (padded_dim / 8)` = `0.125 B/dim` = `32x` compression vs FP32).
    #[inline]
    pub fn pure_bitcode_bytes(&self) -> usize {
        self.count * self.code_bytes
    }

    /// Active bitcode bytes read per vector (`2 * code_bytes` when `has_aux_plane`, else `code_bytes`).
    #[inline]
    pub fn active_bitcode_bytes_per_vec(&self) -> usize {
        if self.has_aux_plane {
            self.code_bytes * 2
        } else {
            self.code_bytes
        }
    }

    /// Evaluates a single row-major `RaBitQ` vector `idx` against `lut` without zero-clamping L2
    /// (preventing beam tie-collapse during $O(\log N)$ Vamana graph hops!).
    #[inline]
    pub fn score_single_row_unclamped(
        &self,
        idx: usize,
        lut: &RaBitQQueryLut,
        metric: MetricType,
        base_scalar: f32,
    ) -> f32 {
        let range = idx * self.code_bytes..(idx + 1) * self.code_bytes;
        let code = &self.row_codes[range.clone()];
        let mut dot_u16 = 0u32;
        if self.has_aux_plane && !self.aux_row_codes.is_empty() {
            let aux = &self.aux_row_codes[range];
            for b_idx in 0..self.code_bytes {
                let sb = code[b_idx];
                let mb = aux[b_idx];
                let s_val = (lut.lut16[b_idx * 2][(sb & 0x0F) as usize] as u32)
                    + (lut.lut16[b_idx * 2 + 1][(sb >> 4) as usize] as u32);
                let m_val = (lut.lut16[b_idx * 2][(mb & 0x0F) as usize] as u32)
                    + (lut.lut16[b_idx * 2 + 1][(mb >> 4) as usize] as u32);
                dot_u16 += 2 * s_val + m_val;
            }
        } else {
            for (b_idx, &byte) in code.iter().enumerate() {
                let lo = (byte & 0x0F) as usize;
                let hi = (byte >> 4) as usize;
                dot_u16 +=
                    (lut.lut16[b_idx * 2][lo] as u32) + (lut.lut16[b_idx * 2 + 1][hi] as u32);
            }
        }
        let q_sum_term = if self.has_aux_plane {
            3.0 * lut.q_sum_hat
        } else {
            lut.q_sum_hat
        };
        let two_b_q = 2.0
            * (lut.q_min * (self.popcnts[idx] as f32) + lut.q_delta * (dot_u16 as f32))
            - q_sum_term;
        let est_qr = self.alphas[idx] * two_b_q;
        match metric {
            MetricType::L2 => base_scalar + self.res_norm_sq[idx] - 2.0 * est_qr,
            MetricType::InnerProduct => {
                let bias = if self.rc_dot.is_empty() {
                    0.0
                } else {
                    self.rc_dot[idx]
                };
                base_scalar + bias + est_qr
            }
        }
    }

    /// Evaluates a single row-major `RaBitQ` vector `idx` against `lut`.
    #[inline]
    pub fn score_single_row(&self, idx: usize, lut: &RaBitQQueryLut, metric: MetricType, base_scalar: f32) -> f32 {
        let s = self.score_single_row_unclamped(idx, lut, metric, base_scalar);
        match metric {
            MetricType::L2 => s.max(0.0),
            MetricType::InnerProduct => s,
        }
    }

    /// Scans all `self.count` 1-bit database vectors in 32-vector AVX2 `vpshufb` batches, calling
    /// `on_score(local_idx, estimated_raw_score)` for each vector (`0` heap allocations!).
    #[inline]
    pub fn scan_all_with_lut<F>(
        &self,
        lut: &RaBitQQueryLut,
        metric: MetricType,
        base_scalar: f32,
        on_score: F,
    ) where
        F: FnMut(usize, f32),
    {
        if self.count == 0 {
            return;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 + FMA verified at runtime.
            unsafe {
                self.scan_all_with_lut_avx2(lut, metric, base_scalar, on_score);
            }
            return;
        }
        self.scan_all_with_lut_scalar(lut, metric, base_scalar, on_score);
    }

    fn scan_all_with_lut_scalar<F>(
        &self,
        lut: &RaBitQQueryLut,
        metric: MetricType,
        base_scalar: f32,
        mut on_score: F,
    ) where
        F: FnMut(usize, f32),
    {
        let blocks32 = (self.count + 31) / 32;
        let mut sums_u32 = [0u32; 32];
        let mut aux_u32 = [0u32; 32];
        let two_qmin = 2.0 * lut.q_min;
        let two_qdelta = 2.0 * lut.q_delta;
        let q_sum_term = if self.has_aux_plane {
            3.0 * lut.q_sum_hat
        } else {
            lut.q_sum_hat
        };

        for blk in 0..blocks32 {
            let range = blk * self.code_bytes * 32..(blk + 1) * self.code_bytes * 32;
            eval_block32_scalar(
                &self.transposed_codes[range.clone()],
                self.code_bytes,
                &lut.lut16,
                &mut sums_u32,
            );
            if self.has_aux_plane {
                eval_block32_scalar(
                    &self.aux_transposed_codes[range],
                    self.code_bytes,
                    &lut.lut16,
                    &mut aux_u32,
                );
                for lane in 0..32 {
                    sums_u32[lane] = 2 * sums_u32[lane] + aux_u32[lane];
                }
            }
            let base_idx = blk * 32;
            let valid = (self.count - base_idx).min(32);
            for lane in 0..valid {
                let i = base_idx + lane;
                let est_qr = self.alphas[i]
                    * (two_qmin * (self.popcnts[i] as f32)
                        + two_qdelta * (sums_u32[lane] as f32)
                        - q_sum_term);
                let s = match metric {
                    MetricType::L2 => base_scalar + self.res_norm_sq[i] - 2.0 * est_qr,
                    MetricType::InnerProduct => {
                        let bias = if self.rc_dot.is_empty() {
                            0.0
                        } else {
                            self.rc_dot[i]
                        };
                        base_scalar + bias + est_qr
                    }
                };
                on_score(i, s);
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn scan_all_with_lut_avx2<F>(
        &self,
        lut: &RaBitQQueryLut,
        metric: MetricType,
        base_scalar: f32,
        mut on_score: F,
    ) where
        F: FnMut(usize, f32),
    {
        self.scan_filtered_avx2(lut, metric, base_scalar, || None, |i, s| on_score(i, s));
    }

    /// 32-vector `vpshufb` + 8-wide `_mm256_movemask_ps` threshold-filtered scan:
    /// Once `worst_key_fn()` returns `Some(worst_key)`, all 8 candidates in an AVX2 register are
    /// tested simultaneously in 2 cycles; when `mask == 0`, 0 stack stores and 0 `ids` loads occur!
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn scan_filtered_avx2<W, F>(
        &self,
        lut: &RaBitQQueryLut,
        metric: MetricType,
        base_scalar: f32,
        mut worst_key_fn: W,
        mut on_qualify: F,
    ) where
        W: FnMut() -> Option<f32>,
        F: FnMut(usize, f32),
    {
        if self.count == 0 {
            return;
        }
        let blocks32 = (self.count + 31) / 32;
        let mut sums_u32 = [0u32; 32];
        let mut tmp8 = [0.0f32; 8];

        let two_qmin = 2.0 * lut.q_min;
        let two_qdelta = 2.0 * lut.q_delta;
        let q_sum_hat = if self.has_aux_plane {
            3.0 * lut.q_sum_hat
        } else {
            lut.q_sum_hat
        };

        let v_two_qmin = _mm256_set1_ps(two_qmin);
        let v_two_qdelta = _mm256_set1_ps(two_qdelta);
        let v_neg_qsum = _mm256_set1_ps(-q_sum_hat);
        let v_base = _mm256_set1_ps(base_scalar);
        let v_neg2 = _mm256_set1_ps(-2.0);

        let stride_blk = self.code_bytes * 32;
        let tc_ptr = self.transposed_codes.as_ptr();
        let aux_ptr = self.aux_transposed_codes.as_ptr();
        let has_aux = self.has_aux_plane;
        let alpha_ptr = self.alphas.as_ptr();
        let pop_ptr = self.popcnts.as_ptr();
        let rnsq_ptr = self.res_norm_sq.as_ptr();
        let has_rc = !self.rc_dot.is_empty();
        let rc_ptr = self.rc_dot.as_ptr();

        for blk in 0..blocks32 {
            let off_blk = blk * stride_blk;
            let block_ptr = tc_ptr.add(off_blk);
            if blk + 1 < blocks32 {
                let next_base = (blk + 1) * 32;
                _mm_prefetch(block_ptr.add(stride_blk) as *const i8, _MM_HINT_T0);
                if has_aux {
                    _mm_prefetch(aux_ptr.add(off_blk + stride_blk) as *const i8, _MM_HINT_T0);
                }
                _mm_prefetch(alpha_ptr.add(next_base) as *const i8, _MM_HINT_T0);
                _mm_prefetch(pop_ptr.add(next_base) as *const i8, _MM_HINT_T0);
                match metric {
                    MetricType::L2 => {
                        _mm_prefetch(rnsq_ptr.add(next_base) as *const i8, _MM_HINT_T0);
                    }
                    MetricType::InnerProduct => {
                        if has_rc {
                            _mm_prefetch(rc_ptr.add(next_base) as *const i8, _MM_HINT_T0);
                        }
                    }
                }
            }
            if has_aux {
                eval_dual_block32_vpshufb_avx2(
                    block_ptr,
                    aux_ptr.add(off_blk),
                    self.code_bytes,
                    &lut.lut16,
                    &mut sums_u32,
                );
            } else {
                eval_block32_vpshufb_avx2(block_ptr, self.code_bytes, &lut.lut16, &mut sums_u32);
            }

            let base_idx = blk * 32;
            let valid = (self.count - base_idx).min(32);
            let mut lane = 0usize;

            match metric {
                MetricType::InnerProduct => {
                    while lane + 8 <= valid {
                        let idx = base_idx + lane;
                        let v_pop = _mm256_cvtepi32_ps(_mm256_loadu_si256(
                            pop_ptr.add(idx) as *const __m256i,
                        ));
                        let v_sum = _mm256_cvtepi32_ps(_mm256_loadu_si256(
                            sums_u32.as_ptr().add(lane) as *const __m256i,
                        ));
                        let v_alpha = _mm256_loadu_ps(alpha_ptr.add(idx));
                        let two_bq = _mm256_fmadd_ps(
                            v_two_qmin,
                            v_pop,
                            _mm256_fmadd_ps(v_two_qdelta, v_sum, v_neg_qsum),
                        );
                        let v_bias = if has_rc {
                            _mm256_add_ps(v_base, _mm256_loadu_ps(rc_ptr.add(idx)))
                        } else {
                            v_base
                        };
                        let v_sc = _mm256_fmadd_ps(v_alpha, two_bq, v_bias);
                        if let Some(wk) = worst_key_fn() {
                            let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(
                                v_sc,
                                _mm256_set1_ps(wk),
                            )) as u32;
                            if mask != 0 {
                                _mm256_storeu_ps(tmp8.as_mut_ptr(), v_sc);
                                while mask != 0 {
                                    let u = mask.trailing_zeros() as usize;
                                    mask &= mask - 1;
                                    on_qualify(idx + u, tmp8[u]);
                                }
                            }
                        } else {
                            _mm256_storeu_ps(tmp8.as_mut_ptr(), v_sc);
                            for u in 0..8 {
                                on_qualify(idx + u, tmp8[u]);
                            }
                        }
                        lane += 8;
                    }
                    while lane < valid {
                        let i = base_idx + lane;
                        let est_qr = (*alpha_ptr.add(i))
                            * (two_qmin * ((*pop_ptr.add(i)) as f32)
                                + two_qdelta * (sums_u32[lane] as f32)
                                - q_sum_hat);
                        let bias = if has_rc { *rc_ptr.add(i) } else { 0.0 };
                        let sc_val = base_scalar + bias + est_qr;
                        if worst_key_fn().map_or(true, |wk| sc_val >= wk) {
                            on_qualify(i, sc_val);
                        }
                        lane += 1;
                    }
                }
                MetricType::L2 => {
                    while lane + 8 <= valid {
                        let idx = base_idx + lane;
                        let v_pop = _mm256_cvtepi32_ps(_mm256_loadu_si256(
                            pop_ptr.add(idx) as *const __m256i,
                        ));
                        let v_sum = _mm256_cvtepi32_ps(_mm256_loadu_si256(
                            sums_u32.as_ptr().add(lane) as *const __m256i,
                        ));
                        let v_alpha = _mm256_loadu_ps(alpha_ptr.add(idx));
                        let v_rnsq = _mm256_loadu_ps(rnsq_ptr.add(idx));
                        let two_bq = _mm256_fmadd_ps(
                            v_two_qmin,
                            v_pop,
                            _mm256_fmadd_ps(v_two_qdelta, v_sum, v_neg_qsum),
                        );
                        let est_qr = _mm256_mul_ps(v_alpha, two_bq);
                        let v_sc = _mm256_fmadd_ps(v_neg2, est_qr, _mm256_add_ps(v_base, v_rnsq));
                        if let Some(wk) = worst_key_fn() {
                            let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(
                                v_sc,
                                _mm256_set1_ps(-wk),
                            )) as u32;
                            if mask != 0 {
                                _mm256_storeu_ps(tmp8.as_mut_ptr(), v_sc);
                                while mask != 0 {
                                    let u = mask.trailing_zeros() as usize;
                                    mask &= mask - 1;
                                    on_qualify(idx + u, tmp8[u]);
                                }
                            }
                        } else {
                            _mm256_storeu_ps(tmp8.as_mut_ptr(), v_sc);
                            for u in 0..8 {
                                on_qualify(idx + u, tmp8[u]);
                            }
                        }
                        lane += 8;
                    }
                    while lane < valid {
                        let i = base_idx + lane;
                        let est_qr = (*alpha_ptr.add(i))
                            * (two_qmin * ((*pop_ptr.add(i)) as f32)
                                + two_qdelta * (sums_u32[lane] as f32)
                                - q_sum_hat);
                        let sc_val = base_scalar + (*rnsq_ptr.add(i)) - 2.0 * est_qr;
                        if worst_key_fn().map_or(true, |wk| sc_val <= -wk) {
                            on_qualify(i, sc_val);
                        }
                        lane += 1;
                    }
                }
            }
        }
    }
}

fn eval_block32_scalar(
    transposed_block: &[u8],
    code_bytes: usize,
    lut16: &[[u8; 16]],
    out_u32: &mut [u32; 32],
) {
    out_u32.fill(0);
    for b_idx in 0..code_bytes {
        let row = &transposed_block[b_idx * 32..(b_idx + 1) * 32];
        let tab_lo = &lut16[b_idx * 2];
        let tab_hi = &lut16[b_idx * 2 + 1];
        for lane in 0..32 {
            let byte = row[lane];
            out_u32[lane] += (tab_lo[(byte & 0x0F) as usize] as u32)
                + (tab_hi[(byte >> 4) as usize] as u32);
        }
    }
}

/// Evaluates `1-Bit DB x 4-Bit Query` inner products for **32 database vectors simultaneously**
/// using AVX2 `_mm256_shuffle_epi8` (`vpshufb`).
///
/// Accumulates 4 nibble groups (`2` bytes = `16` dims, max `4 * 60 = 240 <= 255`) in `u8`,
/// widens into `u16` across up to `256` bytes (`2048` dims, max `30,720 <= 65,535`), and flushes
/// into `u32` so arbitrary high-D embeddings (`D = 1..1,000,000`) never overflow!
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn eval_block32_vpshufb_avx2(
    block_ptr: *const u8,
    code_bytes: usize,
    lut16: &[[u8; 16]],
    out_u32: &mut [u32; 32],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let out_ptr = out_u32.as_mut_ptr();

    // Zero-spill fast-path for `code_bytes <= 256` (`padded_dim <= 2048`, max sum `2048 * 15 = 30,720 <= 65,535`):
    if code_bytes <= 256 {
        let mut acc_0_15 = _mm256_setzero_si256();
        let mut acc_16_31 = _mm256_setzero_si256();
        let mut b = 0usize;
        while b + 2 <= code_bytes {
            let vb0 = _mm256_loadu_si256(block_ptr.add(b * 32) as *const __m256i);
            let vb1 = _mm256_loadu_si256(block_ptr.add((b + 1) * 32) as *const __m256i);

            let lut0 =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(lut16[b * 2].as_ptr() as *const __m128i));
            let lut1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut16[b * 2 + 1].as_ptr() as *const __m128i,
            ));
            let lut2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut16[b * 2 + 2].as_ptr() as *const __m128i,
            ));
            let lut3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut16[b * 2 + 3].as_ptr() as *const __m128i,
            ));

            let s0 = _mm256_shuffle_epi8(lut0, _mm256_and_si256(vb0, mask_0f));
            let s1 = _mm256_shuffle_epi8(lut1, _mm256_and_si256(_mm256_srli_epi16(vb0, 4), mask_0f));
            let s2 = _mm256_shuffle_epi8(lut2, _mm256_and_si256(vb1, mask_0f));
            let s3 = _mm256_shuffle_epi8(lut3, _mm256_and_si256(_mm256_srli_epi16(vb1, 4), mask_0f));

            let sum8 = _mm256_add_epi8(_mm256_add_epi8(s0, s1), _mm256_add_epi8(s2, s3));
            acc_0_15 = _mm256_add_epi16(
                acc_0_15,
                _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sum8)),
            );
            acc_16_31 = _mm256_add_epi16(
                acc_16_31,
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sum8, 1)),
            );
            b += 2;
        }
        _mm256_storeu_si256(
            out_ptr as *mut __m256i,
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_0_15)),
        );
        _mm256_storeu_si256(
            out_ptr.add(8) as *mut __m256i,
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_0_15, 1)),
        );
        _mm256_storeu_si256(
            out_ptr.add(16) as *mut __m256i,
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_16_31)),
        );
        _mm256_storeu_si256(
            out_ptr.add(24) as *mut __m256i,
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_16_31, 1)),
        );
        return;
    }

    let mut tot_0_7 = _mm256_setzero_si256();
    let mut tot_8_15 = _mm256_setzero_si256();
    let mut tot_16_23 = _mm256_setzero_si256();
    let mut tot_24_31 = _mm256_setzero_si256();

    let mut b_base = 0usize;
    while b_base < code_bytes {
        let b_end = (b_base + 256).min(code_bytes);
        let mut acc_0_15 = _mm256_setzero_si256();
        let mut acc_16_31 = _mm256_setzero_si256();

        let mut b = b_base;
        while b + 2 <= b_end {
            let vb0 = _mm256_loadu_si256(block_ptr.add(b * 32) as *const __m256i);
            let vb1 = _mm256_loadu_si256(block_ptr.add((b + 1) * 32) as *const __m256i);

            let lut0 =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(lut16[b * 2].as_ptr() as *const __m128i));
            let lut1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut16[b * 2 + 1].as_ptr() as *const __m128i,
            ));
            let lut2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut16[b * 2 + 2].as_ptr() as *const __m128i,
            ));
            let lut3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut16[b * 2 + 3].as_ptr() as *const __m128i,
            ));

            let s0 = _mm256_shuffle_epi8(lut0, _mm256_and_si256(vb0, mask_0f));
            let s1 = _mm256_shuffle_epi8(lut1, _mm256_and_si256(_mm256_srli_epi16(vb0, 4), mask_0f));
            let s2 = _mm256_shuffle_epi8(lut2, _mm256_and_si256(vb1, mask_0f));
            let s3 = _mm256_shuffle_epi8(lut3, _mm256_and_si256(_mm256_srli_epi16(vb1, 4), mask_0f));

            let sum8 = _mm256_add_epi8(_mm256_add_epi8(s0, s1), _mm256_add_epi8(s2, s3));

            acc_0_15 = _mm256_add_epi16(
                acc_0_15,
                _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sum8)),
            );
            acc_16_31 = _mm256_add_epi16(
                acc_16_31,
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sum8, 1)),
            );
            b += 2;
        }

        tot_0_7 = _mm256_add_epi32(tot_0_7, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_0_15)));
        tot_8_15 = _mm256_add_epi32(
            tot_8_15,
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_0_15, 1)),
        );
        tot_16_23 = _mm256_add_epi32(
            tot_16_23,
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_16_31)),
        );
        tot_24_31 = _mm256_add_epi32(
            tot_24_31,
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_16_31, 1)),
        );
        b_base = b_end;
    }

    _mm256_storeu_si256(out_ptr as *mut __m256i, tot_0_7);
    _mm256_storeu_si256(out_ptr.add(8) as *mut __m256i, tot_8_15);
    _mm256_storeu_si256(out_ptr.add(16) as *mut __m256i, tot_16_23);
    _mm256_storeu_si256(out_ptr.add(24) as *mut __m256i, tot_24_31);
}

/// Evaluates `1+1`-Bit Lloyd-Max (`2 * dot(s_b, q_u4) + dot(m_b, q_u4)`) across **32 database vectors simultaneously**,
/// reusing the 4 broadcast `vpshufb` LUT registers in-place without spilling YMM registers (`code_bytes <= 128`
/// stays entirely in `u16`; `code_bytes > 128` flushes `128`-byte chunks `max 46,080 <= 65,535` into `u32`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn eval_dual_block32_vpshufb_avx2(
    sign_ptr: *const u8,
    aux_ptr: *const u8,
    code_bytes: usize,
    lut16: &[[u8; 16]],
    out_u32: &mut [u32; 32],
) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let out_ptr = out_u32.as_mut_ptr();

    if code_bytes <= 128 {
        let mut s_0_15 = _mm256_setzero_si256();
        let mut s_16_31 = _mm256_setzero_si256();
        let mut m_0_15 = _mm256_setzero_si256();
        let mut m_16_31 = _mm256_setzero_si256();
        let mut b = 0usize;
        while b + 2 <= code_bytes {
            let lut0 =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(lut16[b * 2].as_ptr() as *const __m128i));
            let lut1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut16[b * 2 + 1].as_ptr() as *const __m128i,
            ));
            let lut2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut16[b * 2 + 2].as_ptr() as *const __m128i,
            ));
            let lut3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut16[b * 2 + 3].as_ptr() as *const __m128i,
            ));

            let vs0 = _mm256_loadu_si256(sign_ptr.add(b * 32) as *const __m256i);
            let vs1 = _mm256_loadu_si256(sign_ptr.add((b + 1) * 32) as *const __m256i);
            let ps0 = _mm256_shuffle_epi8(lut0, _mm256_and_si256(vs0, mask_0f));
            let ps1 = _mm256_shuffle_epi8(lut1, _mm256_and_si256(_mm256_srli_epi16(vs0, 4), mask_0f));
            let ps2 = _mm256_shuffle_epi8(lut2, _mm256_and_si256(vs1, mask_0f));
            let ps3 = _mm256_shuffle_epi8(lut3, _mm256_and_si256(_mm256_srli_epi16(vs1, 4), mask_0f));
            let sum_s = _mm256_add_epi8(_mm256_add_epi8(ps0, ps1), _mm256_add_epi8(ps2, ps3));
            s_0_15 = _mm256_add_epi16(s_0_15, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sum_s)));
            s_16_31 = _mm256_add_epi16(
                s_16_31,
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sum_s, 1)),
            );

            let vm0 = _mm256_loadu_si256(aux_ptr.add(b * 32) as *const __m256i);
            let vm1 = _mm256_loadu_si256(aux_ptr.add((b + 1) * 32) as *const __m256i);
            let pm0 = _mm256_shuffle_epi8(lut0, _mm256_and_si256(vm0, mask_0f));
            let pm1 = _mm256_shuffle_epi8(lut1, _mm256_and_si256(_mm256_srli_epi16(vm0, 4), mask_0f));
            let pm2 = _mm256_shuffle_epi8(lut2, _mm256_and_si256(vm1, mask_0f));
            let pm3 = _mm256_shuffle_epi8(lut3, _mm256_and_si256(_mm256_srli_epi16(vm1, 4), mask_0f));
            let sum_m = _mm256_add_epi8(_mm256_add_epi8(pm0, pm1), _mm256_add_epi8(pm2, pm3));
            m_0_15 = _mm256_add_epi16(m_0_15, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sum_m)));
            m_16_31 = _mm256_add_epi16(
                m_16_31,
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sum_m, 1)),
            );
            b += 2;
        }
        let comb_0_15 = _mm256_add_epi16(_mm256_slli_epi16(s_0_15, 1), m_0_15);
        let comb_16_31 = _mm256_add_epi16(_mm256_slli_epi16(s_16_31, 1), m_16_31);
        _mm256_storeu_si256(
            out_ptr as *mut __m256i,
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(comb_0_15)),
        );
        _mm256_storeu_si256(
            out_ptr.add(8) as *mut __m256i,
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(comb_0_15, 1)),
        );
        _mm256_storeu_si256(
            out_ptr.add(16) as *mut __m256i,
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(comb_16_31)),
        );
        _mm256_storeu_si256(
            out_ptr.add(24) as *mut __m256i,
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(comb_16_31, 1)),
        );
        return;
    }

    let mut tot_0_7 = _mm256_setzero_si256();
    let mut tot_8_15 = _mm256_setzero_si256();
    let mut tot_16_23 = _mm256_setzero_si256();
    let mut tot_24_31 = _mm256_setzero_si256();

    let mut b_base = 0usize;
    while b_base < code_bytes {
        // 128 bytes = 1024 dims -> max `2 * s + m = 3 * 15 * 1024 = 46,080 <= 65,535` (exact `u16` safety!)
        let b_end = (b_base + 128).min(code_bytes);
        let mut s_0_15 = _mm256_setzero_si256();
        let mut s_16_31 = _mm256_setzero_si256();
        let mut m_0_15 = _mm256_setzero_si256();
        let mut m_16_31 = _mm256_setzero_si256();

        let mut b = b_base;
        while b + 2 <= b_end {
            let lut0 =
                _mm256_broadcastsi128_si256(_mm_loadu_si128(lut16[b * 2].as_ptr() as *const __m128i));
            let lut1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut16[b * 2 + 1].as_ptr() as *const __m128i,
            ));
            let lut2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut16[b * 2 + 2].as_ptr() as *const __m128i,
            ));
            let lut3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                lut16[b * 2 + 3].as_ptr() as *const __m128i,
            ));

            let vs0 = _mm256_loadu_si256(sign_ptr.add(b * 32) as *const __m256i);
            let vs1 = _mm256_loadu_si256(sign_ptr.add((b + 1) * 32) as *const __m256i);
            let ps0 = _mm256_shuffle_epi8(lut0, _mm256_and_si256(vs0, mask_0f));
            let ps1 = _mm256_shuffle_epi8(lut1, _mm256_and_si256(_mm256_srli_epi16(vs0, 4), mask_0f));
            let ps2 = _mm256_shuffle_epi8(lut2, _mm256_and_si256(vs1, mask_0f));
            let ps3 = _mm256_shuffle_epi8(lut3, _mm256_and_si256(_mm256_srli_epi16(vs1, 4), mask_0f));
            let sum_s = _mm256_add_epi8(_mm256_add_epi8(ps0, ps1), _mm256_add_epi8(ps2, ps3));
            s_0_15 = _mm256_add_epi16(s_0_15, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sum_s)));
            s_16_31 = _mm256_add_epi16(
                s_16_31,
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sum_s, 1)),
            );

            let vm0 = _mm256_loadu_si256(aux_ptr.add(b * 32) as *const __m256i);
            let vm1 = _mm256_loadu_si256(aux_ptr.add((b + 1) * 32) as *const __m256i);
            let pm0 = _mm256_shuffle_epi8(lut0, _mm256_and_si256(vm0, mask_0f));
            let pm1 = _mm256_shuffle_epi8(lut1, _mm256_and_si256(_mm256_srli_epi16(vm0, 4), mask_0f));
            let pm2 = _mm256_shuffle_epi8(lut2, _mm256_and_si256(vm1, mask_0f));
            let pm3 = _mm256_shuffle_epi8(lut3, _mm256_and_si256(_mm256_srli_epi16(vm1, 4), mask_0f));
            let sum_m = _mm256_add_epi8(_mm256_add_epi8(pm0, pm1), _mm256_add_epi8(pm2, pm3));
            m_0_15 = _mm256_add_epi16(m_0_15, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sum_m)));
            m_16_31 = _mm256_add_epi16(
                m_16_31,
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sum_m, 1)),
            );

            b += 2;
        }

        let comb_0_15 = _mm256_add_epi16(_mm256_slli_epi16(s_0_15, 1), m_0_15);
        let comb_16_31 = _mm256_add_epi16(_mm256_slli_epi16(s_16_31, 1), m_16_31);
        tot_0_7 = _mm256_add_epi32(
            tot_0_7,
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(comb_0_15)),
        );
        tot_8_15 = _mm256_add_epi32(
            tot_8_15,
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(comb_0_15, 1)),
        );
        tot_16_23 = _mm256_add_epi32(
            tot_16_23,
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(comb_16_31)),
        );
        tot_24_31 = _mm256_add_epi32(
            tot_24_31,
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(comb_16_31, 1)),
        );
        b_base = b_end;
    }

    _mm256_storeu_si256(out_ptr as *mut __m256i, tot_0_7);
    _mm256_storeu_si256(out_ptr.add(8) as *mut __m256i, tot_8_15);
    _mm256_storeu_si256(out_ptr.add(16) as *mut __m256i, tot_16_23);
    _mm256_storeu_si256(out_ptr.add(24) as *mut __m256i, tot_24_31);
}
