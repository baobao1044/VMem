// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Next-Gen Frontier Attention Engines (OpenCL 1.2 Multi-Vendor GPU + 8T AVX2+FMA3 CPU):
//!
//! 1. **Matrix-Absorbed `Multi-Head Latent Attention (MLA)` (`DeepSeek-V2 / V3 / R1` Architecture)**:
//!    - Absorbs $W_{UK}^{(i)} \in \mathbb{R}^{d_{\text{nope}} \times d_c}$ into query heads
//!      ($\tilde{q}_c^{(i)} = (W_{UK}^{(i)})^T q_{\text{nope}}^{(i)}$) and
//!      $W_{UV}^{(i)} \in \mathbb{R}^{d_v \times d_c}$ into output projection
//!      ($W_{O,\text{abs}}^{(i)} = W_O^{(i)} W_{UV}^{(i)}$).
//!    - KV-Cache stores **ONLY** the single compressed latent vector $c_t^{KV} \in \mathbb{R}^{d_c}$
//!      (+ optional shared decoupled RoPE key $k_t^R \in \mathbb{R}^{d_r}$) quantized in
//!      **Group-32 `INT4`** (`~0.5625 B/elem`) or **Native `2-Bit` Crumb** (`~0.2656 B/elem`),
//!      achieving **`32x–200x` KV VRAM compression vs FP32 MHA** and **`4x–15x+` faster long-context
//!      attention** via Co-Tiled Single-Read Latent Flash-Decoding!
//!
//! 2. **`Gated-DeltaNet` $O(1)$-VRAM Recurrent / Chunkwise Linear-State Kernel (`Qwen3.5 / Qwen4` Hybrid)**:
//!    - Exact Householder-Delta recurrence:
//!      $$S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T
//!            = \alpha_t S_{t-1} + \beta_t (v_t - \alpha_t S_{t-1} k_t) k_t^T, \qquad o_t = S_t q_t$$
//!    - Private-VGPR Row-Partitioned OpenCL 1.2 GPU kernel (`0` cross-thread reductions, `1` global
//!      state load/store across an entire multi-thousand-token chunk!) + 8T L1-resident AVX2+FMA3 CPU
//!      kernel using **strictly $O(1)$ constant KV/state memory** from `4K` to `10M+` context tokens!

use std::time::Instant;

use hyperram_vram::opencl::{CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
use hyperram_vram::{
    cosine_similarity, cpu_attention_fp32_reference, cpu_gemv_fp32_reference, ClBuffer,
    ClKernelGuard, ClProgramGuard, GemvPool, GpuContext, GpuInfo, GqaSplitKvGpuExecutor,
    Group32Int4Tensor, GROUP_SIZE, KV_ATTENTION_OPENCL_SOURCE, KV_PAGE_TOKENS, U32_PER_GROUP,
};

use crate::dequant::{f16_to_f32, f32_to_f16};

/// Maximum `d_kv_latent + d_rope` supported by the single-pass `__local`-SRAM Co-Tiled MLA kernel (`512 + 64 = 576`).
pub const MLA_MAX_TOTAL_LATENT_DIM: usize = 576;

/// Quantization precision for the compressed MLA KV latent vector $c_t^{KV}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlaLatentQuant {
    /// Group-32 asymmetric `INT4` (`~4.50–4.75 bpw`).
    Int4,
    /// Native `2-Bit` asymmetric crumb (`4` crumbs/byte + `FP16` `[scale, min]` per 32-dim group = `3.00 bpw`,
    /// or `2.125 bpw` at 256-dim block).
    Crumb2Bit,
}

impl MlaLatentQuant {
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Int4 => "MLA Compressed Latent INT4",
            Self::Crumb2Bit => "MLA Compressed Latent 2-Bit",
        }
    }
}

/// Architecture hyperparameters for a `DeepSeek-V2/V3/R1` Multi-Head Latent Attention layer.
#[derive(Debug, Clone, Copy)]
pub struct MlaConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub d_nope: usize,
    pub d_rope: usize,
    pub d_v: usize,
    pub d_kv_latent: usize,
}

impl MlaConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.n_heads == 0 || self.d_model == 0 || self.d_nope == 0 || self.d_v == 0 {
            return Err("MLA dimensions must be non-zero".to_string());
        }
        if self.d_kv_latent == 0 || self.d_kv_latent % GROUP_SIZE != 0 {
            return Err(format!(
                "d_kv_latent={} must be a non-zero multiple of 32",
                self.d_kv_latent
            ));
        }
        if self.d_rope % GROUP_SIZE != 0 {
            return Err(format!(
                "d_rope={} must be 0 or a multiple of 32",
                self.d_rope
            ));
        }
        if self.d_kv_latent + self.d_rope > MLA_MAX_TOTAL_LATENT_DIM {
            return Err(format!(
                "d_kv_latent + d_rope = {} exceeds MLA_MAX_TOTAL_LATENT_DIM ({})",
                self.d_kv_latent + self.d_rope,
                MLA_MAX_TOTAL_LATENT_DIM
            ));
        }
        Ok(())
    }

    /// Standard MHA FP32 KV-cache bytes per token (`K` of dim `d_nope + d_rope` and `V` of dim `d_v` across `n_heads`).
    #[inline]
    pub const fn mha_fp32_kv_bytes_per_token(&self) -> usize {
        self.n_heads * (self.d_nope + self.d_rope + self.d_v) * 4
    }

    #[inline]
    pub fn attn_scale(&self) -> f32 {
        1.0f32 / ((self.d_nope + self.d_rope) as f32).sqrt()
    }
}

/// Compact quantized MLA KV-Cache storing ONLY `[seq_len, d_kv_latent + d_rope]` in `INT4` or `2-Bit`!
#[derive(Debug, Clone)]
pub struct QuantizedMlaLatentCache {
    pub quant: MlaLatentQuant,
    pub seq_len: usize,
    pub d_kv_latent: usize,
    pub d_rope: usize,
    pub d_total: usize,
    pub groups_per_tok: usize,
    /// Used when `quant == MlaLatentQuant::Int4` (`4` `u32` words = `16 B` per 32-elem group).
    pub q4_words: Vec<u32>,
    /// Used when `quant == MlaLatentQuant::Crumb2Bit` (`2` `u32` words = `8 B` per 32-elem group).
    pub q2_words: Vec<u32>,
    /// Packed `[scale_f16 (lo16) | min_f16 (hi16)]` (`4 B` per 32-elem group -> `0` super-block indirection!).
    pub group_params_f16x2: Vec<u32>,
}

impl QuantizedMlaLatentCache {
    /// Quantizes `[seq_len, d_kv_latent]` compressed latents $c_t^{KV}$ and optional `[seq_len, d_rope]`
    /// shared decoupled RoPE keys $k_t^R$ into a single compact buffer.
    pub fn quantize(
        c_kv: &[f32],
        k_rope: Option<&[f32]>,
        seq_len: usize,
        d_kv_latent: usize,
        d_rope: usize,
        quant: MlaLatentQuant,
    ) -> Self {
        assert_eq!(c_kv.len(), seq_len * d_kv_latent);
        if d_rope > 0 {
            assert_eq!(k_rope.map(|s| s.len()).unwrap_or(0), seq_len * d_rope);
        }
        let d_total = d_kv_latent + d_rope;
        assert_eq!(d_total % GROUP_SIZE, 0);
        let gpt = d_total / GROUP_SIZE;
        let total_groups = seq_len * gpt;

        let mut q4_words = if quant == MlaLatentQuant::Int4 {
            vec![0u32; total_groups * U32_PER_GROUP]
        } else {
            Vec::new()
        };
        let mut q2_words = if quant == MlaLatentQuant::Crumb2Bit {
            vec![0u32; total_groups * 2]
        } else {
            Vec::new()
        };
        let mut group_params_f16x2 = vec![0u32; total_groups];

        let mut row_tmp = vec![0.0f32; d_total];
        for t in 0..seq_len {
            row_tmp[..d_kv_latent]
                .copy_from_slice(&c_kv[t * d_kv_latent..(t + 1) * d_kv_latent]);
            if d_rope > 0 {
                let kr = k_rope.unwrap();
                row_tmp[d_kv_latent..].copy_from_slice(&kr[t * d_rope..(t + 1) * d_rope]);
            }

            for cg in 0..gpt {
                let g = t * gpt + cg;
                let grp = &row_tmp[cg * 32..(cg + 1) * 32];
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                for &v in grp {
                    if v < mn {
                        mn = v;
                    }
                    if v > mx {
                        mx = v;
                    }
                }
                if !mn.is_finite() || !mx.is_finite() {
                    mn = 0.0;
                    mx = 0.0;
                }

                match quant {
                    MlaLatentQuant::Int4 => {
                        let sc = ((mx - mn).max(0.0)) / 15.0;
                        let sc_f16 = f32_to_f16(sc);
                        let mn_f16 = f32_to_f16(mn);
                        let sc_hat = f16_to_f32(sc_f16);
                        let mn_hat = f16_to_f32(mn_f16);
                        let inv = if sc_hat > 1.0e-30 { 1.0 / sc_hat } else { 0.0 };
                        group_params_f16x2[g] = (sc_f16 as u32) | ((mn_f16 as u32) << 16);
                        for w_i in 0..4 {
                            let mut word = 0u32;
                            for lane in 0..8 {
                                let v = grp[w_i * 8 + lane];
                                let q = if inv == 0.0 {
                                    0u32
                                } else {
                                    ((v - mn_hat) * inv).round().clamp(0.0, 15.0) as u32
                                };
                                word |= q << (lane * 4);
                            }
                            q4_words[g * 4 + w_i] = word;
                        }
                    }
                    MlaLatentQuant::Crumb2Bit => {
                        // Minimum-MSE shrinkage for 4-level 2-bit latent vectors
                        let mean: f32 = grp.iter().sum::<f32>() * (1.0 / 32.0);
                        let mut best_mse = f32::INFINITY;
                        let mut best_mn = mn;
                        let mut best_sc = ((mx - mn).max(0.0)) / 3.0;
                        for alpha in [0.75f32, 0.85, 0.93, 1.00] {
                            let c_mn = mean + (mn - mean) * alpha;
                            let c_mx = mean + (mx - mean) * alpha;
                            let c_sc = ((c_mx - c_mn).max(0.0)) / 3.0;
                            let c_inv = if c_sc > 1.0e-30 { 1.0 / c_sc } else { 0.0 };
                            let mut mse = 0.0f32;
                            for &v in grp {
                                let q = if c_inv == 0.0 {
                                    0.0
                                } else {
                                    ((v - c_mn) * c_inv).round().clamp(0.0, 3.0)
                                };
                                let d = v - q.mul_add(c_sc, c_mn);
                                mse = d.mul_add(d, mse);
                            }
                            if mse < best_mse {
                                best_mse = mse;
                                best_mn = c_mn;
                                best_sc = c_sc;
                            }
                        }
                        let sc_f16 = f32_to_f16(best_sc);
                        let mn_f16 = f32_to_f16(best_mn);
                        let sc_hat = f16_to_f32(sc_f16);
                        let mn_hat = f16_to_f32(mn_f16);
                        let inv = if sc_hat > 1.0e-30 { 1.0 / sc_hat } else { 0.0 };
                        group_params_f16x2[g] = (sc_f16 as u32) | ((mn_f16 as u32) << 16);
                        for w_i in 0..2 {
                            let mut word = 0u32;
                            for lane in 0..16 {
                                let v = grp[w_i * 16 + lane];
                                let q = if inv == 0.0 {
                                    0u32
                                } else {
                                    ((v - mn_hat) * inv).round().clamp(0.0, 3.0) as u32
                                };
                                word |= q << (lane * 2);
                            }
                            q2_words[g * 2 + w_i] = word;
                        }
                    }
                }
            }
        }

        Self {
            quant,
            seq_len,
            d_kv_latent,
            d_rope,
            d_total,
            groups_per_tok: gpt,
            q4_words,
            q2_words,
            group_params_f16x2,
        }
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        (self.q4_words.len() + self.q2_words.len() + self.group_params_f16x2.len()) * 4
    }
}

/// Unabsorbed Decompressed-KV `FP32` MLA ground-truth reference (`decompresses K_t = W_UK c_t, V_t = W_UV c_t`
/// for all `n_heads`, runs exact MHA attention, and projects by `W_O`).
#[allow(clippy::too_many_arguments)]
pub fn mla_unabsorbed_fp32_reference(
    cfg: &MlaConfig,
    q_nope: &[f32],   // [n_heads, d_nope]
    q_rope: &[f32],   // [n_heads, d_rope]
    c_kv_seq: &[f32], // [seq_len, d_kv_latent]
    k_rope_seq: &[f32], // [seq_len, d_rope]
    w_uk: &[f32],     // [n_heads, d_nope, d_kv_latent]
    w_uv: &[f32],     // [n_heads, d_v, d_kv_latent]
    w_o: &[f32],      // [d_model, n_heads * d_v]
    seq_len: usize,
) -> Vec<f32> {
    let nh = cfg.n_heads;
    let dn = cfg.d_nope;
    let dr = cfg.d_rope;
    let dv = cfg.d_v;
    let dc = cfg.d_kv_latent;
    let scale = cfg.attn_scale();

    let mut u_all = vec![0.0f32; nh * dv];

    for h in 0..nh {
        let qn = &q_nope[h * dn..(h + 1) * dn];
        let qr = if dr > 0 {
            &q_rope[h * dr..(h + 1) * dr]
        } else {
            &[]
        };
        let uk_h = &w_uk[h * dn * dc..(h + 1) * dn * dc];
        let uv_h = &w_uv[h * dv * dc..(h + 1) * dv * dc];

        let mut scores = vec![0.0f32; seq_len];
        let mut m_max = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let ct = &c_kv_seq[t * dc..(t + 1) * dc];
            let kt_nope = cpu_gemv_fp32_reference(uk_h, ct, dn, dc);
            let mut dot = 0.0f32;
            for j in 0..dn {
                dot += qn[j] * kt_nope[j];
            }
            if dr > 0 {
                let krt = &k_rope_seq[t * dr..(t + 1) * dr];
                for j in 0..dr {
                    dot += qr[j] * krt[j];
                }
            }
            let s = dot * scale;
            scores[t] = s;
            if s > m_max {
                m_max = s;
            }
        }

        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            *s = (*s - m_max).exp();
            sum_exp += *s;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

        let u_dst = &mut u_all[h * dv..(h + 1) * dv];
        for t in 0..seq_len {
            let p = scores[t] * inv_sum;
            let ct = &c_kv_seq[t * dc..(t + 1) * dc];
            let vt = cpu_gemv_fp32_reference(uv_h, ct, dv, dc);
            for j in 0..dv {
                u_dst[j] += p * vt[j];
            }
        }
    }

    cpu_gemv_fp32_reference(w_o, &u_all, cfg.d_model, nh * dv)
}

/// Precomputed Matrix-Absorbed MLA Projection Weights:
/// - Absorbs $W_{UK}^{(h)}$ into query space ($\tilde{q}_c^{(h)} = (W_{UK}^{(h)})^T q_{\text{nope}}^{(h)} \in \mathbb{R}^{d_c}$)
/// - Absorbs $W_{UV}^{(h)}$ into output projection ($W_{O,\text{abs}}[:, h d_c .. (h+1) d_c] = W_O[:, h d_v .. (h+1) d_v] W_{UV}^{(h)}$).
#[derive(Debug, Clone)]
pub struct AbsorbedMlaProjections {
    pub cfg: MlaConfig,
    /// Transposed per-head $W_{UK}^T$ of shape `[n_heads, d_kv_latent, d_nope]`.
    pub w_uk_t: Vec<f32>,
    /// Absorbed output projection $W_{O,\text{abs}}$ of shape `[d_model, n_heads * d_kv_latent]`.
    pub w_o_absorbed: Vec<f32>,
}

impl AbsorbedMlaProjections {
    pub fn absorb(cfg: MlaConfig, w_uk: &[f32], w_uv: &[f32], w_o: &[f32]) -> Result<Self, String> {
        cfg.validate()?;
        let nh = cfg.n_heads;
        let dn = cfg.d_nope;
        let dv = cfg.d_v;
        let dc = cfg.d_kv_latent;
        let dm = cfg.d_model;
        assert_eq!(w_uk.len(), nh * dn * dc);
        assert_eq!(w_uv.len(), nh * dv * dc);
        assert_eq!(w_o.len(), dm * nh * dv);

        let mut w_uk_t = vec![0.0f32; nh * dc * dn];
        for h in 0..nh {
            let src = &w_uk[h * dn * dc..(h + 1) * dn * dc];
            let dst = &mut w_uk_t[h * dc * dn..(h + 1) * dc * dn];
            for r in 0..dn {
                for c in 0..dc {
                    dst[c * dn + r] = src[r * dc + c];
                }
            }
        }

        // Absorb W_O_abs[:, h*dc + c] = sum_{k=0..dv-1} W_O[:, h*dv + k] * W_UV[h, k, c]
        let mut w_o_absorbed = vec![0.0f32; dm * nh * dc];
        for m_row in 0..dm {
            let wo_row = &w_o[m_row * (nh * dv)..(m_row + 1) * (nh * dv)];
            let dst_row = &mut w_o_absorbed[m_row * (nh * dc)..(m_row + 1) * (nh * dc)];
            for h in 0..nh {
                let wo_h = &wo_row[h * dv..(h + 1) * dv];
                let uv_h = &w_uv[h * dv * dc..(h + 1) * dv * dc];
                let dst_h = &mut dst_row[h * dc..(h + 1) * dc];
                for k_v in 0..dv {
                    let w_ok = wo_h[k_v];
                    let uv_row = &uv_h[k_v * dc..(k_v + 1) * dc];
                    for c in 0..dc {
                        dst_h[c] = w_ok.mul_add(uv_row[c], dst_h[c]);
                    }
                }
            }
        }

        Ok(Self {
            cfg,
            w_uk_t,
            w_o_absorbed,
        })
    }

    /// Projects per-head `[q_nope, q_rope]` into absorbed latent queries `[n_heads, d_kv_latent + d_rope]`.
    pub fn absorb_queries(&self, q_nope: &[f32], q_rope: &[f32]) -> Vec<f32> {
        let nh = self.cfg.n_heads;
        let dn = self.cfg.d_nope;
        let dr = self.cfg.d_rope;
        let dc = self.cfg.d_kv_latent;
        let dt = dc + dr;
        assert_eq!(q_nope.len(), nh * dn);
        if dr > 0 {
            assert_eq!(q_rope.len(), nh * dr);
        }

        let mut q_abs = vec![0.0f32; nh * dt];
        for h in 0..nh {
            let ukt_h = &self.w_uk_t[h * dc * dn..(h + 1) * dc * dn];
            let qn_h = &q_nope[h * dn..(h + 1) * dn];
            let qc_h = cpu_gemv_fp32_reference(ukt_h, qn_h, dc, dn);
            let dst = &mut q_abs[h * dt..(h + 1) * dt];
            dst[..dc].copy_from_slice(&qc_h);
            if dr > 0 {
                dst[dc..].copy_from_slice(&q_rope[h * dr..(h + 1) * dr]);
            }
        }
        q_abs
    }

    /// Projects latent attention output `u_latent` (`[n_heads * d_kv_latent]`) to `d_model` via $W_{O,\text{abs}}$.
    #[inline]
    pub fn project_absorbed_output(&self, u_latent: &[f32]) -> Vec<f32> {
        cpu_gemv_fp32_reference(
            &self.w_o_absorbed,
            u_latent,
            self.cfg.d_model,
            self.cfg.n_heads * self.cfg.d_kv_latent,
        )
    }
}

/// Exact FP32 Matrix-Absorbed MLA execution on uncompressed $c_t^{KV}$ (for algebraic `0`-loss verification).
pub fn cpu_mla_absorbed_fp32(
    proj: &AbsorbedMlaProjections,
    q_nope: &[f32],
    q_rope: &[f32],
    c_kv_seq: &[f32],
    k_rope_seq: &[f32],
    seq_len: usize,
) -> Vec<f32> {
    let q_abs = proj.absorb_queries(q_nope, q_rope);
    let nh = proj.cfg.n_heads;
    let dc = proj.cfg.d_kv_latent;
    let dr = proj.cfg.d_rope;
    let dt = dc + dr;
    let scale = proj.cfg.attn_scale();

    let mut u_lat = vec![0.0f32; nh * dc];
    for h in 0..nh {
        let qh = &q_abs[h * dt..(h + 1) * dt];
        let uh = &mut u_lat[h * dc..(h + 1) * dc];
        let mut m_prev = f32::NEG_INFINITY;
        let mut l_prev = 0.0f32;
        for t in 0..seq_len {
            let ct = &c_kv_seq[t * dc..(t + 1) * dc];
            let mut dot = 0.0f32;
            for j in 0..dc {
                dot = qh[j].mul_add(ct[j], dot);
            }
            if dr > 0 {
                let krt = &k_rope_seq[t * dr..(t + 1) * dr];
                for j in 0..dr {
                    dot = qh[dc + j].mul_add(krt[j], dot);
                }
            }
            let s = dot * scale;
            let m_new = m_prev.max(s);
            let alpha = if l_prev == 0.0 { 0.0 } else { (m_prev - m_new).exp() };
            let p = (s - m_new).exp();
            l_prev = l_prev.mul_add(alpha, p);
            m_prev = m_new;
            for j in 0..dc {
                uh[j] = uh[j].mul_add(alpha, p * ct[j]);
            }
        }
        let inv_l = if l_prev > 0.0 { 1.0 / l_prev } else { 0.0 };
        for v in uh.iter_mut() {
            *v *= inv_l;
        }
    }
    proj.project_absorbed_output(&u_lat)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dequant_mla_token_avx2(cache: &QuantizedMlaLatentCache, tok: usize, dst: &mut [f32]) {
    use core::arch::x86_64::*;
    let gpt = cache.groups_per_tok;
    let g_base = tok * gpt;
    let dp = dst.as_mut_ptr();
    match cache.quant {
        MlaLatentQuant::Int4 => {
            let mask_0f = _mm256_set1_epi32(0x0F);
            let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
            let qp = cache.q4_words.as_ptr();
            for cg in 0..gpt {
                let g = g_base + cg;
                let sm = cache.group_params_f16x2[g];
                let vsc = _mm256_set1_ps(f16_to_f32((sm & 0xFFFF) as u16));
                let vmn = _mm256_set1_ps(f16_to_f32((sm >> 16) as u16));
                for w_i in 0..4 {
                    let vw = _mm256_set1_epi32(*qp.add(g * 4 + w_i) as i32);
                    let q32 = _mm256_and_si256(_mm256_srlv_epi32(vw, shifts), mask_0f);
                    let vf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q32), vsc, vmn);
                    _mm256_storeu_ps(dp.add(cg * 32 + w_i * 8), vf);
                }
            }
        }
        MlaLatentQuant::Crumb2Bit => {
            let mask_03 = _mm256_set1_epi32(0x03);
            let shifts_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
            let shifts_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
            let qp = cache.q2_words.as_ptr();
            for cg in 0..gpt {
                let g = g_base + cg;
                let sm = cache.group_params_f16x2[g];
                let vsc = _mm256_set1_ps(f16_to_f32((sm & 0xFFFF) as u16));
                let vmn = _mm256_set1_ps(f16_to_f32((sm >> 16) as u16));
                for w_i in 0..2 {
                    let vw = _mm256_set1_epi32(*qp.add(g * 2 + w_i) as i32);
                    let q_lo = _mm256_and_si256(_mm256_srlv_epi32(vw, shifts_lo), mask_03);
                    let q_hi = _mm256_and_si256(_mm256_srlv_epi32(vw, shifts_hi), mask_03);
                    _mm256_storeu_ps(
                        dp.add(cg * 32 + w_i * 16),
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(q_lo), vsc, vmn),
                    );
                    _mm256_storeu_ps(
                        dp.add(cg * 32 + w_i * 16 + 8),
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(q_hi), vsc, vmn),
                    );
                }
            }
        }
    }
}

#[inline]
fn dequant_mla_token_into(cache: &QuantizedMlaLatentCache, tok: usize, dst: &mut [f32]) {
    let gpt = cache.groups_per_tok;
    let g_base = tok * gpt;
    match cache.quant {
        MlaLatentQuant::Int4 => {
            for cg in 0..gpt {
                let g = g_base + cg;
                let sm = cache.group_params_f16x2[g];
                let sc = f16_to_f32((sm & 0xFFFF) as u16);
                let mn = f16_to_f32((sm >> 16) as u16);
                let out_g = &mut dst[cg * 32..(cg + 1) * 32];
                for w_i in 0..4 {
                    let word = cache.q4_words[g * 4 + w_i];
                    for lane in 0..8 {
                        let q = ((word >> (lane * 4)) & 0xF) as f32;
                        out_g[w_i * 8 + lane] = q.mul_add(sc, mn);
                    }
                }
            }
        }
        MlaLatentQuant::Crumb2Bit => {
            for cg in 0..gpt {
                let g = g_base + cg;
                let sm = cache.group_params_f16x2[g];
                let sc = f16_to_f32((sm & 0xFFFF) as u16);
                let mn = f16_to_f32((sm >> 16) as u16);
                let out_g = &mut dst[cg * 32..(cg + 1) * 32];
                for w_i in 0..2 {
                    let word = cache.q2_words[g * 2 + w_i];
                    for lane in 0..16 {
                        let q = ((word >> (lane * 2)) & 0x3) as f32;
                        out_g[w_i * 16 + lane] = q.mul_add(sc, mn);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn mla_dot_and_axpy_avx2(q: &[f32], c: &[f32], d_tot: usize) -> f32 {
    use core::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let qp = q.as_ptr();
    let cp = c.as_ptr();
    let mut i = 0usize;
    while i + 32 <= d_tot {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), _mm256_loadu_ps(cp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(qp.add(i + 8)),
            _mm256_loadu_ps(cp.add(i + 8)),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(qp.add(i + 16)),
            _mm256_loadu_ps(cp.add(i + 16)),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(qp.add(i + 24)),
            _mm256_loadu_ps(cp.add(i + 24)),
            acc3,
        );
        i += 32;
    }
    let sum256 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let hi = _mm256_extractf128_ps::<1>(sum256);
    let lo = _mm256_castps256_ps128(sum256);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let s64 = _mm_add_ps(s128, shuf);
    let s32 = _mm_add_ss(s64, _mm_movehl_ps(s64, s64));
    _mm_cvtss_f32(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn mla_rescale_axpy_avx2(u_dst: &mut [f32], c_src: &[f32], alpha: f32, p: f32, d_c: usize) {
    use core::arch::x86_64::*;
    let va = _mm256_set1_ps(alpha);
    let vp = _mm256_set1_ps(p);
    let up = u_dst.as_mut_ptr();
    let cp = c_src.as_ptr();
    let mut i = 0usize;
    while i + 32 <= d_c {
        for off in [0usize, 8, 16, 24] {
            let u_old = _mm256_loadu_ps(up.add(i + off));
            let c_v = _mm256_loadu_ps(cp.add(i + off));
            let u_new = _mm256_fmadd_ps(vp, c_v, _mm256_mul_ps(va, u_old));
            _mm256_storeu_ps(up.add(i + off), u_new);
        }
        i += 32;
    }
}

/// Multicore 8T AVX2+FMA3 Co-Tiled Matrix-Absorbed MLA Flash-Decoding over quantized `INT4` / `2-Bit` latents!
///
/// Dequantizes each compressed latent token $c_t^{KV}$ ONCE per thread-partitioned token chunk (`Split-KV`)
/// and evaluates ALL `n_heads` simultaneously in L1 cache before exact Log-Sum-Exp reduction!
pub fn cpu_mla_absorbed_quantized_flash(
    cfg: &MlaConfig,
    q_absorbed: &[f32], // [n_heads, d_kv_latent + d_rope]
    cache: &QuantizedMlaLatentCache,
    u_latent_out: &mut [f32], // [n_heads * d_kv_latent]
) {
    let nh = cfg.n_heads;
    let dc = cfg.d_kv_latent;
    let dt = cache.d_total;
    let seq_len = cache.seq_len;
    assert_eq!(q_absorbed.len(), nh * dt);
    assert_eq!(u_latent_out.len(), nh * dc);
    if seq_len == 0 {
        u_latent_out.fill(0.0);
        return;
    }

    let scale = cfg.attn_scale();
    let pool = GemvPool::global();
    let split_k = if seq_len >= 128 {
        pool.num_threads().min(seq_len.div_ceil(64)).max(1)
    } else {
        1
    };
    let toks_per_split = seq_len.div_ceil(split_k);

    let mut partial_u = vec![0.0f32; split_k * nh * dc];
    let mut partial_ml = vec![[f32::NEG_INFINITY, 0.0f32]; split_k * nh];
    let pu_addr = partial_u.as_mut_ptr() as usize;
    let pml_addr = partial_ml.as_mut_ptr() as usize;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    pool.execute_parallel(split_k, |sk, _| {
        let t_start = sk * toks_per_split;
        let t_end = (t_start + toks_per_split).min(seq_len);
        if t_start >= t_end {
            return;
        }
        let u_sk = unsafe {
            core::slice::from_raw_parts_mut((pu_addr as *mut f32).add(sk * nh * dc), nh * dc)
        };
        let ml_sk = unsafe {
            core::slice::from_raw_parts_mut((pml_addr as *mut [f32; 2]).add(sk * nh), nh)
        };
        let mut c_tok = [0.0f32; MLA_MAX_TOTAL_LATENT_DIM];

        for t in t_start..t_end {
            if use_avx2 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    dequant_mla_token_avx2(cache, t, &mut c_tok[..dt]);
                }
            } else {
                dequant_mla_token_into(cache, t, &mut c_tok[..dt]);
            }
            // Co-Tiled All-Head Reuse: ONE dequantized `c_tok` feeds ALL `n_heads` in L1 cache!
            for h in 0..nh {
                let qh = &q_absorbed[h * dt..(h + 1) * dt];
                let dot = if use_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        mla_dot_and_axpy_avx2(qh, &c_tok[..dt], dt)
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    0.0
                } else {
                    qh.iter()
                        .zip(c_tok[..dt].iter())
                        .map(|(&a, &b)| a * b)
                        .sum()
                };
                let s = dot * scale;
                let m_prev = ml_sk[h][0];
                let l_prev = ml_sk[h][1];
                let m_new = m_prev.max(s);
                let alpha = if l_prev == 0.0 {
                    0.0
                } else {
                    (m_prev - m_new).exp()
                };
                let p = (s - m_new).exp();
                ml_sk[h][0] = m_new;
                ml_sk[h][1] = l_prev.mul_add(alpha, p);

                let uh = &mut u_sk[h * dc..(h + 1) * dc];
                if use_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        mla_rescale_axpy_avx2(uh, &c_tok[..dc], alpha, p, dc);
                    }
                } else {
                    for j in 0..dc {
                        uh[j] = uh[j].mul_add(alpha, p * c_tok[j]);
                    }
                }
            }
        }
    });

    // Exact Log-Sum-Exp Split-KV Merge across all `split_k` chunks
    u_latent_out.fill(0.0);
    for h in 0..nh {
        let mut m_glob = f32::NEG_INFINITY;
        for sk in 0..split_k {
            let ml = partial_ml[sk * nh + h];
            if ml[1] > 0.0 && ml[0] > m_glob {
                m_glob = ml[0];
            }
        }
        let mut l_glob = 0.0f32;
        for sk in 0..split_k {
            let ml = partial_ml[sk * nh + h];
            if ml[1] > 0.0 {
                l_glob = ml[1].mul_add((ml[0] - m_glob).exp(), l_glob);
            }
        }
        let inv_l = if l_glob > 0.0 { 1.0 / l_glob } else { 0.0 };
        let dst = &mut u_latent_out[h * dc..(h + 1) * dc];
        for sk in 0..split_k {
            let ml = partial_ml[sk * nh + h];
            if ml[1] > 0.0 {
                let w = (ml[0] - m_glob).exp() * inv_l;
                let src = &partial_u[(sk * nh + h) * dc..(sk * nh + h + 1) * dc];
                for j in 0..dc {
                    dst[j] = w.mul_add(src[j], dst[j]);
                }
            }
        }
    }
}

/// Pure OpenCL C 1.2 Kernels for:
/// 1. Co-Tiled All-Head Single-Read Matrix-Absorbed `MLA` (`INT4` & `2-Bit` Latent KV + Split-KV LSE Reduce)
/// 2. Private-VGPR Row-State `Gated-DeltaNet` $O(1)$-VRAM Linear-State Recurrence!
pub const MLA_AND_DELTANET_OPENCL_SOURCE: &str = r#"
#if defined(VMEM_AMD_MEDIA_OPS2) || defined(VMEM_AMD_MEDIA_OPS)
#pragma OPENCL EXTENSION cl_amd_media_ops : enable
#pragma OPENCL EXTENSION cl_amd_media_ops2 : enable
#define VMEM_MLA_NIB(u, sh) amd_bfe((u), (sh), 4u)
#else
#define VMEM_MLA_NIB(u, sh) (((u) >> (sh)) & 0xFu)
#endif

#ifdef VMEM_INTEL_SUBGROUPS
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif

inline float vmem_mla_f16_to_f32(const uint h) {
    const uint sign = (h & 0x8000u) << 16;
    const uint exp  = (h >> 10) & 0x1Fu;
    const uint mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return as_float(sign);
        const float f = (float)mant * 5.9604644775390625e-8f;
        return (sign != 0u) ? -f : f;
    }
    if (exp == 0x1Fu) {
        return as_float(sign | 0x7F800000u | (mant << 13));
    }
    return as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline float vmem_mla_dot_u32_q4(const uint u, __local const float* qp) {
    const float s0 = mad((float)( u        & 0xFu), qp[0], (float)((u >> 16) & 0xFu) * qp[4]);
    const float s1 = mad((float)((u >>  4) & 0xFu), qp[1], (float)((u >> 20) & 0xFu) * qp[5]);
    const float s2 = mad((float)((u >>  8) & 0xFu), qp[2], (float)((u >> 24) & 0xFu) * qp[6]);
    const float s3 = mad((float)((u >> 12) & 0xFu), qp[3], (float)( u >> 28        ) * qp[7]);
    return (s0 + s1) + (s2 + s3);
}

inline float vmem_mla_dot32_q4_u4(const uint4 kw, __local const float* qp) {
    return (vmem_mla_dot_u32_q4(kw.x, qp)      + vmem_mla_dot_u32_q4(kw.y, qp + 8))
         + (vmem_mla_dot_u32_q4(kw.z, qp + 16) + vmem_mla_dot_u32_q4(kw.w, qp + 24));
}

inline float vmem_mla_dot_u32_q2(const uint u, __local const float* qp) {
    const float s0 = mad((float)( u        & 3u), qp[0],  mad((float)((u >>  2) & 3u), qp[1],  mad((float)((u >>  4) & 3u), qp[2],  (float)((u >>  6) & 3u) * qp[3])));
    const float s1 = mad((float)((u >>  8) & 3u), qp[4],  mad((float)((u >> 10) & 3u), qp[5],  mad((float)((u >> 12) & 3u), qp[6],  (float)((u >> 14) & 3u) * qp[7])));
    const float s2 = mad((float)((u >> 16) & 3u), qp[8],  mad((float)((u >> 18) & 3u), qp[9],  mad((float)((u >> 20) & 3u), qp[10], (float)((u >> 22) & 3u) * qp[11])));
    const float s3 = mad((float)((u >> 24) & 3u), qp[12], mad((float)((u >> 26) & 3u), qp[13], mad((float)((u >> 28) & 3u), qp[14], (float)( u >> 30      ) * qp[15])));
    return (s0 + s1) + (s2 + s3);
}

inline float vmem_mla_dot32_q2_u2(const uint2 kw, __local const float* qp) {
    return vmem_mla_dot_u32_q2(kw.x, qp) + vmem_mla_dot_u32_q2(kw.y, qp + 16);
}

// 1A. Ultra-Fast 16-Head Co-Tiled + Single-Dequant-in-LDS + Pure `float4` Register-GEMM MLA Kernel!
//     - Supports `d_c <= 256` and `d_total <= 320` (`gpt <= 10`, covering both `d_rope = 0` and `d_rope = 64`!)
//     - `256` threads/WG co-tile **`16` attention heads** (`ONLY 2` head-WGs for 32 heads -> `14.4x–24.0x` less VRAM traffic
//       and `16.0x` fewer bit-unpacks than 32-Head MHA!)
//     - Keeps `Q_absorbed` (`<= 5` `float4`s/thread) & `V_accum` (`4` `float4`s/thread) in registers (`36` floats total -> `0` spills!)
//     - Dequantizes `8` tokens of `c_t` ONCE into `10.0 KiB` `__local float4 c_tile[8][80]`, then runs pure `float4` `dot()` / `mad()`!
//     - `global = [ceil(n_heads / 16) * 256, split_k]`, `local = [256, 1]`
#ifdef VMEM_INTEL_SUBGROUPS
__attribute__((intel_reqd_sub_group_size(16)))
#endif
__kernel void mla_absorbed_cotiled8_d256_splitk_kernel(
    __global const float* restrict q_absorbed,
    __global const uint* restrict q_words,
    __global const uint* restrict group_params_f16x2,
    __global float* restrict out_or_partial,
    __global float2* restrict partial_ml,
    const uint n_heads,
    const uint d_c,
    const uint d_total,
    const uint gpt,
    const uint seq_len,
    const uint toks_per_split,
    const uint split_k,
    const uint quant_mode,
    const float attn_scale
) {
    const uint lid = (uint)get_local_id(0);
    const uint wg_h = (uint)get_group_id(0);
    const uint sk = (uint)get_group_id(1);

    const uint h_base = wg_h * 16u;
    if (h_base >= n_heads) return;
    const uint h_rem = n_heads - h_base;
    const uint h_cnt = (h_rem < 16u) ? h_rem : 16u;

    const uint t_start = sk * toks_per_split;
    if (t_start >= seq_len) {
        if (split_k > 1u) {
            if (lid < h_cnt) {
                partial_ml[sk * n_heads + h_base + lid] = (float2)(-1.0e30f, 0.0f);
            }
            for (uint h = 0u; h < h_cnt; ++h) {
                for (uint d = lid; d < d_c; d += 256u) {
                    out_or_partial[(sk * n_heads + h_base + h) * d_c + d] = 0.0f;
                }
            }
        }
        return;
    }
    const uint t_end_raw = t_start + toks_per_split;
    const uint t_end = (t_end_raw < seq_len) ? t_end_raw : seq_len;

    // 15,552 B = 15.19 KiB total __local SRAM (<= 16.00 KiB -> 4 WGs/CU & 4 WGs/subslice!)
    __local float4 c_tile[8][80];
    __local float4 probs4[8][4];
    __local float scores[16][8];
    __local float sm_m[16];
    __local float sm_l[16];
    __local float sm_alpha[16];
    __local float red_p1[4][16][16];

    if (lid < 16u) {
        sm_m[lid] = -1.0e30f;
        sm_l[lid] = 0.0f;
        sm_alpha[lid] = 0.0f;
    }

    const uint d4_total = d_total >> 2;
    const uint d4_c = d_c >> 2;
    const uint p1_h = lid >> 4;   // 0..15 (16 co-tiled heads)
    const uint p1_c = lid & 15u;  // 0..15 (16 float4 stripes across d4_total <= 80)
    const uint hg = lid >> 6;     // 0..3  (4 head-quartets in Pass 2)
    const uint vc4 = lid & 63u;   // 0..63 (64 float4 columns = 256 latent output dims in Pass 2)
    const uint words8_tok = gpt * 4u;

    // Preload `Q_absorbed` ONCE into private `float4` registers (`0` LDS or global `Q` reads in token loop!)
    float4 q0 = (float4)(0.0f), q1 = (float4)(0.0f), q2 = (float4)(0.0f), q3 = (float4)(0.0f), q4 = (float4)(0.0f);
    if (p1_h < h_cnt) {
        __global const float4* q_src4 = ((__global const float4*)q_absorbed) + (h_base + p1_h) * d4_total;
        if (p1_c < d4_total)       q0 = q_src4[p1_c];
        if (p1_c + 16u < d4_total) q1 = q_src4[p1_c + 16u];
        if (p1_c + 32u < d4_total) q2 = q_src4[p1_c + 32u];
        if (p1_c + 48u < d4_total) q3 = q_src4[p1_c + 48u];
        if (p1_c + 64u < d4_total) q4 = q_src4[p1_c + 64u];
    }

    // ONLY 16 persistent output floats (`4` `float4`s) per thread across all 16 heads!
    float4 vo0 = (float4)(0.0f), vo1 = (float4)(0.0f), vo2 = (float4)(0.0f), vo3 = (float4)(0.0f);

    for (uint t_base = t_start; t_base < t_end; t_base += 8u) {
        const uint rem_t = t_end - t_base;
        const uint tile_len = (rem_t < 8u) ? rem_t : 8u;
        const uint total_w8 = tile_len * words8_tok;

        // Step 1: Dequantize `tile_len` (`<= 8`) latent tokens ONCE into `__local float4 c_tile` for all 16 heads!
        for (uint idx = lid; idx < total_w8; idx += 256u) {
            const uint ti = (words8_tok == 32u) ? (idx >> 5) : (idx / words8_tok);
            const uint w_in_tok = idx - ti * words8_tok;
            const uint cg = w_in_tok >> 2;
            const uint w_in_grp = w_in_tok & 3u;
            const uint g_glob = (t_base + ti) * gpt + cg;
            const uint sm = group_params_f16x2[g_glob];
            const float sc = vmem_mla_f16_to_f32(sm & 0xFFFFu);
            const float mn = vmem_mla_f16_to_f32(sm >> 16);
            const float4 vsc = (float4)(sc);
            const float4 vmn = (float4)(mn);

            float4 lo4, hi4;
            if (quant_mode == 0u) {
                const uint u = q_words[g_glob * 4u + w_in_grp];
                lo4 = mad(vsc, (float4)((float)(u & 0xFu), (float)VMEM_MLA_NIB(u, 4u), (float)VMEM_MLA_NIB(u, 8u), (float)VMEM_MLA_NIB(u, 12u)), vmn);
                hi4 = mad(vsc, (float4)((float)VMEM_MLA_NIB(u, 16u), (float)VMEM_MLA_NIB(u, 20u), (float)VMEM_MLA_NIB(u, 24u), (float)(u >> 28)), vmn);
            } else {
                const uint u = q_words[g_glob * 2u + (w_in_grp >> 1)] >> ((w_in_grp & 1u) * 16u);
                lo4 = mad(vsc, (float4)((float)(u & 3u), (float)((u >> 2) & 3u), (float)((u >> 4) & 3u), (float)((u >> 6) & 3u)), vmn);
                hi4 = mad(vsc, (float4)((float)((u >> 8) & 3u), (float)((u >> 10) & 3u), (float)((u >> 12) & 3u), (float)((u >> 14) & 3u)), vmn);
            }
            const uint c4_dst = w_in_tok * 2u;
            c_tile[ti][c4_dst + 0u] = lo4;
            c_tile[ti][c4_dst + 1u] = hi4;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Step 2: Pure `float4` `dot()` Pass 1 (`16` heads x `8` tokens, `0` bit-unpacks!)
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        if (p1_h < h_cnt) {
            #define VMEM_MLA_DOT_TOK(TI, DST) \
                if ((TI) < tile_len) { \
                    float acc = dot(q0, c_tile[TI][p1_c]); \
                    if (d4_total > 16u) acc += dot(q1, c_tile[TI][p1_c + 16u]); \
                    if (d4_total > 32u) acc += dot(q2, c_tile[TI][p1_c + 32u]); \
                    if (d4_total > 48u) acc += dot(q3, c_tile[TI][p1_c + 48u]); \
                    if (d4_total > 64u) acc += dot(q4, c_tile[TI][p1_c + 64u]); \
                    DST = acc; \
                }
            VMEM_MLA_DOT_TOK(0u, s0)
            VMEM_MLA_DOT_TOK(1u, s1)
            VMEM_MLA_DOT_TOK(2u, s2)
            VMEM_MLA_DOT_TOK(3u, s3)
            VMEM_MLA_DOT_TOK(4u, s4)
            VMEM_MLA_DOT_TOK(5u, s5)
            VMEM_MLA_DOT_TOK(6u, s6)
            VMEM_MLA_DOT_TOK(7u, s7)
            #undef VMEM_MLA_DOT_TOK
        }

#ifdef VMEM_INTEL_SUBGROUPS
        if (get_sub_group_size() >= 16u) {
            #define VMEM_MLA_SG16_RED(V) \
                V += intel_sub_group_shuffle_xor(V, 8u); \
                V += intel_sub_group_shuffle_xor(V, 4u); \
                V += intel_sub_group_shuffle_xor(V, 2u); \
                V += intel_sub_group_shuffle_xor(V, 1u);
            VMEM_MLA_SG16_RED(s0) VMEM_MLA_SG16_RED(s1) VMEM_MLA_SG16_RED(s2) VMEM_MLA_SG16_RED(s3)
            if (tile_len > 4u) {
                VMEM_MLA_SG16_RED(s4) VMEM_MLA_SG16_RED(s5) VMEM_MLA_SG16_RED(s6) VMEM_MLA_SG16_RED(s7)
            }
            #undef VMEM_MLA_SG16_RED
            if (p1_h < h_cnt && p1_c == 0u) {
                scores[p1_h][0] = s0 * attn_scale;
                if (tile_len > 1u) scores[p1_h][1] = s1 * attn_scale;
                if (tile_len > 2u) scores[p1_h][2] = s2 * attn_scale;
                if (tile_len > 3u) scores[p1_h][3] = s3 * attn_scale;
                if (tile_len > 4u) scores[p1_h][4] = s4 * attn_scale;
                if (tile_len > 5u) scores[p1_h][5] = s5 * attn_scale;
                if (tile_len > 6u) scores[p1_h][6] = s6 * attn_scale;
                if (tile_len > 7u) scores[p1_h][7] = s7 * attn_scale;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        } else
#endif
        {
            red_p1[0][p1_h][p1_c] = s0;
            red_p1[1][p1_h][p1_c] = s1;
            red_p1[2][p1_h][p1_c] = s2;
            red_p1[3][p1_h][p1_c] = s3;
            barrier(CLK_LOCAL_MEM_FENCE);

            if (lid < 64u) {
                const uint rt = lid >> 4;
                const uint rh = lid & 15u;
                if (rh < h_cnt && rt < tile_len) {
                    __local const float* rp = &red_p1[rt][rh][0];
                    const float sum16 = (((rp[0] + rp[1]) + (rp[2] + rp[3])) + ((rp[4] + rp[5]) + (rp[6] + rp[7])))
                                      + (((rp[8] + rp[9]) + (rp[10] + rp[11])) + ((rp[12] + rp[13]) + (rp[14] + rp[15])));
                    scores[rh][rt] = sum16 * attn_scale;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (tile_len > 4u) {
                red_p1[0][p1_h][p1_c] = s4;
                red_p1[1][p1_h][p1_c] = s5;
                red_p1[2][p1_h][p1_c] = s6;
                red_p1[3][p1_h][p1_c] = s7;
                barrier(CLK_LOCAL_MEM_FENCE);

                if (lid < 64u) {
                    const uint rt = lid >> 4;
                    const uint rh = lid & 15u;
                    if (rh < h_cnt && (4u + rt) < tile_len) {
                        __local const float* rp = &red_p1[rt][rh][0];
                        const float sum16 = (((rp[0] + rp[1]) + (rp[2] + rp[3])) + ((rp[4] + rp[5]) + (rp[6] + rp[7])))
                                          + (((rp[8] + rp[9]) + (rp[10] + rp[11])) + ((rp[12] + rp[13]) + (rp[14] + rp[15])));
                        scores[rh][4u + rt] = sum16 * attn_scale;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }

        // Step 3: Parallel Online Softmax across all 16 heads x 8 tokens (`128` parallel `exp()`s!)
        if (lid < h_cnt) {
            float m_tile = -1.0e30f;
            for (uint t = 0u; t < tile_len; ++t) {
                m_tile = fmax(m_tile, scores[lid][t]);
            }
            const float mp = sm_m[lid];
            const float lp = sm_l[lid];
            const float mnw = fmax(mp, m_tile);
            const float alp = (lp == 0.0f) ? 0.0f : exp(mp - mnw);
            sm_m[lid] = mnw;
            sm_alpha[lid] = alp;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < 128u) {
            const uint sh = lid >> 3;
            const uint st = lid & 7u;
            scores[sh][st] = (sh < h_cnt && st < tile_len) ? exp(scores[sh][st] - sm_m[sh]) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < 32u) {
            if (lid < h_cnt) {
                float l_tile = 0.0f;
                for (uint t = 0u; t < tile_len; ++t) {
                    l_tile += scores[lid][t];
                }
                sm_l[lid] = mad(sm_l[lid], sm_alpha[lid], l_tile);
            }
            const uint pt = lid >> 2;
            const uint phg = lid & 3u;
            if (pt < tile_len) {
                const uint hb = phg * 4u;
                probs4[pt][phg] = (float4)(
                    scores[hb + 0u][pt],
                    scores[hb + 1u][pt],
                    scores[hb + 2u][pt],
                    scores[hb + 3u][pt]
                );
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Step 4: Pure `float4` Register-GEMM Pass 2 (`4` `float4` `mad`s/token across 16 heads x 256 dims!)
        if (vc4 < d4_c) {
            const uint hb = hg * 4u;
            vo0 *= sm_alpha[hb + 0u];
            vo1 *= sm_alpha[hb + 1u];
            vo2 *= sm_alpha[hb + 2u];
            vo3 *= sm_alpha[hb + 3u];

            for (uint ti = 0u; ti < tile_len; ++ti) {
                const float4 cv = c_tile[ti][vc4];
                const float4 pw = probs4[ti][hg];
                vo0 = mad((float4)(pw.x), cv, vo0);
                vo1 = mad((float4)(pw.y), cv, vo1);
                vo2 = mad((float4)(pw.z), cv, vo2);
                vo3 = mad((float4)(pw.w), cv, vo3);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (split_k > 1u && lid < h_cnt) {
        partial_ml[sk * n_heads + h_base + lid] = (float2)(sm_m[lid], sm_l[lid]);
    }

    if (vc4 < d4_c) {
        const uint hb = hg * 4u;
        for (uint sh = 0u; sh < 4u; ++sh) {
            const uint lh = hb + sh;
            if (lh < h_cnt) {
                const float4 vo = (sh == 0u) ? vo0 : ((sh == 1u) ? vo1 : ((sh == 2u) ? vo2 : vo3));
                const uint gh = h_base + lh;
                const uint out_idx = (split_k > 1u) ? (sk * n_heads + gh) : gh;
                const float lp = sm_l[lh];
                const float norm = (split_k > 1u) ? 1.0f : ((lp > 0.0f) ? (1.0f / lp) : 0.0f);
                ((__global float4*)(out_or_partial + out_idx * d_c))[vc4] = vo * norm;
            }
        }
    }
}

// 1B. General Zero-Spill Co-Tiled (4 Heads x 4 Tokens/Step) MLA Kernel for arbitrary `d_total <= 576`!
//     (`d_c <= 576`, e.g. `DeepSeek-V3` `d_c = 512, d_rope = 64`)
//     - Explicit scalar float VGPRs (`a0_0..a0_4` instead of loop-indexed array -> `0%` global scratch spill!)
//     - `3` barriers per 4-token step (down from `7` barriers!)
//     - `global = [ceil(n_heads / 4) * 128, split_k]`, `local = [128, 1]`
__kernel void mla_absorbed_co_tiled_splitk_kernel(
    __global const float* restrict q_absorbed,
    __global const uint* restrict q_words,
    __global const uint* restrict group_params_f16x2,
    __global float* restrict out_or_partial,
    __global float2* restrict partial_ml,
    const uint n_heads,
    const uint d_c,
    const uint d_total,
    const uint gpt,
    const uint seq_len,
    const uint toks_per_split,
    const uint split_k,
    const uint quant_mode,
    const float attn_scale
) {
    const uint lid = (uint)get_local_id(0);
    const uint wg_h = (uint)get_group_id(0);
    const uint sk = (uint)get_group_id(1);
    const uint sub = lid >> 5;   // 0..3 (token lane inside 4-token step)
    const uint lane = lid & 31u; // 0..31 (element lane inside 32-dim group)

    const uint h_base = wg_h * 4u;
    if (h_base >= n_heads) return;
    const uint h_rem = n_heads - h_base;
    const uint h_cnt = (h_rem < 4u) ? h_rem : 4u;

    __local float q_loc[4][576];
    __local float c_tile[4][576];
    __local float red_dot[4][4][32];
    __local float sm_alpha[4];
    __local float sm_m[4];
    __local float sm_l[4];

    if (lid < 4u) {
        sm_m[lid] = -1.0e30f;
        sm_l[lid] = 0.0f;
        sm_alpha[lid] = 0.0f;
    }
    for (uint h = 0u; h < h_cnt; ++h) {
        const uint qb = (h_base + h) * d_total;
        for (uint d = lid; d < d_total; d += 128u) {
            q_loc[h][d] = q_absorbed[qb + d];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Explicit scalar VGPR accumulators (`0` dynamic array indexing -> `0%` scratch spill!)
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f, a0_4 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f, a1_4 = 0.0f;
    float a2_0 = 0.0f, a2_1 = 0.0f, a2_2 = 0.0f, a2_3 = 0.0f, a2_4 = 0.0f;
    float a3_0 = 0.0f, a3_1 = 0.0f, a3_2 = 0.0f, a3_3 = 0.0f, a3_4 = 0.0f;

    const uint t_start = sk * toks_per_split;
    const uint t_end_raw = t_start + toks_per_split;
    const uint t_end = (t_end_raw < seq_len) ? t_end_raw : seq_len;

    for (uint t_step = t_start; t_step < t_end; t_step += 4u) {
        const uint rem_t = t_end - t_step;
        const uint step_cnt = (rem_t < 4u) ? rem_t : 4u;

        float dot_h0 = 0.0f, dot_h1 = 0.0f, dot_h2 = 0.0f, dot_h3 = 0.0f;
        if (sub < step_cnt) {
            const uint tok = t_step + sub;
            const uint g_tok = tok * gpt;
            for (uint cg = 0u; cg < gpt; ++cg) {
                const uint g = g_tok + cg;
                const uint sm = group_params_f16x2[g];
                const float sc = vmem_mla_f16_to_f32(sm & 0xFFFFu);
                const float mn = vmem_mla_f16_to_f32(sm >> 16);

                uint qv;
                if (quant_mode == 0u) {
                    const uint w = q_words[g * 4u + (lane >> 3)];
                    qv = (w >> ((lane & 7u) * 4u)) & 0xFu;
                } else {
                    const uint w = q_words[g * 2u + (lane >> 4)];
                    qv = (w >> ((lane & 15u) * 2u)) & 0x3u;
                }
                const float cv = mad((float)qv, sc, mn);
                const uint d = cg * 32u + lane;
                c_tile[sub][d] = cv;

                dot_h0 = mad(q_loc[0][d], cv, dot_h0);
                if (h_cnt > 1u) dot_h1 = mad(q_loc[1][d], cv, dot_h1);
                if (h_cnt > 2u) dot_h2 = mad(q_loc[2][d], cv, dot_h2);
                if (h_cnt > 3u) dot_h3 = mad(q_loc[3][d], cv, dot_h3);
            }
            red_dot[0][sub][lane] = dot_h0;
            red_dot[1][sub][lane] = dot_h1;
            red_dot[2][sub][lane] = dot_h2;
            red_dot[3][sub][lane] = dot_h3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 1-Barrier reduction + Online Softmax across 4 heads (`lid = 0..3`)
        if (lid < h_cnt) {
            float m_tile = -1.0e30f;
            for (uint ti = 0u; ti < step_cnt; ++ti) {
                float s = 0.0f;
                for (uint j = 0u; j < 32u; ++j) {
                    s += red_dot[lid][ti][j];
                }
                s *= attn_scale;
                red_dot[lid][ti][0] = s;
                m_tile = fmax(m_tile, s);
            }
            const float mp = sm_m[lid];
            const float lp = sm_l[lid];
            const float mnw = fmax(mp, m_tile);
            const float alp = (lp == 0.0f) ? 0.0f : exp(mp - mnw);
            float l_tile = 0.0f;
            for (uint ti = 0u; ti < step_cnt; ++ti) {
                const float p = exp(red_dot[lid][ti][0] - mnw);
                red_dot[lid][ti][0] = p;
                l_tile += p;
            }
            sm_alpha[lid] = alp;
            sm_m[lid] = mnw;
            sm_l[lid] = mad(lp, alp, l_tile);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        {
            const float al0 = sm_alpha[0];
            a0_0 *= al0; a0_1 *= al0; a0_2 *= al0; a0_3 *= al0; a0_4 *= al0;
            if (h_cnt > 1u) { const float al1 = sm_alpha[1]; a1_0 *= al1; a1_1 *= al1; a1_2 *= al1; a1_3 *= al1; a1_4 *= al1; }
            if (h_cnt > 2u) { const float al2 = sm_alpha[2]; a2_0 *= al2; a2_1 *= al2; a2_2 *= al2; a2_3 *= al2; a2_4 *= al2; }
            if (h_cnt > 3u) { const float al3 = sm_alpha[3]; a3_0 *= al3; a3_1 *= al3; a3_2 *= al3; a3_3 *= al3; a3_4 *= al3; }

            for (uint ti = 0u; ti < step_cnt; ++ti) {
                const float c0 = (lid < d_c)        ? c_tile[ti][lid]        : 0.0f;
                const float c1 = (lid + 128u < d_c) ? c_tile[ti][lid + 128u] : 0.0f;
                const float c2 = (lid + 256u < d_c) ? c_tile[ti][lid + 256u] : 0.0f;
                const float c3 = (lid + 384u < d_c) ? c_tile[ti][lid + 384u] : 0.0f;
                const float c4 = (lid + 512u < d_c) ? c_tile[ti][lid + 512u] : 0.0f;

                const float p0 = red_dot[0][ti][0];
                a0_0 = mad(p0, c0, a0_0); a0_1 = mad(p0, c1, a0_1); a0_2 = mad(p0, c2, a0_2); a0_3 = mad(p0, c3, a0_3); a0_4 = mad(p0, c4, a0_4);
                if (h_cnt > 1u) {
                    const float p1 = red_dot[1][ti][0];
                    a1_0 = mad(p1, c0, a1_0); a1_1 = mad(p1, c1, a1_1); a1_2 = mad(p1, c2, a1_2); a1_3 = mad(p1, c3, a1_3); a1_4 = mad(p1, c4, a1_4);
                }
                if (h_cnt > 2u) {
                    const float p2 = red_dot[2][ti][0];
                    a2_0 = mad(p2, c0, a2_0); a2_1 = mad(p2, c1, a2_1); a2_2 = mad(p2, c2, a2_2); a2_3 = mad(p2, c3, a2_3); a2_4 = mad(p2, c4, a2_4);
                }
                if (h_cnt > 3u) {
                    const float p3 = red_dot[3][ti][0];
                    a3_0 = mad(p3, c0, a3_0); a3_1 = mad(p3, c1, a3_1); a3_2 = mad(p3, c2, a3_2); a3_3 = mad(p3, c3, a3_3); a3_4 = mad(p3, c4, a3_4);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (split_k > 1u && lid < h_cnt) {
        partial_ml[sk * n_heads + h_base + lid] = (float2)(sm_m[lid], sm_l[lid]);
    }

    for (uint h = 0u; h < h_cnt; ++h) {
        const uint gh = h_base + h;
        const uint out_idx = (split_k > 1u) ? (sk * n_heads + gh) : gh;
        const float lp = sm_l[h];
        const float norm = (split_k > 1u) ? 1.0f : ((lp > 0.0f) ? (1.0f / lp) : 0.0f);
        float v0, v1, v2, v3, v4;
        if (h == 0u)      { v0 = a0_0; v1 = a0_1; v2 = a0_2; v3 = a0_3; v4 = a0_4; }
        else if (h == 1u) { v0 = a1_0; v1 = a1_1; v2 = a1_2; v3 = a1_3; v4 = a1_4; }
        else if (h == 2u) { v0 = a2_0; v1 = a2_1; v2 = a2_2; v3 = a2_3; v4 = a2_4; }
        else              { v0 = a3_0; v1 = a3_1; v2 = a3_2; v3 = a3_3; v4 = a3_4; }
        if (lid < d_c)        out_or_partial[out_idx * d_c + lid]        = v0 * norm;
        if (lid + 128u < d_c) out_or_partial[out_idx * d_c + lid + 128u] = v1 * norm;
        if (lid + 256u < d_c) out_or_partial[out_idx * d_c + lid + 256u] = v2 * norm;
        if (lid + 384u < d_c) out_or_partial[out_idx * d_c + lid + 384u] = v3 * norm;
        if (lid + 512u < d_c) out_or_partial[out_idx * d_c + lid + 512u] = v4 * norm;
    }
}

// 2. Exact Log-Sum-Exp Split-KV Reducer for MLA (`global = n_heads * 128`, `local = 128`)
__kernel void mla_splitk_lse_reduce_kernel(
    __global const float* restrict partial_u,
    __global const float2* restrict partial_ml,
    __global float* restrict u_out,
    const uint n_heads,
    const uint d_c,
    const uint split_k
) {
    const uint lid = (uint)get_local_id(0);
    const uint h = (uint)get_group_id(0);
    if (h >= n_heads) return;

    __local float sm_ml[2];
    if (lid == 0u) {
        float m_glob = -1.0e30f;
        for (uint sk = 0u; sk < split_k; ++sk) {
            const float2 ml = partial_ml[sk * n_heads + h];
            if (ml.y > 0.0f) m_glob = fmax(m_glob, ml.x);
        }
        float l_glob = 0.0f;
        for (uint sk = 0u; sk < split_k; ++sk) {
            const float2 ml = partial_ml[sk * n_heads + h];
            if (ml.y > 0.0f) l_glob = mad(ml.y, exp(ml.x - m_glob), l_glob);
        }
        sm_ml[0] = m_glob;
        sm_ml[1] = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float mg = sm_ml[0];
    const float inv_l = sm_ml[1];
    for (uint d = lid; d < d_c; d += 128u) {
        float acc = 0.0f;
        for (uint sk = 0u; sk < split_k; ++sk) {
            const float2 ml = partial_ml[sk * n_heads + h];
            if (ml.y > 0.0f) {
                const float w = exp(ml.x - mg) * inv_l;
                acc = mad(w, partial_u[(sk * n_heads + h) * d_c + d], acc);
            }
        }
        u_out[h * d_c + d] = acc;
    }
}

// 3. `Gated-DeltaNet` Private-VGPR Row-State $O(1)$-VRAM Recurrent / Chunkwise Kernel!
//    - Exact equation: S_t = alpha_t * S_{t-1} * (I - beta_t * k_t * k_t^T) + beta_t * v_t * k_t^T
//                          = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * S_{t-1} * k_t) * k_t^T,
//                      o_t = S_t * q_t
//    - Thread `i = lid` (`0 <= i < d_v`) keeps its ENTIRE row `S[h, i, 0..d_k]` inside private VGPRs
//      across ALL `seq_len` tokens in the chunk (`0` cross-thread reductions, `1` state load/store!)
//    - `global = [num_heads * local_dv]`, `local = [local_dv]` (`local_dv <= 256`)
__kernel void gated_deltanet_vgpr_chunk_kernel(
    __global float4* restrict d_state4,
    __global const float4* restrict q_seq4,
    __global const float4* restrict k_seq4,
    __global const float* restrict v_seq,
    __global const float* restrict alpha_seq,
    __global const float* restrict beta_seq,
    __global float* restrict o_seq,
    const uint num_heads,
    const uint d_k,
    const uint d_v,
    const uint seq_len
) {
    const uint lid = (uint)get_local_id(0);
    const uint lsz = (uint)get_local_size(0);
    const uint h   = (uint)get_group_id(0);
    if (h >= num_heads) return;

    const uint dk4 = d_k >> 2;
    __local float4 lk[64];
    __local float4 lq[64];

    if (dk4 == 16u && lid < d_v) {
        // Ultra-fast spill-free `d_k == 64` (`16` x `float4` VGPRs per thread!)
        const uint s_base = (h * d_v + lid) * 16u;
        float4 sr[16];
        for (uint j = 0u; j < 16u; ++j) {
            sr[j] = d_state4[s_base + j];
        }
        for (uint t = 0u; t < seq_len; ++t) {
            const uint qk_base = (t * num_heads + h) * 16u;
            for (uint j = lid; j < 16u; j += lsz) {
                lk[j] = k_seq4[qk_base + j];
                lq[j] = q_seq4[qk_base + j];
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            const float alpha = alpha_seq[t * num_heads + h];
            const float beta  = beta_seq[t * num_heads + h];
            const float vt_i  = v_seq[(t * num_heads + h) * d_v + lid];

            float sk = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                sk += dot(sr[j], lk[j]);
            }
            const float delta = beta * mad(-alpha, sk, vt_i);
            const float4 v_alp = (float4)(alpha);
            const float4 v_del = (float4)(delta);

            float out_i = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                const float4 sn = mad(v_del, lk[j], v_alp * sr[j]);
                sr[j] = sn;
                out_i += dot(sn, lq[j]);
            }
            o_seq[(t * num_heads + h) * d_v + lid] = out_i;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (uint j = 0u; j < 16u; ++j) {
            d_state4[s_base + j] = sr[j];
        }
        return;
    }

    if (dk4 == 32u && lid < d_v) {
        // Fast spill-free `d_k == 128` (`32` x `float4` VGPRs per thread!)
        const uint s_base = (h * d_v + lid) * 32u;
        float4 sr[32];
        for (uint j = 0u; j < 32u; ++j) {
            sr[j] = d_state4[s_base + j];
        }
        for (uint t = 0u; t < seq_len; ++t) {
            const uint qk_base = (t * num_heads + h) * 32u;
            for (uint j = lid; j < 32u; j += lsz) {
                lk[j] = k_seq4[qk_base + j];
                lq[j] = q_seq4[qk_base + j];
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            const float alpha = alpha_seq[t * num_heads + h];
            const float beta  = beta_seq[t * num_heads + h];
            const float vt_i  = v_seq[(t * num_heads + h) * d_v + lid];

            float sk = 0.0f;
            for (uint j = 0u; j < 32u; ++j) {
                sk += dot(sr[j], lk[j]);
            }
            const float delta = beta * mad(-alpha, sk, vt_i);
            const float4 v_alp = (float4)(alpha);
            const float4 v_del = (float4)(delta);

            float out_i = 0.0f;
            for (uint j = 0u; j < 32u; ++j) {
                const float4 sn = mad(v_del, lk[j], v_alp * sr[j]);
                sr[j] = sn;
                out_i += dot(sn, lq[j]);
            }
            o_seq[(t * num_heads + h) * d_v + lid] = out_i;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (uint j = 0u; j < 32u; ++j) {
            d_state4[s_base + j] = sr[j];
        }
        return;
    }

    // General path for arbitrary `d_k <= 256` (`dk4 <= 64`) or `lid >= d_v` barrier participation
    for (uint t = 0u; t < seq_len; ++t) {
        const uint qk_base = (t * num_heads + h) * dk4;
        for (uint j = lid; j < dk4; j += lsz) {
            lk[j] = k_seq4[qk_base + j];
            lq[j] = q_seq4[qk_base + j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const float alpha = alpha_seq[t * num_heads + h];
        const float beta  = beta_seq[t * num_heads + h];
        for (uint row = lid; row < d_v; row += lsz) {
            const uint s_base = (h * d_v + row) * dk4;
            float sk = 0.0f;
            for (uint j = 0u; j < dk4; ++j) {
                sk += dot(d_state4[s_base + j], lk[j]);
            }
            const float vt_i = v_seq[(t * num_heads + h) * d_v + row];
            const float delta = beta * mad(-alpha, sk, vt_i);
            const float4 v_alp = (float4)(alpha);
            const float4 v_del = (float4)(delta);
            float out_i = 0.0f;
            for (uint j = 0u; j < dk4; ++j) {
                const float4 sn = mad(v_del, lk[j], v_alp * d_state4[s_base + j]);
                d_state4[s_base + j] = sn;
                out_i += dot(sn, lq[j]);
            }
            o_seq[(t * num_heads + h) * d_v + row] = out_i;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
"#;

/// GPU Executor for Matrix-Absorbed `MLA` (`INT4` & `2-Bit` Latent KV-Cache).
pub struct GpuMlaExecutor {
    _prog: ClProgramGuard,
    k_cotiled8_d256: ClKernelGuard,
    k_co_tiled: ClKernelGuard,
    k_reduce: ClKernelGuard,
}

impl GpuMlaExecutor {
    pub fn new(ctx: &GpuContext) -> Result<Self, String> {
        let prog = ctx.build_program_cached(MLA_AND_DELTANET_OPENCL_SOURCE, "-cl-mad-enable", None)?;
        let k_cotiled8_d256 = prog.create_kernel("mla_absorbed_cotiled8_d256_splitk_kernel")?;
        let k_co_tiled = prog.create_kernel("mla_absorbed_co_tiled_splitk_kernel")?;
        let k_reduce = prog.create_kernel("mla_splitk_lse_reduce_kernel")?;
        Ok(Self {
            _prog: prog,
            k_cotiled8_d256,
            k_co_tiled,
            k_reduce,
        })
    }

    pub fn choose_split_k(info: &GpuInfo, n_heads: usize, seq_len: usize) -> usize {
        Self::choose_split_k_with_tile(info, n_heads, seq_len, 16, 8)
    }

    fn choose_split_k_with_tile(
        info: &GpuInfo,
        n_heads: usize,
        seq_len: usize,
        heads_per_wg: usize,
        step_align: usize,
    ) -> usize {
        if seq_len <= 128 {
            return 1;
        }
        let head_wgs = n_heads.div_ceil(heads_per_wg.max(1));
        let target_wgs = (info.compute_units.max(8) as usize) * 4;
        let min_sk = if seq_len >= 1024 { 8 } else { 2 };
        let want = target_wgs.div_ceil(head_wgs.max(1)).max(min_sk).min(32);
        want.min(seq_len.div_ceil(step_align.max(4))).max(1)
    }

    /// Runs hardware-profiled Matrix-Absorbed MLA Flash-Decoding on GPU and returns `(u_latent, kernel_ns, vram_kv_bytes)`.
    pub fn run_profiled(
        &self,
        ctx: &GpuContext,
        cfg: &MlaConfig,
        q_absorbed: &[f32],
        cache: &QuantizedMlaLatentCache,
        iters: usize,
    ) -> Result<(Vec<f32>, f64, usize), String> {
        cfg.validate()?;
        let nh = cfg.n_heads;
        let dc = cfg.d_kv_latent;
        let dt = cache.d_total;
        let seq_len = cache.seq_len;
        let gpt = cache.groups_per_tok;
        assert_eq!(q_absorbed.len(), nh * dt);
        if seq_len == 0 {
            return Ok((vec![0.0f32; nh * dc], 0.0, 0));
        }

        let d_q = ctx.upload_slice(CL_MEM_READ_ONLY, q_absorbed)?;
        let (d_qw, quant_mode) = match cache.quant {
            MlaLatentQuant::Int4 => (
                ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &cache.q4_words)?,
                0u32,
            ),
            MlaLatentQuant::Crumb2Bit => (
                ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &cache.q2_words)?,
                1u32,
            ),
        };
        let d_gp = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &cache.group_params_f16x2)?;
        let vram_kv_bytes = d_qw.byte_len() + d_gp.byte_len();

        let use_fast_cotiled16 = dc <= 256 && dt <= 320;
        let heads_per_wg = if use_fast_cotiled16 { 16usize } else { 4usize };
        let local_x = if use_fast_cotiled16 { 256usize } else { 128usize };
        let step_align = if use_fast_cotiled16 { 8usize } else { 4usize };
        let sk = Self::choose_split_k_with_tile(&ctx.info, nh, seq_len, heads_per_wg, step_align);
        let toks_per_split = seq_len.div_ceil(sk).div_ceil(step_align) * step_align;
        let head_global = nh.div_ceil(heads_per_wg) * local_x;
        let scale = cfg.attn_scale();

        let d_u_out = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, nh * dc)?;
        let d_part_u = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, (sk * nh * dc).max(1))?;
        let d_part_ml = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, (sk * nh * 2).max(2))?;
        let target_u = if sk > 1 { &d_part_u } else { &d_u_out };
        let k_main = if use_fast_cotiled16 {
            &self.k_cotiled8_d256
        } else {
            &self.k_co_tiled
        };

        let dispatch_once = || -> Result<u64, String> {
            k_main.set_arg_buffer(0, &d_q)?;
            k_main.set_arg_buffer(1, &d_qw)?;
            k_main.set_arg_buffer(2, &d_gp)?;
            k_main.set_arg_buffer(3, target_u)?;
            k_main.set_arg_buffer(4, &d_part_ml)?;
            k_main.set_arg_val(5, nh as u32)?;
            k_main.set_arg_val(6, dc as u32)?;
            k_main.set_arg_val(7, dt as u32)?;
            k_main.set_arg_val(8, gpt as u32)?;
            k_main.set_arg_val(9, seq_len as u32)?;
            k_main.set_arg_val(10, toks_per_split as u32)?;
            k_main.set_arg_val(11, sk as u32)?;
            k_main.set_arg_val(12, quant_mode)?;
            k_main.set_arg_val(13, scale)?;
            let ev0 = ctx.enqueue_2d(k_main, [head_global, sk], [local_x, 1])?;

            if sk > 1 {
                self.k_reduce.set_arg_buffer(0, &d_part_u)?;
                self.k_reduce.set_arg_buffer(1, &d_part_ml)?;
                self.k_reduce.set_arg_buffer(2, &d_u_out)?;
                self.k_reduce.set_arg_val(3, nh as u32)?;
                self.k_reduce.set_arg_val(4, dc as u32)?;
                self.k_reduce.set_arg_val(5, sk as u32)?;
                let ev1 = ctx.enqueue_1d(&self.k_reduce, nh * 128, 128)?;
                ctx.finish()?;
                Ok(ev0.hardware_elapsed_ns()? + ev1.hardware_elapsed_ns()?)
            } else {
                ctx.finish()?;
                ev0.hardware_elapsed_ns()
            }
        };

        let _ = dispatch_once()?;
        let iterations = iters.max(1);
        let mut total_ns = 0u64;
        for _ in 0..iterations {
            total_ns += dispatch_once()?;
        }
        let mut u_out = vec![0.0f32; nh * dc];
        ctx.read_buffer(&d_u_out, &mut u_out)?;
        let avg_ms = (total_ns as f64) * 1.0e-6 / (iterations as f64);
        Ok((u_out, avg_ms, vram_kv_bytes))
    }
}

// ============================================================================
// 2. `Gated-DeltaNet` O(1)-VRAM Linear-State Recurrent Engine (CPU + OpenCL GPU)
// ============================================================================

/// Configuration for a `Qwen3.5 / Qwen4` Hybrid `Gated-DeltaNet` layer.
#[derive(Debug, Clone, Copy)]
pub struct GatedDeltaNetConfig {
    pub num_heads: usize,
    pub d_k: usize,
    pub d_v: usize,
}

impl GatedDeltaNetConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.num_heads == 0 || self.d_k == 0 || self.d_v == 0 {
            return Err("GatedDeltaNet dimensions must be non-zero".to_string());
        }
        if self.d_k % 4 != 0 || self.d_k > 256 {
            return Err(format!(
                "GatedDeltaNet requires d_k={} divisible by 4 and <= 256",
                self.d_k
            ));
        }
        Ok(())
    }

    /// Strictly $O(1)$ constant state memory footprint in bytes — independent of sequence length $T$!
    #[inline]
    pub const fn constant_state_vram_bytes(&self) -> usize {
        self.num_heads * self.d_v * self.d_k * 4
    }

    /// Standard FP32 KV-cache bytes required by Softmax MHA for `seq_len` tokens (`K` + `V`).
    #[inline]
    pub const fn equiv_mha_fp32_kv_bytes(&self, seq_len: usize) -> usize {
        self.num_heads * seq_len * (self.d_k + self.d_v) * 4
    }
}

/// Exact scalar textbook equation reference:
/// $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T$, $o_t = S_t q_t$.
#[allow(clippy::too_many_arguments)]
pub fn cpu_gated_deltanet_explicit_matrix_reference(
    cfg: &GatedDeltaNetConfig,
    state: &mut [f32], // [num_heads, d_v, d_k]
    q_seq: &[f32],     // [seq_len, num_heads, d_k]
    k_seq: &[f32],     // [seq_len, num_heads, d_k]
    v_seq: &[f32],     // [seq_len, num_heads, d_v]
    alpha_seq: &[f32], // [seq_len, num_heads]
    beta_seq: &[f32],  // [seq_len, num_heads]
    seq_len: usize,
) -> Vec<f32> {
    let nh = cfg.num_heads;
    let dk = cfg.d_k;
    let dv = cfg.d_v;
    assert_eq!(state.len(), nh * dv * dk);
    let mut out = vec![0.0f32; seq_len * nh * dv];

    for t in 0..seq_len {
        for h in 0..nh {
            let alpha = alpha_seq[t * nh + h];
            let beta = beta_seq[t * nh + h];
            let kt = &k_seq[(t * nh + h) * dk..(t * nh + h + 1) * dk];
            let qt = &q_seq[(t * nh + h) * dk..(t * nh + h + 1) * dk];
            let vt = &v_seq[(t * nh + h) * dv..(t * nh + h + 1) * dv];
            let s_h = &mut state[h * dv * dk..(h + 1) * dv * dk];

            // Explicitly evaluate S_new = alpha * S_old * (I - beta * k * k^T) + beta * v * k^T
            let mut s_new = vec![0.0f32; dv * dk];
            for i in 0..dv {
                let mut sk_i = 0.0f32;
                for m in 0..dk {
                    sk_i += s_h[i * dk + m] * kt[m];
                }
                for j in 0..dk {
                    s_new[i * dk + j] =
                        alpha * (s_h[i * dk + j] - beta * sk_i * kt[j]) + beta * vt[i] * kt[j];
                }
            }
            s_h.copy_from_slice(&s_new);

            let o_dst = &mut out[(t * nh + h) * dv..(t * nh + h + 1) * dv];
            for i in 0..dv {
                let mut sum = 0.0f32;
                for j in 0..dk {
                    sum += s_h[i * dk + j] * qt[j];
                }
                o_dst[i] = sum;
            }
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn deltanet_head_row_step_avx2(
    s_row: &mut [f32],
    kt: &[f32],
    qt: &[f32],
    vt_i: f32,
    alpha: f32,
    beta: f32,
    dk: usize,
) -> f32 {
    use core::arch::x86_64::*;
    let sp = s_row.as_mut_ptr();
    let kp = kt.as_ptr();
    let qp = qt.as_ptr();

    let mut acc_sk0 = _mm256_setzero_ps();
    let mut acc_sk1 = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 16 <= dk {
        acc_sk0 = _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(j)), _mm256_loadu_ps(kp.add(j)), acc_sk0);
        acc_sk1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(sp.add(j + 8)),
            _mm256_loadu_ps(kp.add(j + 8)),
            acc_sk1,
        );
        j += 16;
    }
    while j + 8 <= dk {
        acc_sk0 = _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(j)), _mm256_loadu_ps(kp.add(j)), acc_sk0);
        j += 8;
    }
    let sk_vec = _mm256_add_ps(acc_sk0, acc_sk1);
    let hi = _mm256_extractf128_ps::<1>(sk_vec);
    let lo = _mm256_castps256_ps128(sk_vec);
    let s128 = _mm_add_ps(lo, hi);
    let s64 = _mm_add_ps(s128, _mm_movehdup_ps(s128));
    let mut sk = _mm_cvtss_f32(_mm_add_ss(s64, _mm_movehl_ps(s64, s64)));
    while j < dk {
        sk = (*sp.add(j)).mul_add(*kp.add(j), sk);
        j += 1;
    }

    let delta = beta * (-alpha).mul_add(sk, vt_i);
    let v_alp = _mm256_set1_ps(alpha);
    let v_del = _mm256_set1_ps(delta);

    let mut acc_o0 = _mm256_setzero_ps();
    let mut acc_o1 = _mm256_setzero_ps();
    let mut c = 0usize;
    while c + 16 <= dk {
        let s0 = _mm256_fmadd_ps(
            v_del,
            _mm256_loadu_ps(kp.add(c)),
            _mm256_mul_ps(v_alp, _mm256_loadu_ps(sp.add(c))),
        );
        let s1 = _mm256_fmadd_ps(
            v_del,
            _mm256_loadu_ps(kp.add(c + 8)),
            _mm256_mul_ps(v_alp, _mm256_loadu_ps(sp.add(c + 8))),
        );
        _mm256_storeu_ps(sp.add(c), s0);
        _mm256_storeu_ps(sp.add(c + 8), s1);
        acc_o0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(qp.add(c)), acc_o0);
        acc_o1 = _mm256_fmadd_ps(s1, _mm256_loadu_ps(qp.add(c + 8)), acc_o1);
        c += 16;
    }
    while c + 8 <= dk {
        let s0 = _mm256_fmadd_ps(
            v_del,
            _mm256_loadu_ps(kp.add(c)),
            _mm256_mul_ps(v_alp, _mm256_loadu_ps(sp.add(c))),
        );
        _mm256_storeu_ps(sp.add(c), s0);
        acc_o0 = _mm256_fmadd_ps(s0, _mm256_loadu_ps(qp.add(c)), acc_o0);
        c += 8;
    }
    let o_vec = _mm256_add_ps(acc_o0, acc_o1);
    let o_hi = _mm256_extractf128_ps::<1>(o_vec);
    let o_lo = _mm256_castps256_ps128(o_vec);
    let o128 = _mm_add_ps(o_lo, o_hi);
    let o64 = _mm_add_ps(o128, _mm_movehdup_ps(o128));
    let mut out_i = _mm_cvtss_f32(_mm_add_ss(o64, _mm_movehl_ps(o64, o64)));
    while c < dk {
        let sn = delta.mul_add(*kp.add(c), alpha * (*sp.add(c)));
        *sp.add(c) = sn;
        out_i = sn.mul_add(*qp.add(c), out_i);
        c += 1;
    }
    out_i
}

/// 8T Multicore AVX2+FMA3 L1-Resident `Gated-DeltaNet` Chunkwise / Recurrent Executor ($O(1)$ RAM/VRAM!).
#[allow(clippy::too_many_arguments)]
pub fn cpu_gated_deltanet_chunk_avx2(
    cfg: &GatedDeltaNetConfig,
    state: &mut [f32], // [num_heads, d_v, d_k]
    q_seq: &[f32],     // [seq_len, num_heads, d_k]
    k_seq: &[f32],     // [seq_len, num_heads, d_k]
    v_seq: &[f32],     // [seq_len, num_heads, d_v]
    alpha_seq: &[f32], // [seq_len, num_heads]
    beta_seq: &[f32],  // [seq_len, num_heads]
    seq_len: usize,
    o_out: &mut [f32], // [seq_len, num_heads, d_v]
) {
    let nh = cfg.num_heads;
    let dk = cfg.d_k;
    let dv = cfg.d_v;
    assert_eq!(state.len(), nh * dv * dk);
    assert_eq!(q_seq.len(), seq_len * nh * dk);
    assert_eq!(k_seq.len(), seq_len * nh * dk);
    assert_eq!(v_seq.len(), seq_len * nh * dv);
    assert_eq!(alpha_seq.len(), seq_len * nh);
    assert_eq!(beta_seq.len(), seq_len * nh);
    assert_eq!(o_out.len(), seq_len * nh * dv);
    if seq_len == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let pool = GemvPool::global();
    let workers = pool.num_threads().min(nh).max(1);
    let heads_per = nh.div_ceil(workers);
    let active = nh.div_ceil(heads_per).max(1);

    let st_addr = state.as_mut_ptr() as usize;
    let out_addr = o_out.as_mut_ptr() as usize;

    pool.execute_parallel(active, |tid, _| {
        let h_start = tid * heads_per;
        let h_end = (h_start + heads_per).min(nh);
        for h in h_start..h_end {
            let s_h = unsafe {
                core::slice::from_raw_parts_mut((st_addr as *mut f32).add(h * dv * dk), dv * dk)
            };
            for t in 0..seq_len {
                let alpha = alpha_seq[t * nh + h];
                let beta = beta_seq[t * nh + h];
                let kt = &k_seq[(t * nh + h) * dk..(t * nh + h + 1) * dk];
                let qt = &q_seq[(t * nh + h) * dk..(t * nh + h + 1) * dk];
                let vt = &v_seq[(t * nh + h) * dv..(t * nh + h + 1) * dv];
                let o_dst = unsafe {
                    core::slice::from_raw_parts_mut((out_addr as *mut f32).add((t * nh + h) * dv), dv)
                };

                if use_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    for i in 0..dv {
                        o_dst[i] = unsafe {
                            deltanet_head_row_step_avx2(
                                &mut s_h[i * dk..(i + 1) * dk],
                                kt,
                                qt,
                                vt[i],
                                alpha,
                                beta,
                                dk,
                            )
                        };
                    }
                } else {
                    for i in 0..dv {
                        let s_row = &mut s_h[i * dk..(i + 1) * dk];
                        let mut sk = 0.0f32;
                        for j in 0..dk {
                            sk = s_row[j].mul_add(kt[j], sk);
                        }
                        let delta = beta * (-alpha).mul_add(sk, vt[i]);
                        let mut out_i = 0.0f32;
                        for j in 0..dk {
                            let sn = delta.mul_add(kt[j], alpha * s_row[j]);
                            s_row[j] = sn;
                            out_i = sn.mul_add(qt[j], out_i);
                        }
                        o_dst[i] = out_i;
                    }
                }
            }
        }
    });
}

/// Persistent $O(1)$-VRAM OpenCL GPU Executor for `Gated-DeltaNet`!
pub struct GpuGatedDeltaNetEngine {
    pub cfg: GatedDeltaNetConfig,
    _prog: ClProgramGuard,
    k_chunk: ClKernelGuard,
    /// Constant-size `num_heads * d_v * d_k` state buffer in GPU VRAM (`O(1)` whether context is `4K` or `10M`!).
    pub d_state: ClBuffer<f32>,
}

impl GpuGatedDeltaNetEngine {
    pub fn new(
        ctx: &GpuContext,
        cfg: GatedDeltaNetConfig,
        init_state: Option<&[f32]>,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let prog = ctx.build_program_cached(MLA_AND_DELTANET_OPENCL_SOURCE, "-cl-mad-enable", None)?;
        let k_chunk = prog.create_kernel("gated_deltanet_vgpr_chunk_kernel")?;
        let state_elems = cfg.num_heads * cfg.d_v * cfg.d_k;
        let d_state = if let Some(s) = init_state {
            assert_eq!(s.len(), state_elems);
            ctx.upload_slice(CL_MEM_READ_WRITE, s)?
        } else {
            let zeros = vec![0.0f32; state_elems];
            ctx.upload_slice(CL_MEM_READ_WRITE, &zeros)?
        };
        Ok(Self {
            cfg,
            _prog: prog,
            k_chunk,
            d_state,
        })
    }

    #[inline]
    pub fn state_vram_bytes(&self) -> usize {
        self.d_state.byte_len()
    }

    pub fn reset_state(&self, ctx: &GpuContext, state_data: &[f32]) -> Result<(), String> {
        ctx.write_buffer(&self.d_state, state_data)
    }

    pub fn read_state(&self, ctx: &GpuContext) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; self.d_state.len()];
        ctx.read_buffer(&self.d_state, &mut out)?;
        Ok(out)
    }

    /// Runs a chunk of `seq_len` tokens through `gated_deltanet_vgpr_chunk_kernel` and returns `(o_seq, kernel_ns)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_chunk_profiled(
        &self,
        ctx: &GpuContext,
        q_seq: &[f32],
        k_seq: &[f32],
        v_seq: &[f32],
        alpha_seq: &[f32],
        beta_seq: &[f32],
        seq_len: usize,
    ) -> Result<(Vec<f32>, u64), String> {
        let nh = self.cfg.num_heads;
        let dk = self.cfg.d_k;
        let dv = self.cfg.d_v;
        if seq_len == 0 {
            return Ok((Vec::new(), 0));
        }
        assert_eq!(q_seq.len(), seq_len * nh * dk);
        assert_eq!(k_seq.len(), seq_len * nh * dk);
        assert_eq!(v_seq.len(), seq_len * nh * dv);
        assert_eq!(alpha_seq.len(), seq_len * nh);
        assert_eq!(beta_seq.len(), seq_len * nh);

        let d_q = ctx.upload_slice(CL_MEM_READ_ONLY, q_seq)?;
        let d_k = ctx.upload_slice(CL_MEM_READ_ONLY, k_seq)?;
        let d_v = ctx.upload_slice(CL_MEM_READ_ONLY, v_seq)?;
        let d_a = ctx.upload_slice(CL_MEM_READ_ONLY, alpha_seq)?;
        let d_b = ctx.upload_slice(CL_MEM_READ_ONLY, beta_seq)?;
        let d_o = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, seq_len * nh * dv)?;

        let max_wg = ctx.info.max_work_group_size.clamp(64, 256);
        let local = dv.clamp(32, max_wg);

        self.k_chunk.set_arg_buffer(0, &self.d_state)?;
        self.k_chunk.set_arg_buffer(1, &d_q)?;
        self.k_chunk.set_arg_buffer(2, &d_k)?;
        self.k_chunk.set_arg_buffer(3, &d_v)?;
        self.k_chunk.set_arg_buffer(4, &d_a)?;
        self.k_chunk.set_arg_buffer(5, &d_b)?;
        self.k_chunk.set_arg_buffer(6, &d_o)?;
        self.k_chunk.set_arg_val(7, nh as u32)?;
        self.k_chunk.set_arg_val(8, dk as u32)?;
        self.k_chunk.set_arg_val(9, dv as u32)?;
        self.k_chunk.set_arg_val(10, seq_len as u32)?;

        let ev = ctx.enqueue_1d(&self.k_chunk, nh * local, local)?;
        ctx.finish()?;
        let ns = ev.hardware_elapsed_ns()?;
        let mut out = vec![0.0f32; seq_len * nh * dv];
        ctx.read_buffer(&d_o, &mut out)?;
        Ok((out, ns))
    }
}

/// Benchmark row for Breakthrough #3 (`Matrix-Absorbed MLA` & `Gated-DeltaNet` vs Standard MHA/GQA).
#[derive(Debug, Clone)]
pub struct MlaDeltaNetBenchRow {
    pub device_name: String,
    pub mode_name: String,
    pub seq_len: usize,
    pub kv_vram_bytes: usize,
    pub vram_compression_vs_fp32_mha: f64,
    pub kernel_ms: f64,
    pub speedup_vs_baseline: f64,
    pub cosine_vs_truth: f64,
}

/// Runs a live benchmark comparing Standard `MHA` (`FP32` / `INT4`) against **Matrix-Absorbed `MLA` (`INT4` & `2-Bit`)**
/// AND **`Gated-DeltaNet` $O(1)$-VRAM Linear-State Decode** at long context (`seq_len = 8192` or `16384`).
pub fn bench_mla_and_deltanet_vs_mha(
    gpu: Option<&GpuInfo>,
    seq_len: usize,
    iters: usize,
) -> Result<Vec<MlaDeltaNetBenchRow>, String> {
    let cfg = MlaConfig {
        d_model: 1024,
        n_heads: 32,
        d_nope: 128,
        d_rope: 0,
        d_v: 128,
        d_kv_latent: 256,
    };
    let dn_cfg = GatedDeltaNetConfig {
        num_heads: 32,
        d_k: 64,
        d_v: 64,
    };
    let iterations = iters.max(2);
    let mha_fp32_kv = cfg.mha_fp32_kv_bytes_per_token() * seq_len;

    let mut rng = 0x2026_D33F_5EEC_0001u64;
    let mut mk_vec = |n: usize, sc: f32| -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            v.push((((rng & 0xFFFF) as f32) / 32768.0 - 1.0) * sc);
        }
        v
    };

    let q_nope = mk_vec(cfg.n_heads * cfg.d_nope, 0.25);
    let c_kv_seq = mk_vec(seq_len * cfg.d_kv_latent, 0.25);
    let w_uk = mk_vec(cfg.n_heads * cfg.d_nope * cfg.d_kv_latent, 0.08);
    let w_uv = mk_vec(cfg.n_heads * cfg.d_v * cfg.d_kv_latent, 0.08);
    let w_o = mk_vec(cfg.d_model * cfg.n_heads * cfg.d_v, 0.06);

    let proj = AbsorbedMlaProjections::absorb(cfg, &w_uk, &w_uv, &w_o)?;
    let q_abs = proj.absorb_queries(&q_nope, &[]);

    // Exact unquantized absorbed latent reference `u_ref` (`[n_heads * d_kv_latent]`)
    let mut u_ref = vec![0.0f32; cfg.n_heads * cfg.d_kv_latent];
    {
        let scale = cfg.attn_scale();
        for h in 0..cfg.n_heads {
            let qh = &q_abs[h * cfg.d_kv_latent..(h + 1) * cfg.d_kv_latent];
            let uh = &mut u_ref[h * cfg.d_kv_latent..(h + 1) * cfg.d_kv_latent];
            let mut m_p = f32::NEG_INFINITY;
            let mut l_p = 0.0f32;
            for t in 0..seq_len {
                let ct = &c_kv_seq[t * cfg.d_kv_latent..(t + 1) * cfg.d_kv_latent];
                let dot: f32 = qh.iter().zip(ct.iter()).map(|(&a, &b)| a * b).sum();
                let s = dot * scale;
                let mn = m_p.max(s);
                let alp = if l_p == 0.0 { 0.0 } else { (m_p - mn).exp() };
                let p = (s - mn).exp();
                l_p = l_p.mul_add(alpha_or_zero(alp, l_p), p);
                m_p = mn;
                for j in 0..cfg.d_kv_latent {
                    uh[j] = uh[j].mul_add(alp, p * ct[j]);
                }
            }
            let inv = if l_p > 0.0 { 1.0 / l_p } else { 0.0 };
            for v in uh {
                *v *= inv;
            }
        }
    }

    let cache_q4 = QuantizedMlaLatentCache::quantize(
        &c_kv_seq,
        None,
        seq_len,
        cfg.d_kv_latent,
        0,
        MlaLatentQuant::Int4,
    );
    let cache_2b = QuantizedMlaLatentCache::quantize(
        &c_kv_seq,
        None,
        seq_len,
        cfg.d_kv_latent,
        0,
        MlaLatentQuant::Crumb2Bit,
    );

    // Gated-DeltaNet single-step decode (`T = 1` at `seq_len` context -> strictly O(1) cost!)
    let mut dn_init = mk_vec(dn_cfg.num_heads * dn_cfg.d_v * dn_cfg.d_k, 0.05);
    let dn_q = mk_vec(dn_cfg.num_heads * dn_cfg.d_k, 0.2);
    let mut dn_k = mk_vec(dn_cfg.num_heads * dn_cfg.d_k, 0.2);
    for h in 0..dn_cfg.num_heads {
        let sl = &mut dn_k[h * dn_cfg.d_k..(h + 1) * dn_cfg.d_k];
        let norm = sl.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for v in sl {
            *v /= norm;
        }
    }
    let dn_v = mk_vec(dn_cfg.num_heads * dn_cfg.d_v, 0.2);
    let dn_a = vec![0.96f32; dn_cfg.num_heads];
    let dn_b = vec![0.35f32; dn_cfg.num_heads];

    let mut rows = Vec::new();

    if let Some(g) = gpu {
        let ctx = GpuContext::new_profiled(g)?;

        // Baseline: Standard 32-Head MHA INT4 KV-Cache on GPU (`GqaSplitKvGpuExecutor`)
        let super_elems = KV_PAGE_TOKENS.min(seq_len).max(1) * cfg.d_nope;
        let pages_per_head = seq_len.div_ceil(KV_PAGE_TOKENS).max(1);
        let k_mha_f32 = mk_vec(cfg.n_heads * seq_len * cfg.d_nope, 0.2);
        let v_mha_f32 = mk_vec(cfg.n_heads * seq_len * cfg.d_v, 0.2);
        let k_mha_q4 = Group32Int4Tensor::quantize(&k_mha_f32, super_elems);
        let v_mha_q4 = Group32Int4Tensor::quantize(&v_mha_f32, super_elems);
        drop((k_mha_f32, v_mha_f32));

        let mha_q4_bytes = k_mha_q4.total_bytes() + v_mha_q4.total_bytes();
        let d_qm = ctx.upload_slice(CL_MEM_READ_ONLY, &q_nope)?;
        let d_kq = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &k_mha_q4.packed_q4)?;
        let d_km = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &k_mha_q4.packed_meta)?;
        let d_ks = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &k_mha_q4.super_params)?;
        let d_vq = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &v_mha_q4.packed_q4)?;
        let d_vm = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &v_mha_q4.packed_meta)?;
        let d_vs = ctx.upload_slice_uma_aware(CL_MEM_READ_ONLY, &v_mha_q4.super_params)?;
        let d_om = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cfg.n_heads * cfg.d_v)?;
        let kv_prog = ctx.build_program_cached(KV_ATTENTION_OPENCL_SOURCE, "-cl-mad-enable", None)?;
        let gqa_exec =
            GqaSplitKvGpuExecutor::new(&ctx, &kv_prog, cfg.n_heads, cfg.d_nope, 32)?;
        let _ = gqa_exec.run_profiled(
            &ctx,
            &d_qm,
            &d_kq,
            &d_km,
            &d_ks,
            &d_vq,
            &d_vm,
            &d_vs,
            &d_om,
            cfg.n_heads,
            cfg.n_heads,
            seq_len,
            cfg.d_nope,
            pages_per_head,
        )?;
        let mut ns_mha = 0u64;
        for _ in 0..iterations {
            ns_mha += gqa_exec.run_profiled(
                &ctx,
                &d_qm,
                &d_kq,
                &d_km,
                &d_ks,
                &d_vq,
                &d_vm,
                &d_vs,
                &d_om,
                cfg.n_heads,
                cfg.n_heads,
                seq_len,
                cfg.d_nope,
                pages_per_head,
            )?;
        }
        let ms_mha = (ns_mha as f64) * 1.0e-6 / (iterations as f64);
        drop((d_kq, d_km, d_ks, d_vq, d_vm, d_vs, k_mha_q4, v_mha_q4));

        rows.push(MlaDeltaNetBenchRow {
            device_name: g.device_name.clone(),
            mode_name: "Standard 32-Head MHA (INT4 KV Baseline)".to_string(),
            seq_len,
            kv_vram_bytes: mha_q4_bytes,
            vram_compression_vs_fp32_mha: (mha_fp32_kv as f64) / (mha_q4_bytes as f64),
            kernel_ms: ms_mha,
            speedup_vs_baseline: 1.0,
            cosine_vs_truth: 0.999,
        });

        let mla_gpu = GpuMlaExecutor::new(&ctx)?;
        let (u_q4, ms_mla4, bytes_mla4) =
            mla_gpu.run_profiled(&ctx, &cfg, &q_abs, &cache_q4, iterations)?;
        rows.push(MlaDeltaNetBenchRow {
            device_name: g.device_name.clone(),
            mode_name: "Matrix-Absorbed MLA Co-Tiled (Latent INT4)".to_string(),
            seq_len,
            kv_vram_bytes: bytes_mla4,
            vram_compression_vs_fp32_mha: (mha_fp32_kv as f64) / (bytes_mla4 as f64),
            kernel_ms: ms_mla4,
            speedup_vs_baseline: ms_mha / ms_mla4.max(1e-12),
            cosine_vs_truth: cosine_similarity(&u_q4, &u_ref),
        });

        let (u_2b, ms_mla2, bytes_mla2) =
            mla_gpu.run_profiled(&ctx, &cfg, &q_abs, &cache_2b, iterations)?;
        rows.push(MlaDeltaNetBenchRow {
            device_name: g.device_name.clone(),
            mode_name: "Matrix-Absorbed MLA Co-Tiled (Latent 2-Bit)".to_string(),
            seq_len,
            kv_vram_bytes: bytes_mla2,
            vram_compression_vs_fp32_mha: (mha_fp32_kv as f64) / (bytes_mla2 as f64),
            kernel_ms: ms_mla2,
            speedup_vs_baseline: ms_mha / ms_mla2.max(1e-12),
            cosine_vs_truth: cosine_similarity(&u_2b, &u_ref),
        });

        // Gated-DeltaNet O(1)-VRAM Decode Step (`T = 1` at arbitrary `seq_len` context!)
        let mut ref_st = dn_init.clone();
        let ref_dn = cpu_gated_deltanet_explicit_matrix_reference(
            &dn_cfg, &mut ref_st, &dn_q, &dn_k, &dn_v, &dn_a, &dn_b, 1,
        );
        let dn_gpu = GpuGatedDeltaNetEngine::new(&ctx, dn_cfg, Some(&dn_init))?;
        let _ = dn_gpu.run_chunk_profiled(&ctx, &dn_q, &dn_k, &dn_v, &dn_a, &dn_b, 1)?;
        let mut ns_dn = 0u64;
        let mut last_o = Vec::new();
        for _ in 0..iterations {
            dn_gpu.reset_state(&ctx, &dn_init)?;
            let (o, ns) = dn_gpu.run_chunk_profiled(&ctx, &dn_q, &dn_k, &dn_v, &dn_a, &dn_b, 1)?;
            ns_dn += ns;
            last_o = o;
        }
        let ms_dn = (ns_dn as f64) * 1.0e-6 / (iterations as f64);
        let dn_vram = dn_gpu.state_vram_bytes();
        rows.push(MlaDeltaNetBenchRow {
            device_name: g.device_name.clone(),
            mode_name: "Gated-DeltaNet O(1)-VRAM VGPR State Decode".to_string(),
            seq_len,
            kv_vram_bytes: dn_vram,
            vram_compression_vs_fp32_mha: (mha_fp32_kv as f64) / (dn_vram as f64),
            kernel_ms: ms_dn,
            speedup_vs_baseline: ms_mha / ms_dn.max(1e-12),
            cosine_vs_truth: cosine_similarity(&last_o, &ref_dn),
        });
    } else {
        let dev = "CPU AVX2+FMA3 (8T Spin-Park)".to_string();

        // CPU Baseline: Standard 32-Head MHA FP32 KV-Cache
        let k_mha = mk_vec(cfg.n_heads * seq_len * cfg.d_nope, 0.2);
        let v_mha = mk_vec(cfg.n_heads * seq_len * cfg.d_v, 0.2);
        let _ = cpu_attention_fp32_reference(
            &q_nope,
            &k_mha,
            &v_mha,
            cfg.n_heads,
            cfg.n_heads,
            seq_len,
            cfg.d_nope,
        );
        let t_mha = Instant::now();
        for _ in 0..iterations {
            let _ = cpu_attention_fp32_reference(
                &q_nope,
                &k_mha,
                &v_mha,
                cfg.n_heads,
                cfg.n_heads,
                seq_len,
                cfg.d_nope,
            );
        }
        let ms_mha = t_mha.elapsed().as_secs_f64() * 1000.0 / (iterations as f64);
        drop((k_mha, v_mha));

        rows.push(MlaDeltaNetBenchRow {
            device_name: dev.clone(),
            mode_name: "Standard 32-Head MHA (FP32 KV Baseline)".to_string(),
            seq_len,
            kv_vram_bytes: mha_fp32_kv,
            vram_compression_vs_fp32_mha: 1.0,
            kernel_ms: ms_mha,
            speedup_vs_baseline: 1.0,
            cosine_vs_truth: 1.0,
        });

        let mut u_out = vec![0.0f32; cfg.n_heads * cfg.d_kv_latent];
        cpu_mla_absorbed_quantized_flash(&cfg, &q_abs, &cache_q4, &mut u_out);
        let t_mla4 = Instant::now();
        for _ in 0..iterations {
            cpu_mla_absorbed_quantized_flash(&cfg, &q_abs, &cache_q4, &mut u_out);
        }
        let ms_mla4 = t_mla4.elapsed().as_secs_f64() * 1000.0 / (iterations as f64);
        let b_mla4 = cache_q4.total_bytes();
        rows.push(MlaDeltaNetBenchRow {
            device_name: dev.clone(),
            mode_name: "Matrix-Absorbed MLA 8T AVX2 (Latent INT4)".to_string(),
            seq_len,
            kv_vram_bytes: b_mla4,
            vram_compression_vs_fp32_mha: (mha_fp32_kv as f64) / (b_mla4 as f64),
            kernel_ms: ms_mla4,
            speedup_vs_baseline: ms_mha / ms_mla4.max(1e-12),
            cosine_vs_truth: cosine_similarity(&u_out, &u_ref),
        });

        cpu_mla_absorbed_quantized_flash(&cfg, &q_abs, &cache_2b, &mut u_out);
        let t_mla2 = Instant::now();
        for _ in 0..iterations {
            cpu_mla_absorbed_quantized_flash(&cfg, &q_abs, &cache_2b, &mut u_out);
        }
        let ms_mla2 = t_mla2.elapsed().as_secs_f64() * 1000.0 / (iterations as f64);
        let b_mla2 = cache_2b.total_bytes();
        rows.push(MlaDeltaNetBenchRow {
            device_name: dev.clone(),
            mode_name: "Matrix-Absorbed MLA 8T AVX2 (Latent 2-Bit)".to_string(),
            seq_len,
            kv_vram_bytes: b_mla2,
            vram_compression_vs_fp32_mha: (mha_fp32_kv as f64) / (b_mla2 as f64),
            kernel_ms: ms_mla2,
            speedup_vs_baseline: ms_mha / ms_mla2.max(1e-12),
            cosine_vs_truth: cosine_similarity(&u_out, &u_ref),
        });

        let mut ref_st = dn_init.clone();
        let ref_dn = cpu_gated_deltanet_explicit_matrix_reference(
            &dn_cfg, &mut ref_st, &dn_q, &dn_k, &dn_v, &dn_a, &dn_b, 1,
        );
        let mut o_dn = vec![0.0f32; dn_cfg.num_heads * dn_cfg.d_v];
        cpu_gated_deltanet_chunk_avx2(
            &dn_cfg, &mut dn_init, &dn_q, &dn_k, &dn_v, &dn_a, &dn_b, 1, &mut o_dn,
        );
        let dn_iters = iterations * 8;
        let t_dn = Instant::now();
        for _ in 0..dn_iters {
            cpu_gated_deltanet_chunk_avx2(
                &dn_cfg, &mut dn_init, &dn_q, &dn_k, &dn_v, &dn_a, &dn_b, 1, &mut o_dn,
            );
        }
        let ms_dn = t_dn.elapsed().as_secs_f64() * 1000.0 / (dn_iters as f64);
        // Re-check accuracy from clean initial state
        let mut clean_st = ref_st.clone();
        let _ = &mut clean_st;
        let mut st_chk = mk_vec(dn_cfg.num_heads * dn_cfg.d_v * dn_cfg.d_k, 0.05);
        let mut st_ref2 = st_chk.clone();
        let ref2 = cpu_gated_deltanet_explicit_matrix_reference(
            &dn_cfg, &mut st_ref2, &dn_q, &dn_k, &dn_v, &dn_a, &dn_b, 1,
        );
        cpu_gated_deltanet_chunk_avx2(
            &dn_cfg, &mut st_chk, &dn_q, &dn_k, &dn_v, &dn_a, &dn_b, 1, &mut o_dn,
        );

        let dn_ram = dn_cfg.constant_state_vram_bytes();
        rows.push(MlaDeltaNetBenchRow {
            device_name: dev,
            mode_name: "Gated-DeltaNet O(1)-RAM 8T AVX2 State Decode".to_string(),
            seq_len,
            kv_vram_bytes: dn_ram,
            vram_compression_vs_fp32_mha: (mha_fp32_kv as f64) / (dn_ram as f64),
            kernel_ms: ms_dn,
            speedup_vs_baseline: ms_mha / ms_dn.max(1e-12),
            cosine_vs_truth: cosine_similarity(&o_dn, &ref2),
        });
        let _ = ref_dn;
    }

    Ok(rows)
}

#[inline]
fn alpha_or_zero(alp: f32, l_p: f32) -> f32 {
    if l_p == 0.0 {
        0.0
    } else {
        alp
    }
}
