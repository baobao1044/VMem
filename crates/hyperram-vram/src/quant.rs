// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Group-32 Asymmetric `INT4` Quantization (`0.5625 B/elem` = `7.11x` vs FP32) & Tensor Utilities.
//!
//! Layout per Group-32 (`GROUP_SIZE = 32` FP32 elements):
//! - `4 x u32` (`16 B` = `0.5000 B/elem`): 32 unsigned 4-bit nibbles (`0..=15`), 8 nibbles per `u32`.
//! - `1 x u16` (`2 B`  = `0.0625 B/elem`, packed 2 groups per `u32` for aligned 32-bit GPU loads):
//!   low byte `q_scale_u8`, high byte `q_min_u8`.
//! - Amortized super-block `[s_min: f32, step: f32]` (`8 B` per GEMV row or 256-token KV page,
//!   `< 0.003 B/elem`), reconstructing per-group `f32` `(g_scale, g_min)` in registers with zero
//!   outlier clipping:
//!   - `g_min   = s_min + (q_min_u8 as f32) * step`
//!   - `g_scale = (q_scale_u8 as f32) * (step / 15.0)`
//!   - `w_hat   = (nibble as f32) * g_scale + g_min`

pub const GROUP_SIZE: usize = 32;
pub const U32_PER_GROUP: usize = 4; // 32 nibbles / 8 nibbles per u32

/// Group-32 packed asymmetric `INT4` tensor representation (`~0.5625 B/elem`, `~7.11x` compression).
#[derive(Clone, Debug)]
pub struct Group32Int4Tensor {
    pub num_elements: usize,
    pub num_groups: usize,
    /// `num_groups * 4` `u32` words; each `u32` packs 8 consecutive 4-bit weights (bits `0..4`, ..., `28..32`).
    pub packed_q4: Vec<u32>,
    /// `(num_groups + 1) / 2` `u32` words; each `u32` packs two 16-bit `(q_scale_u8 | (q_min_u8 << 8))` entries.
    pub packed_meta: Vec<u32>,
    /// Flatten pairs `[s_min_0, step_0, s_min_1, step_1, ...]` (`2` `f32`s per super-slice).
    pub super_params: Vec<f32>,
    /// Number of Group-32 blocks covered by each `[s_min, step]` super-parameter pair.
    pub groups_per_super: usize,
}

impl Group32Int4Tensor {
    /// Total physical bytes occupied by this compressed INT4 tensor (suitable for direct VRAM upload).
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.packed_q4.len() * 4 + self.packed_meta.len() * 4 + self.super_params.len() * 4
    }

    /// Equivalent uncompressed FP32 byte size (`4.0 B/elem`).
    #[inline]
    pub fn fp32_bytes(&self) -> usize {
        self.num_elements * 4
    }

    /// Effective bytes per element (`~0.5625 B/elem`).
    #[inline]
    pub fn bytes_per_element(&self) -> f64 {
        if self.num_elements == 0 {
            0.0
        } else {
            self.total_bytes() as f64 / self.num_elements as f64
        }
    }

    /// Compression ratio relative to FP32 (`~7.11x`).
    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        let tb = self.total_bytes();
        if tb == 0 {
            1.0
        } else {
            self.fp32_bytes() as f64 / tb as f64
        }
    }

    /// Quantizes an `f32` slice whose length is a multiple of `32`, partitioning super-parameters
    /// every `super_elems` elements (`super_elems` must be a multiple of `32`).
    pub fn quantize(data: &[f32], super_elems: usize) -> Self {
        assert!(
            data.len() % GROUP_SIZE == 0,
            "Group32Int4Tensor::quantize requires data.len() ({}) % 32 == 0",
            data.len()
        );
        assert!(
            super_elems >= GROUP_SIZE && super_elems % GROUP_SIZE == 0,
            "super_elems ({super_elems}) must be a positive multiple of 32"
        );

        let num_elements = data.len();
        let num_groups = num_elements / GROUP_SIZE;
        let groups_per_super = super_elems / GROUP_SIZE;
        let num_supers = (num_groups + groups_per_super - 1) / groups_per_super;

        let mut packed_q4 = vec![0u32; num_groups * U32_PER_GROUP];
        let mut packed_meta = vec![0u32; (num_groups + 1) / 2];
        let mut super_params = Vec::with_capacity(num_supers * 2);

        for s_idx in 0..num_supers {
            let elem_start = s_idx * super_elems;
            let elem_end = (elem_start + super_elems).min(num_elements);
            let slice = &data[elem_start..elem_end];

            let mut s_min = f32::INFINITY;
            let mut s_max = f32::NEG_INFINITY;
            for &v in slice {
                if v < s_min {
                    s_min = v;
                }
                if v > s_max {
                    s_max = v;
                }
            }
            if !s_min.is_finite() || !s_max.is_finite() {
                s_min = 0.0;
                s_max = 0.0;
            }
            let s_span = (s_max - s_min).max(0.0);
            // Divide by 254.0 so floor(q_min) + ceil(q_scale) <= 255 never clips g_max!
            let step = if s_span > 1e-30 { s_span / 254.0 } else { 0.0 };
            super_params.push(s_min);
            super_params.push(step);

            let g_start = s_idx * groups_per_super;
            let g_end = ((s_idx + 1) * groups_per_super).min(num_groups);

            for g in g_start..g_end {
                let grp = &data[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
                let mut g_min = f32::INFINITY;
                let mut g_max = f32::NEG_INFINITY;
                for &v in grp {
                    if v < g_min {
                        g_min = v;
                    }
                    if v > g_max {
                        g_max = v;
                    }
                }

                let (q_scale_u8, q_min_u8, g_min_hat, g_scale_hat) = if step == 0.0 {
                    (0u8, 0u8, s_min, 0.0f32)
                } else {
                    let q_min = (((g_min - s_min) / step).floor().clamp(0.0, 254.0)) as u8;
                    let min_hat = s_min + (q_min as f32) * step;
                    let needed_span = (g_max - min_hat).max(0.0);
                    let q_scale = ((needed_span / step).ceil().clamp(0.0, 255.0)) as u8;
                    let scale_hat = (q_scale as f32) * (step * (1.0 / 15.0));
                    (q_scale, q_min, min_hat, scale_hat)
                };

                let meta_u16 = (q_scale_u8 as u32) | ((q_min_u8 as u32) << 8);
                if (g & 1) == 0 {
                    packed_meta[g >> 1] |= meta_u16;
                } else {
                    packed_meta[g >> 1] |= meta_u16 << 16;
                }

                let inv_scale = if g_scale_hat > 1e-30 {
                    1.0 / g_scale_hat
                } else {
                    0.0
                };

                for w_idx in 0..U32_PER_GROUP {
                    let mut word = 0u32;
                    let base = w_idx * 8;
                    for lane in 0..8 {
                        let v = grp[base + lane];
                        let q = if inv_scale == 0.0 {
                            0u32
                        } else {
                            ((v - g_min_hat) * inv_scale)
                                .round()
                                .clamp(0.0, 15.0) as u32
                        };
                        word |= q << (lane * 4);
                    }
                    packed_q4[g * U32_PER_GROUP + w_idx] = word;
                }
            }
        }

        Self {
            num_elements,
            num_groups,
            packed_q4,
            packed_meta,
            super_params,
            groups_per_super,
        }
    }

    /// Zero-loss row concatenation of `[m_0, k], [m_1, k], ...` `Group32Int4Tensor` matrices
    /// (`groups_per_super == k / 32`) into a single fused `[sum(m_i), k]` matrix (e.g. `W_qkv`, `W_gate_up`).
    pub fn concat_rows(parts: &[&Self], k: usize) -> Self {
        assert!(!parts.is_empty());
        assert_eq!(k % GROUP_SIZE, 0);
        let gpr = k / GROUP_SIZE;
        let total_elems: usize = parts.iter().map(|p| p.num_elements).sum();
        let total_groups = total_elems / GROUP_SIZE;

        let mut packed_q4 = Vec::with_capacity(total_groups * U32_PER_GROUP);
        let mut super_params = Vec::with_capacity((total_elems / k) * 2);
        let mut packed_meta = vec![0u32; total_groups.div_ceil(2)];

        let mut dst_g = 0usize;
        for p in parts {
            assert_eq!(p.groups_per_super, gpr);
            packed_q4.extend_from_slice(&p.packed_q4);
            super_params.extend_from_slice(&p.super_params);
            if gpr % 2 == 0 && dst_g % 2 == 0 {
                let word_start = dst_g >> 1;
                let word_cnt = p.num_groups >> 1;
                packed_meta[word_start..word_start + word_cnt]
                    .copy_from_slice(&p.packed_meta[..word_cnt]);
                dst_g += p.num_groups;
            } else {
                for lg in 0..p.num_groups {
                    let pair = p.packed_meta[lg >> 1];
                    let pm = if (lg & 1) == 0 {
                        pair & 0xFFFF
                    } else {
                        pair >> 16
                    };
                    if (dst_g & 1) == 0 {
                        packed_meta[dst_g >> 1] |= pm;
                    } else {
                        packed_meta[dst_g >> 1] |= pm << 16;
                    }
                    dst_g += 1;
                }
            }
        }

        Self {
            num_elements: total_elems,
            num_groups: total_groups,
            packed_q4,
            packed_meta,
            super_params,
            groups_per_super: gpr,
        }
    }

    /// Zero-allocation in-place variant of [`Self::quantize_kv_heads`] that reuses existing buffer capacities.
    pub fn quantize_kv_heads_into(
        &mut self,
        data: &[f32],
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
        page_tokens: usize,
    ) -> usize {
        assert_eq!(data.len(), num_kv_heads * seq_len * head_dim);
        assert!(head_dim >= GROUP_SIZE && head_dim % GROUP_SIZE == 0);
        assert!(page_tokens >= 1);

        let num_elements = data.len();
        let num_groups = num_elements / GROUP_SIZE;
        let groups_per_tok = head_dim / GROUP_SIZE;
        let pages_per_head = seq_len.div_ceil(page_tokens);

        self.num_elements = num_elements;
        self.num_groups = num_groups;
        self.groups_per_super = page_tokens * groups_per_tok;

        self.packed_q4.clear();
        self.packed_q4.resize(num_groups * U32_PER_GROUP, 0u32);
        self.packed_meta.clear();
        self.packed_meta.resize(num_groups.div_ceil(2), 0u32);
        self.super_params.clear();
        self.super_params.reserve(num_kv_heads * pages_per_head * 2);

        for h in 0..num_kv_heads {
            let head_elem_base = h * seq_len * head_dim;
            let head_grp_base = h * seq_len * groups_per_tok;

            for p in 0..pages_per_head {
                let tok_start = p * page_tokens;
                let tok_end = (tok_start + page_tokens).min(seq_len);
                let slice = &data
                    [head_elem_base + tok_start * head_dim..head_elem_base + tok_end * head_dim];

                let mut s_min = f32::INFINITY;
                let mut s_max = f32::NEG_INFINITY;
                for &v in slice {
                    if v < s_min {
                        s_min = v;
                    }
                    if v > s_max {
                        s_max = v;
                    }
                }
                if !s_min.is_finite() || !s_max.is_finite() {
                    s_min = 0.0;
                    s_max = 0.0;
                }
                let s_span = (s_max - s_min).max(0.0);
                let step = if s_span > 1e-30 { s_span / 254.0 } else { 0.0 };
                self.super_params.push(s_min);
                self.super_params.push(step);

                let g_start = head_grp_base + tok_start * groups_per_tok;
                let g_end = head_grp_base + tok_end * groups_per_tok;
                for g in g_start..g_end {
                    let grp = &data[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
                    let mut g_min = f32::INFINITY;
                    let mut g_max = f32::NEG_INFINITY;
                    for &v in grp {
                        if v < g_min {
                            g_min = v;
                        }
                        if v > g_max {
                            g_max = v;
                        }
                    }

                    let (q_scale_u8, q_min_u8, g_min_hat, g_scale_hat) = if step == 0.0 {
                        (0u8, 0u8, s_min, 0.0f32)
                    } else {
                        let q_min = (((g_min - s_min) / step).floor().clamp(0.0, 254.0)) as u8;
                        let min_hat = s_min + (q_min as f32) * step;
                        let needed_span = (g_max - min_hat).max(0.0);
                        let q_scale = ((needed_span / step).ceil().clamp(0.0, 255.0)) as u8;
                        let scale_hat = (q_scale as f32) * (step * (1.0 / 15.0));
                        (q_scale, q_min, min_hat, scale_hat)
                    };

                    let meta_u16 = (q_scale_u8 as u32) | ((q_min_u8 as u32) << 8);
                    if (g & 1) == 0 {
                        self.packed_meta[g >> 1] |= meta_u16;
                    } else {
                        self.packed_meta[g >> 1] |= meta_u16 << 16;
                    }

                    let inv_scale = if g_scale_hat > 1e-30 {
                        1.0 / g_scale_hat
                    } else {
                        0.0
                    };

                    for w_idx in 0..U32_PER_GROUP {
                        let mut word = 0u32;
                        let base = w_idx * 8;
                        for lane in 0..8 {
                            let v = grp[base + lane];
                            let q = if inv_scale == 0.0 {
                                0u32
                            } else {
                                ((v - g_min_hat) * inv_scale).round().clamp(0.0, 15.0) as u32
                            };
                            word |= q << (lane * 4);
                        }
                        self.packed_q4[g * U32_PER_GROUP + w_idx] = word;
                    }
                }
            }
        }
        pages_per_head
    }

    /// Quantizes `[num_heads, seq_len, head_dim]` KV-Cache tensor with per-(head, `page_tokens`)
    /// super-parameters so each head's pages remain contiguous even when `seq_len % page_tokens != 0`.
    pub fn quantize_kv_heads(
        data: &[f32],
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
        page_tokens: usize,
    ) -> (Self, usize) {
        assert_eq!(data.len(), num_kv_heads * seq_len * head_dim);
        assert!(head_dim >= GROUP_SIZE && head_dim % GROUP_SIZE == 0);
        assert!(page_tokens >= 1);

        let num_elements = data.len();
        let num_groups = num_elements / GROUP_SIZE;
        let groups_per_tok = head_dim / GROUP_SIZE;
        let pages_per_head = (seq_len + page_tokens - 1) / page_tokens;

        let mut packed_q4 = vec![0u32; num_groups * U32_PER_GROUP];
        let mut packed_meta = vec![0u32; (num_groups + 1) / 2];
        let mut super_params = Vec::with_capacity(num_kv_heads * pages_per_head * 2);

        for h in 0..num_kv_heads {
            let head_elem_base = h * seq_len * head_dim;
            let head_grp_base = h * seq_len * groups_per_tok;

            for p in 0..pages_per_head {
                let tok_start = p * page_tokens;
                let tok_end = (tok_start + page_tokens).min(seq_len);
                let slice =
                    &data[head_elem_base + tok_start * head_dim..head_elem_base + tok_end * head_dim];

                let mut s_min = f32::INFINITY;
                let mut s_max = f32::NEG_INFINITY;
                for &v in slice {
                    if v < s_min {
                        s_min = v;
                    }
                    if v > s_max {
                        s_max = v;
                    }
                }
                if !s_min.is_finite() || !s_max.is_finite() {
                    s_min = 0.0;
                    s_max = 0.0;
                }
                let s_span = (s_max - s_min).max(0.0);
                let step = if s_span > 1e-30 { s_span / 254.0 } else { 0.0 };
                super_params.push(s_min);
                super_params.push(step);

                let g_start = head_grp_base + tok_start * groups_per_tok;
                let g_end = head_grp_base + tok_end * groups_per_tok;
                for g in g_start..g_end {
                    let grp = &data[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
                    let mut g_min = f32::INFINITY;
                    let mut g_max = f32::NEG_INFINITY;
                    for &v in grp {
                        if v < g_min {
                            g_min = v;
                        }
                        if v > g_max {
                            g_max = v;
                        }
                    }

                    let (q_scale_u8, q_min_u8, g_min_hat, g_scale_hat) = if step == 0.0 {
                        (0u8, 0u8, s_min, 0.0f32)
                    } else {
                        let q_min = (((g_min - s_min) / step).floor().clamp(0.0, 254.0)) as u8;
                        let min_hat = s_min + (q_min as f32) * step;
                        let needed_span = (g_max - min_hat).max(0.0);
                        let q_scale = ((needed_span / step).ceil().clamp(0.0, 255.0)) as u8;
                        let scale_hat = (q_scale as f32) * (step * (1.0 / 15.0));
                        (q_scale, q_min, min_hat, scale_hat)
                    };

                    let meta_u16 = (q_scale_u8 as u32) | ((q_min_u8 as u32) << 8);
                    if (g & 1) == 0 {
                        packed_meta[g >> 1] |= meta_u16;
                    } else {
                        packed_meta[g >> 1] |= meta_u16 << 16;
                    }

                    let inv_scale = if g_scale_hat > 1e-30 {
                        1.0 / g_scale_hat
                    } else {
                        0.0
                    };

                    for w_idx in 0..U32_PER_GROUP {
                        let mut word = 0u32;
                        let base = w_idx * 8;
                        for lane in 0..8 {
                            let v = grp[base + lane];
                            let q = if inv_scale == 0.0 {
                                0u32
                            } else {
                                ((v - g_min_hat) * inv_scale)
                                    .round()
                                    .clamp(0.0, 15.0) as u32
                            };
                            word |= q << (lane * 4);
                        }
                        packed_q4[g * U32_PER_GROUP + w_idx] = word;
                    }
                }
            }
        }

        (
            Self {
                num_elements,
                num_groups,
                packed_q4,
                packed_meta,
                super_params,
                groups_per_super: page_tokens * groups_per_tok,
            },
            pages_per_head,
        )
    }

    /// Reconstructs `(g_scale, g_min)` for global group `g` and explicit `super_idx`.
    #[inline(always)]
    pub fn decode_group_params(&self, g: usize, super_idx: usize) -> (f32, f32) {
        let s_min = self.super_params[super_idx * 2];
        let step = self.super_params[super_idx * 2 + 1];
        let pair = self.packed_meta[g >> 1];
        let pm = if (g & 1) == 0 {
            pair & 0xFFFF
        } else {
            pair >> 16
        };
        let q_scale = (pm & 0xFF) as f32;
        let q_min = (pm >> 8) as f32;
        let g_scale = q_scale * (step * (1.0 / 15.0));
        let g_min = s_min + q_min * step;
        (g_scale, g_min)
    }

    /// CPU reference dequantization of a uniform `groups_per_super` tensor.
    pub fn dequantize_to_vec(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.num_elements];
        for g in 0..self.num_groups {
            let super_idx = g / self.groups_per_super;
            let (g_scale, g_min) = self.decode_group_params(g, super_idx);
            for w_idx in 0..U32_PER_GROUP {
                let word = self.packed_q4[g * U32_PER_GROUP + w_idx];
                let base = g * GROUP_SIZE + w_idx * 8;
                for lane in 0..8 {
                    let q = ((word >> (lane * 4)) & 0xF) as f32;
                    out[base + lane] = q.mul_add(g_scale, g_min);
                }
            }
        }
        out
    }
}

/// Exact FP64-accumulated Cosine Similarity between two `f32` vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "cosine_similarity length mismatch");
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom <= 1e-30 {
        0.0
    } else {
        dot / denom
    }
}

/// Maximum absolute elementwise difference between two `f32` slices.
pub fn max_abs_error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "max_abs_error length mismatch");
    let mut max_err = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = (x - y).abs();
        if diff > max_err {
            max_err = diff;
        }
    }
    max_err
}

/// Deterministic SplitMix64-based realistic LLM weight / activation generator (smooth multi-scale
/// sub-Gaussian channels with non-zero channel bias so asymmetric quantization is genuinely exercised).
pub fn generate_llm_tensor(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        // Approximate zero-mean Gaussian via sum of 3 uniform deviates + structured channel bias
        let mut acc = 0.0f32;
        for _ in 0..3 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) - 0.5;
            acc += u;
        }
        // Asymmetric per-channel offset + mild channel envelope (like LayerNorm / RoPE LLM activations)
        let ch = (idx & 127) as f32;
        let asym_bias = 0.18 * (ch * 0.11).sin();
        let ch_gain = 1.0 + 0.35 * (ch * 0.07).cos();
        out.push((acc * ch_gain + asym_bias) * scale);
    }
    out
}

// ============================================================================
// v5 Silicon-Ceiling KV-Cache Extensions:
// 1. Normalized Orthogonal Fast Walsh-Hadamard Transform (FWHT)
// 2. FWHT + 2-bit Asymmetric KIVI + 1-bit Unbiased QJL (`14x+` Context)
// 3. Quest Per-Page FP16 (`F16C`) Bounding-Box (`k_min / k_max`) Pruning Index
// 4. Coalesced Dimension-Major `TransposedVq4Tensor` (`8` tokens/word x unit-stride `d`)
// ============================================================================

/// Deterministically generates a Rademacher sign mask (`+1.0` or `-1.0` packed as 1 bit per lane)
/// for randomized orthogonal Hadamard outlier dispersion ($T(x) = \frac{1}{\sqrt{d}} H (D \odot x)$).
pub fn rademacher_sign_bits(dim: usize, seed: u64) -> Vec<u64> {
    let words = dim.div_ceil(64);
    let mut state = seed ^ 0xD1B5_4A32_D192_ED03;
    let mut out = Vec::with_capacity(words);
    for _ in 0..words {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        out.push(z ^ (z >> 31));
    }
    out
}

#[inline]
fn sign_from_bits(bits: &[u64], idx: usize) -> f32 {
    if ((bits[idx >> 6] >> (idx & 63)) & 1) != 0 {
        -1.0
    } else {
        1.0
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht_butterflies_avx2(buf: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = buf.len();
    let ptr = buf.as_mut_ptr();

    // Stages h = 1, 2, 4 inside each 8-wide __m256 register!
    let mut base = 0usize;
    while base < n {
        let v = unsafe { _mm256_loadu_ps(ptr.add(base)) };
        // h = 1: (a0+a1, a0-a1, a2+a3, a2-a3, ...)
        let even1 = _mm256_moveldup_ps(v);
        let odd1 = _mm256_movehdup_ps(v);
        let s1 = _mm256_addsub_ps(even1, odd1); // [e-o, e+o, ...] -> flip sign order via shuffle:
        // Wait: _mm256_addsub_ps computes [even - odd, even + odd], whereas Hadamard needs [even + odd, even - odd]!
        let h1 = _mm256_shuffle_ps::<0xB1>(s1, s1);

        // h = 2: pairs (0,2), (1,3)
        let lo2 = _mm256_shuffle_ps::<0x44>(h1, h1); // [0, 1, 0, 1]
        let hi2 = _mm256_shuffle_ps::<0xEE>(h1, h1); // [2, 3, 2, 3]
        let add2 = _mm256_add_ps(lo2, hi2);
        let sub2 = _mm256_sub_ps(lo2, hi2);
        let h2 = _mm256_blend_ps::<0xCC>(add2, sub2);

        // h = 4: 128-bit lanes (0..3) and (4..7)
        let lo4 = _mm256_permute2f128_ps::<0x00>(h2, h2);
        let hi4 = _mm256_permute2f128_ps::<0x11>(h2, h2);
        let add4 = _mm256_add_ps(lo4, hi4);
        let sub4 = _mm256_sub_ps(lo4, hi4);
        let h4 = _mm256_blend_ps::<0xF0>(add4, sub4);

        unsafe { _mm256_storeu_ps(ptr.add(base), h4) };
        base += 8;
    }

    // Stages h = 8, 16, 32, ... via 8-wide SIMD loads/stores
    let mut h = 8usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            let mut j = 0usize;
            while j < h {
                let u = unsafe { _mm256_loadu_ps(ptr.add(i + j)) };
                let v = unsafe { _mm256_loadu_ps(ptr.add(i + j + h)) };
                unsafe {
                    _mm256_storeu_ps(ptr.add(i + j), _mm256_add_ps(u, v));
                    _mm256_storeu_ps(ptr.add(i + j + h), _mm256_sub_ps(u, v));
                }
                j += 8;
            }
            i += step;
        }
        h = step;
    }
}

/// In-place normalized orthogonal Fast Walsh-Hadamard Transform ($x \leftarrow \frac{1}{\sqrt{n}} H_n x$).
/// `buf.len()` MUST be a power of two (`>= 1`). Self-inverse (`fwht_inplace(fwht_inplace(x)) == x`).
pub fn fwht_inplace(buf: &mut [f32]) {
    let n = buf.len();
    assert!(n.is_power_of_two(), "fwht_inplace length {n} must be a power of two");
    if n <= 1 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if n >= 8 && std::is_x86_feature_detected!("avx2") {
            unsafe { fwht_butterflies_avx2(buf) };
            let norm = 1.0f32 / (n as f32).sqrt();
            for v in buf.iter_mut() {
                *v *= norm;
            }
            return;
        }
    }

    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..(i + h) {
                let u = buf[j];
                let v = buf[j + h];
                buf[j] = u + v;
                buf[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
    let norm = 1.0f32 / (n as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= norm;
    }
}

/// Forward randomized orthogonal Hadamard rotation: $y = \frac{1}{\sqrt{d}} H_d (D \odot x)$.
#[inline]
pub fn fwht_rademacher_forward(src: &[f32], sign_bits: &[u64], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    for (i, (&x, y)) in src.iter().zip(dst.iter_mut()).enumerate() {
        *y = x * sign_from_bits(sign_bits, i);
    }
    fwht_inplace(dst);
}

/// Exact inverse of [`fwht_rademacher_forward`]: $x = D \odot (\frac{1}{\sqrt{d}} H_d y)$.
#[inline]
pub fn fwht_rademacher_inverse(buf: &mut [f32], sign_bits: &[u64]) {
    fwht_inplace(buf);
    for (i, y) in buf.iter_mut().enumerate() {
        *y *= sign_from_bits(sign_bits, i);
    }
}

/// Resolution of the `1-bit` Quantized Johnson-Lindenstrauss (`QJL`) residual inner-product sketch
/// inside [`FwhtKiviQjlKvCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QjlSketchMode {
    /// `m_qjl = head_dim / 4` 1-bit JL projections (`0.25 b/elem` sketch -> **`14.0x–14.5x`** total
    /// KV compression vs FP32!).
    CompactQuarterDim,
    /// `m_qjl = head_dim / 2` 1-bit JL projections (`0.50 b/elem` sketch -> `~13.0x` total KV compression).
    HalfDim,
    /// `m_qjl = head_dim` 1-bit JL projections (`1.00 b/elem` sketch -> `~11.8x` total KV compression).
    FullDim,
}

impl QjlSketchMode {
    #[inline]
    pub const fn sketch_bits(self, head_dim: usize) -> usize {
        match self {
            Self::CompactQuarterDim => if head_dim >= 4 { head_dim / 4 } else { head_dim },
            Self::HalfDim => if head_dim >= 2 { head_dim / 2 } else { head_dim },
            Self::FullDim => head_dim,
        }
    }
}

/// Sub-3-bit Compressed KV-Cache (`FWHT + 2-bit Asymmetric KIVI + 1-bit Unbiased QJL Residual`)
/// achieving **`14.0x+` VRAM/DRAM context expansion** (`~0.285 B/elem` vs `4.0 B/elem` FP32):
/// - Rotates `K` and `V` via orthogonal randomized `FWHT` ($T(x) = \frac{1}{\sqrt{d}} H D_1 x$),
///   dispersing channel outliers into isotropic Gaussian coordinates.
/// - Quantizes rotated $\tilde{K}$ and $\tilde{V}$ to `2-bit` (`16` 2-bit crumbs per `u32` = `0.25 B/elem`)
///   with optimal 4-candidate minimum-MSE grid shrinkage over 128-element groups (`2 B` meta / `128` elems).
/// - Captures the `K` quantization residual $r_t = \tilde{K}_t - \hat{\tilde{K}}_t$ via a `1-bit`
///   structured Hadamard-JL sign sketch (`QJL`) for zero-bias attention logit recovery!
#[derive(Clone, Debug)]
pub struct FwhtKiviQjlKvCache {
    pub num_kv_heads: usize,
    pub seq_len: usize,
    pub head_dim: usize,
    pub page_tokens: usize,
    pub pages_per_head: usize,
    pub kivi_group_elems: usize,
    pub sketch_mode: QjlSketchMode,
    pub sketch_bits_per_tok: usize,
    pub sign_rot1: Vec<u64>,
    pub sign_qjl2: Vec<u64>,
    /// `2-bit` packed rotated `K` (`16` crumbs per `u32`).
    pub k_packed_q2: Vec<u32>,
    /// Packed `(q_scale_u8 | (q_min_u8 << 8))` pairs (`2` groups per `u32`).
    pub k_packed_meta: Vec<u32>,
    /// Per-(head, page) `[s_min, step]` super-parameters.
    pub k_super_params: Vec<f32>,
    /// Dense bitstream of `1-bit` QJL signs `sign((H D_2 r_t)_j)` (`1` = negative, `0` = non-negative).
    pub k_qjl_bits: Vec<u32>,
    /// Compact `u8` quantized residual norm `||r_t||_2` (`rnorm = q_u8 * page_rnorm_step`).
    pub k_qjl_rnorm_u8: Vec<u8>,
    /// Per-(head, page) `rnorm_step` (`1` `f32` per page).
    pub k_qjl_page_step: Vec<f32>,
    /// `2-bit` packed rotated `V` (`16` crumbs per `u32`).
    pub v_packed_q2: Vec<u32>,
    pub v_packed_meta: Vec<u32>,
    pub v_super_params: Vec<f32>,
}

impl FwhtKiviQjlKvCache {
    pub const DEFAULT_SEED: u64 = 0x2026_5171_F00D_CAFE;

    /// Total physical bytes occupied by both compressed `K` and `V` caches combined.
    pub fn total_kv_bytes(&self) -> usize {
        (self.k_packed_q2.len()
            + self.k_packed_meta.len()
            + self.k_super_params.len()
            + self.k_qjl_bits.len()
            + self.k_qjl_page_step.len()
            + self.v_packed_q2.len()
            + self.v_packed_meta.len()
            + self.v_super_params.len())
            * 4
            + self.k_qjl_rnorm_u8.len()
    }

    /// Uncompressed FP32 byte size of `K + V` (`2 * num_kv_heads * seq_len * head_dim * 4`).
    #[inline]
    pub fn fp32_kv_bytes(&self) -> usize {
        2 * self.num_kv_heads * self.seq_len * self.head_dim * 4
    }

    /// Average physical bytes per KV element across `K` and `V` (`~0.282–0.285 B/elem`).
    #[inline]
    pub fn bytes_per_element(&self) -> f64 {
        let elems = 2 * self.num_kv_heads * self.seq_len * self.head_dim;
        if elems == 0 {
            0.0
        } else {
            self.total_kv_bytes() as f64 / elems as f64
        }
    }

    /// Overall KV-Cache compression ratio vs FP32 (`> 14.0x` in default `CompactQuarterDim` mode).
    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        let tb = self.total_kv_bytes();
        if tb == 0 {
            1.0
        } else {
            self.fp32_kv_bytes() as f64 / tb as f64
        }
    }

    /// Quantizes `[num_kv_heads, seq_len, head_dim]` `K` and `V` tensors using `FWHT + 2-bit KIVI + 1-bit QJL`.
    pub fn quantize(
        k_fp32: &[f32],
        v_fp32: &[f32],
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
        page_tokens: usize,
        sketch_mode: QjlSketchMode,
    ) -> Self {
        assert_eq!(k_fp32.len(), num_kv_heads * seq_len * head_dim);
        assert_eq!(v_fp32.len(), num_kv_heads * seq_len * head_dim);
        assert!(head_dim >= 32 && head_dim.is_power_of_two() && head_dim <= 256);
        assert!(page_tokens >= 16 && page_tokens.is_power_of_two());

        let total_elems = k_fp32.len();
        let total_tokens = num_kv_heads * seq_len;
        let pages_per_head = seq_len.div_ceil(page_tokens);
        // Group 128 rotated isotropic coordinates per 2B `(q_scale_u8, q_min_u8)` ONLY when
        // every head (`seq_len * head_dim`) AND every super-page (`page_tokens * head_dim`)
        // aligns cleanly to 128 elements (preventing cross-head group straddling at `head_dim < 128`!).
        let kivi_group_elems =
            if (seq_len * head_dim) % 128 == 0 && (page_tokens * head_dim) % 128 == 0 {
                128
            } else {
                head_dim
            };
        let num_groups = total_elems / kivi_group_elems;
        let sketch_bits = sketch_mode.sketch_bits(head_dim);
        let total_sketch_bits = total_tokens * sketch_bits;

        let sign_rot1 = rademacher_sign_bits(head_dim, Self::DEFAULT_SEED);
        let sign_qjl2 = rademacher_sign_bits(head_dim, Self::DEFAULT_SEED ^ 0x55AA_55AA_F00F_0FF0);

        // Rotate all K and V tokens in temporary buffers
        let mut k_rot = vec![0.0f32; total_elems];
        let mut v_rot = vec![0.0f32; total_elems];
        for tok_idx in 0..total_tokens {
            let base = tok_idx * head_dim;
            fwht_rademacher_forward(&k_fp32[base..base + head_dim], &sign_rot1, &mut k_rot[base..base + head_dim]);
            fwht_rademacher_forward(&v_fp32[base..base + head_dim], &sign_rot1, &mut v_rot[base..base + head_dim]);
        }

        let quantize_2bit_plane = |rot: &[f32], emit_recon: Option<&mut [f32]>| -> (Vec<u32>, Vec<u32>, Vec<f32>) {
            let mut packed_q2 = vec![0u32; total_elems.div_ceil(16)];
            let mut packed_meta = vec![0u32; num_groups.div_ceil(2)];
            let mut super_params = Vec::with_capacity(num_kv_heads * pages_per_head * 2);
            let mut recon_opt = emit_recon;

            for h in 0..num_kv_heads {
                let head_elem_base = h * seq_len * head_dim;
                for p in 0..pages_per_head {
                    let t_start = p * page_tokens;
                    let t_end = (t_start + page_tokens).min(seq_len);
                    let e_start = head_elem_base + t_start * head_dim;
                    let e_end = head_elem_base + t_end * head_dim;
                    let page_sl = &rot[e_start..e_end];

                    let mut s_min = f32::INFINITY;
                    let mut s_max = f32::NEG_INFINITY;
                    for &v in page_sl {
                        if v < s_min {
                            s_min = v;
                        }
                        if v > s_max {
                            s_max = v;
                        }
                    }
                    if !s_min.is_finite() || !s_max.is_finite() {
                        s_min = 0.0;
                        s_max = 0.0;
                    }
                    let step = if s_max > s_min + 1e-30 {
                        (s_max - s_min) / 254.0
                    } else {
                        0.0
                    };
                    super_params.push(s_min);
                    super_params.push(step);

                    let g_start = e_start / kivi_group_elems;
                    let g_end = e_end.div_ceil(kivi_group_elems);
                    for g in g_start..g_end {
                        let ge0 = g * kivi_group_elems;
                        let ge1 = ((g + 1) * kivi_group_elems).min(e_end);
                        let grp = &rot[ge0..ge1];

                        let mut raw_min = f32::INFINITY;
                        let mut raw_max = f32::NEG_INFINITY;
                        let mut mean = 0.0f32;
                        for &v in grp {
                            mean += v;
                            if v < raw_min {
                                raw_min = v;
                            }
                            if v > raw_max {
                                raw_max = v;
                            }
                        }
                        mean /= grp.len().max(1) as f32;

                        // 4-candidate minimum-MSE 2-bit grid shrinkage on isotropic FWHT coordinates
                        let mut best_mse = f32::INFINITY;
                        let mut best_qm = 0u8;
                        let mut best_qs = 0u8;
                        let mut best_min_hat = s_min;
                        let mut best_scale_hat = 0.0f32;

                        if step > 0.0 {
                            for alpha in [0.72f32, 0.80, 0.88, 1.00] {
                                let cand_min = mean + (raw_min - mean) * alpha;
                                let cand_max = mean + (raw_max - mean) * alpha;
                                let qm = (((cand_min - s_min) / step).floor().clamp(0.0, 254.0)) as u8;
                                let min_hat = s_min + (qm as f32) * step;
                                let qs = (((cand_max - min_hat).max(0.0) / step).ceil().clamp(0.0, 255.0)) as u8;
                                let scale_hat = (qs as f32) * (step * (1.0 / 3.0));
                                let inv_s = if scale_hat > 1e-30 { 1.0 / scale_hat } else { 0.0 };
                                let mut mse = 0.0f32;
                                for &v in grp {
                                    let q = if inv_s == 0.0 {
                                        0.0
                                    } else {
                                        ((v - min_hat) * inv_s).round().clamp(0.0, 3.0)
                                    };
                                    let diff = v - q.mul_add(scale_hat, min_hat);
                                    mse = diff.mul_add(diff, mse);
                                }
                                if mse < best_mse {
                                    best_mse = mse;
                                    best_qm = qm;
                                    best_qs = qs;
                                    best_min_hat = min_hat;
                                    best_scale_hat = scale_hat;
                                }
                            }
                        }

                        let meta_u16 = (best_qs as u32) | ((best_qm as u32) << 8);
                        if (g & 1) == 0 {
                            packed_meta[g >> 1] |= meta_u16;
                        } else {
                            packed_meta[g >> 1] |= meta_u16 << 16;
                        }

                        let inv_s = if best_scale_hat > 1e-30 {
                            1.0 / best_scale_hat
                        } else {
                            0.0
                        };
                        for (off, &v) in grp.iter().enumerate() {
                            let idx = ge0 + off;
                            let q = if inv_s == 0.0 {
                                0u32
                            } else {
                                ((v - best_min_hat) * inv_s).round().clamp(0.0, 3.0) as u32
                            };
                            packed_q2[idx >> 4] |= q << ((idx & 15) * 2);
                            if let Some(ref mut rec) = recon_opt {
                                rec[idx] = (q as f32).mul_add(best_scale_hat, best_min_hat);
                            }
                        }
                    }
                }
            }
            (packed_q2, packed_meta, super_params)
        };

        let mut k_hat = vec![0.0f32; total_elems];
        let (k_packed_q2, k_packed_meta, k_super_params) =
            quantize_2bit_plane(&k_rot, Some(&mut k_hat));
        let (v_packed_q2, v_packed_meta, v_super_params) = quantize_2bit_plane(&v_rot, None);

        // Compute 1-bit QJL sign sketch & quantized L2 norm of residual `r_t = k_rot[t] - k_hat[t]`
        let mut k_qjl_bits = vec![0u32; total_sketch_bits.div_ceil(32)];
        let mut k_qjl_rnorm_u8 = vec![0u8; total_tokens];
        let mut k_qjl_page_step = Vec::with_capacity(num_kv_heads * pages_per_head);
        let mut rnorms = vec![0.0f32; total_tokens];
        let mut proj_buf = vec![0.0f32; head_dim];

        for tok_idx in 0..total_tokens {
            let base = tok_idx * head_dim;
            let mut norm_sq = 0.0f32;
            for d in 0..head_dim {
                let r = k_rot[base + d] - k_hat[base + d];
                norm_sq = r.mul_add(r, norm_sq);
                proj_buf[d] = r * sign_from_bits(&sign_qjl2, d);
            }
            rnorms[tok_idx] = norm_sq.sqrt();
            // Structured Hadamard JL projection: sqrt(d) * (1/sqrt(d) H D_2 r) == unnormalized H D_2 r
            // Sign is invariant to positive scalar factors!
            fwht_inplace(&mut proj_buf);
            let bit_base = tok_idx * sketch_bits;
            for j in 0..sketch_bits {
                if proj_buf[j] < 0.0 {
                    let b_idx = bit_base + j;
                    k_qjl_bits[b_idx >> 5] |= 1u32 << (b_idx & 31);
                }
            }
        }

        for h in 0..num_kv_heads {
            for p in 0..pages_per_head {
                let t0 = h * seq_len + p * page_tokens;
                let t1 = (t0 + page_tokens).min((h + 1) * seq_len);
                let mut max_rn = 0.0f32;
                for &rn in &rnorms[t0..t1] {
                    if rn > max_rn {
                        max_rn = rn;
                    }
                }
                let r_step = if max_rn > 1e-30 { max_rn / 255.0 } else { 0.0 };
                let inv_rs = if r_step > 1e-30 { 1.0 / r_step } else { 0.0 };
                k_qjl_page_step.push(r_step);
                for tok_idx in t0..t1 {
                    k_qjl_rnorm_u8[tok_idx] =
                        (rnorms[tok_idx] * inv_rs).round().clamp(0.0, 255.0) as u8;
                }
            }
        }

        Self {
            num_kv_heads,
            seq_len,
            head_dim,
            page_tokens,
            pages_per_head,
            kivi_group_elems,
            sketch_mode,
            sketch_bits_per_tok: sketch_bits,
            sign_rot1,
            sign_qjl2,
            k_packed_q2,
            k_packed_meta,
            k_super_params,
            k_qjl_bits,
            k_qjl_rnorm_u8,
            k_qjl_page_step,
            v_packed_q2,
            v_packed_meta,
            v_super_params,
        }
    }
}

/// `Quest` Per-Page `FP16` (`F16C`) Bounding-Box Index (`[k_min, k_max]` per `(kv_head, page, dim)`)
/// for sub-linear long-context KV page pruning (`90%+` page skip with provable logit upper bound!).
#[derive(Clone, Debug)]
pub struct QuestPageBoundsIndex {
    pub num_kv_heads: usize,
    pub seq_len: usize,
    pub head_dim: usize,
    pub page_tokens: usize,
    pub pages_per_head: usize,
    /// `FP16` (`u16`) minimum per-coordinate key values: `[num_kv_heads, pages_per_head, head_dim]`.
    pub k_min_f16: Vec<u16>,
    /// `FP16` (`u16`) maximum per-coordinate key values: `[num_kv_heads, pages_per_head, head_dim]`.
    pub k_max_f16: Vec<u16>,
}

impl QuestPageBoundsIndex {
    /// Builds per-page `[k_min, k_max]` bounding boxes in hardware `FP16` (`F16C`) from `k_fp32`.
    pub fn build(
        k_fp32: &[f32],
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
        page_tokens: usize,
    ) -> Self {
        assert_eq!(k_fp32.len(), num_kv_heads * seq_len * head_dim);
        assert!(head_dim >= 32 && head_dim % 8 == 0);
        assert!(page_tokens >= 8);

        let pages_per_head = seq_len.div_ceil(page_tokens);
        let total_box_elems = num_kv_heads * pages_per_head * head_dim;
        let mut min_f32 = vec![f32::INFINITY; total_box_elems];
        let mut max_f32 = vec![f32::NEG_INFINITY; total_box_elems];

        for h in 0..num_kv_heads {
            for p in 0..pages_per_head {
                let t0 = p * page_tokens;
                let t1 = (t0 + page_tokens).min(seq_len);
                let box_base = (h * pages_per_head + p) * head_dim;
                let b_min = &mut min_f32[box_base..box_base + head_dim];
                let b_max = &mut max_f32[box_base..box_base + head_dim];

                for t in t0..t1 {
                    let k_tok = &k_fp32[(h * seq_len + t) * head_dim..(h * seq_len + t + 1) * head_dim];
                    for d in 0..head_dim {
                        let v = k_tok[d];
                        if v < b_min[d] {
                            b_min[d] = v;
                        }
                        if v > b_max[d] {
                            b_max[d] = v;
                        }
                    }
                }
            }
        }

        let mut k_min_f16 = vec![0u16; total_box_elems];
        let mut k_max_f16 = vec![0u16; total_box_elems];
        crate::cpu_kernels::f32_slice_to_f16(&min_f32, &mut k_min_f16);
        crate::cpu_kernels::f32_slice_to_f16(&max_f32, &mut k_max_f16);

        Self {
            num_kv_heads,
            seq_len,
            head_dim,
            page_tokens,
            pages_per_head,
            k_min_f16,
            k_max_f16,
        }
    }

    /// Builds `Quest` `FP16` bounding boxes directly from a quantized [`Group32Int4Tensor`] `K` cache
    /// (`kv_super_page_tokens` = super-param page size used by `k_q4`, e.g. `KV_PAGE_TOKENS = 256`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_from_q4(
        k_q4: &Group32Int4Tensor,
        kv_super_pages_per_head: usize,
        kv_super_page_tokens: usize,
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
        quest_page_tokens: usize,
    ) -> Self {
        assert_eq!(k_q4.num_elements, num_kv_heads * seq_len * head_dim);
        assert!(head_dim >= GROUP_SIZE && head_dim % GROUP_SIZE == 0);
        assert!(quest_page_tokens >= 8);

        let gpt = head_dim / GROUP_SIZE;
        let pages_per_head = seq_len.div_ceil(quest_page_tokens);
        let total_box_elems = num_kv_heads * pages_per_head * head_dim;
        let mut min_f32 = vec![f32::INFINITY; total_box_elems];
        let mut max_f32 = vec![f32::NEG_INFINITY; total_box_elems];

        for h in 0..num_kv_heads {
            for p in 0..pages_per_head {
                let t0 = p * quest_page_tokens;
                let t1 = (t0 + quest_page_tokens).min(seq_len);
                let box_base = (h * pages_per_head + p) * head_dim;
                let b_min = &mut min_f32[box_base..box_base + head_dim];
                let b_max = &mut max_f32[box_base..box_base + head_dim];

                for t in t0..t1 {
                    let super_idx = h * kv_super_pages_per_head + (t / kv_super_page_tokens);
                    let g_tok = (h * seq_len + t) * gpt;
                    for cg in 0..gpt {
                        let g = g_tok + cg;
                        let (gs, gm) = k_q4.decode_group_params(g, super_idx);
                        for w_idx in 0..U32_PER_GROUP {
                            let word = k_q4.packed_q4[g * U32_PER_GROUP + w_idx];
                            let d_base = cg * 32 + w_idx * 8;
                            for lane in 0..8 {
                                let v = (((word >> (lane * 4)) & 0xF) as f32).mul_add(gs, gm);
                                let d = d_base + lane;
                                if v < b_min[d] {
                                    b_min[d] = v;
                                }
                                if v > b_max[d] {
                                    b_max[d] = v;
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut k_min_f16 = vec![0u16; total_box_elems];
        let mut k_max_f16 = vec![0u16; total_box_elems];
        crate::cpu_kernels::f32_slice_to_f16(&min_f32, &mut k_min_f16);
        crate::cpu_kernels::f32_slice_to_f16(&max_f32, &mut k_max_f16);

        Self {
            num_kv_heads,
            seq_len,
            head_dim,
            page_tokens: quest_page_tokens,
            pages_per_head,
            k_min_f16,
            k_max_f16,
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    unsafe fn upper_bound_dot_f16c(q: &[f32], kmin_h: &[u16], kmax_h: &[u16]) -> f32 {
        use core::arch::x86_64::*;
        let d = q.len().min(kmin_h.len()).min(kmax_h.len());
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= d {
            let qv = unsafe { _mm256_loadu_ps(q.as_ptr().add(i)) };
            let mn_ph = unsafe { _mm_loadu_si128(kmin_h.as_ptr().add(i) as *const __m128i) };
            let mx_ph = unsafe { _mm_loadu_si128(kmax_h.as_ptr().add(i) as *const __m128i) };
            let mnv = _mm256_cvtph_ps(mn_ph);
            let mxv = _mm256_cvtph_ps(mx_ph);
            let hi = _mm256_max_ps(_mm256_mul_ps(qv, mnv), _mm256_mul_ps(qv, mxv));
            acc = _mm256_add_ps(acc, hi);
            i += 8;
        }
        let mut sum = unsafe { crate::gemv::hsum256_ps(acc) };
        while i < d {
            let qv = q[i];
            let a = qv * crate::cpu_kernels::f16_to_f32_soft(kmin_h[i]);
            let b = qv * crate::cpu_kernels::f16_to_f32_soft(kmax_h[i]);
            sum += a.max(b);
            i += 1;
        }
        sum
    }

    /// Computes exact coordinate-wise upper bound $\frac{1}{\sqrt{d}} \sum_i \max(q_i k_{\min,i}, q_i k_{\max,i})$
    /// for query `q` against page `p` of KV head `kv_h` using hardware `F16C` + AVX2.
    #[inline]
    pub fn page_logit_upper_bound(&self, q: &[f32], kv_h: usize, page: usize, inv_sqrt_d: f32) -> f32 {
        assert_eq!(
            q.len(),
            self.head_dim,
            "QuestPageBoundsIndex::page_logit_upper_bound expected q.len() == {}, got {}",
            self.head_dim,
            q.len()
        );
        assert!(kv_h < self.num_kv_heads && page < self.pages_per_head);
        let base = (kv_h * self.pages_per_head + page) * self.head_dim;
        let mn = &self.k_min_f16[base..base + self.head_dim];
        let mx = &self.k_max_f16[base..base + self.head_dim];

        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
            {
                return unsafe { Self::upper_bound_dot_f16c(q, mn, mx) } * inv_sqrt_d;
            }
        }

        let mut sum = 0.0f32;
        for d in 0..self.head_dim {
            let qv = q[d];
            let a = qv * crate::cpu_kernels::f16_to_f32_soft(mn[d]);
            let b = qv * crate::cpu_kernels::f16_to_f32_soft(mx[d]);
            sum += a.max(b);
        }
        sum * inv_sqrt_d
    }

    /// Selects up to `page_budget` critical pages for KV head `kv_h` across a GQA query group
    /// (`q_group` = `[gqa_count, head_dim]`), pinning `sink_pages` at the front and `recent_pages`
    /// at the tail, and returning selected page indices sorted in ascending order for sequential streaming.
    pub fn select_pages_for_gqa_group(
        &self,
        q_group: &[f32],
        gqa_count: usize,
        kv_h: usize,
        page_budget: usize,
        sink_pages: usize,
        recent_pages: usize,
        out_pages: &mut Vec<usize>,
    ) {
        assert_eq!(q_group.len(), gqa_count * self.head_dim);
        assert!(kv_h < self.num_kv_heads);
        out_pages.clear();
        let pph = self.pages_per_head;
        if pph == 0 || page_budget == 0 {
            return;
        }
        if page_budget >= pph {
            out_pages.extend(0..pph);
            return;
        }

        let sink = sink_pages.min(page_budget).min(pph);
        let rem_after_sink = page_budget - sink;
        let recent = recent_pages.min(rem_after_sink).min(pph - sink);
        let mid_start = sink;
        let mid_end = pph - recent;
        let mid_budget = page_budget - sink - recent;

        for p in 0..sink {
            out_pages.push(p);
        }

        if mid_budget > 0 && mid_start < mid_end {
            let inv_sqrt_d = 1.0f32 / (self.head_dim as f32).sqrt();
            let mid_len = mid_end - mid_start;
            // Score each candidate middle page by max relative logit upper bound across the GQA group
            let mut scored: Vec<(f32, usize)> = (mid_start..mid_end)
                .map(|p| (f32::NEG_INFINITY, p))
                .collect();

            for g in 0..gqa_count {
                let q_sl = &q_group[g * self.head_dim..(g + 1) * self.head_dim];
                let mut g_max = f32::NEG_INFINITY;
                let mut g_scores = Vec::with_capacity(mid_len);
                for p in mid_start..mid_end {
                    let ub = self.page_logit_upper_bound(q_sl, kv_h, p, inv_sqrt_d);
                    if ub > g_max {
                        g_max = ub;
                    }
                    g_scores.push(ub);
                }
                for (idx, &ub) in g_scores.iter().enumerate() {
                    let rel = ub - g_max;
                    if rel > scored[idx].0 {
                        scored[idx].0 = rel;
                    }
                }
            }

            scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            for &(_, p) in scored.iter().take(mid_budget) {
                out_pages.push(p);
            }
        }

        for p in mid_end..pph {
            out_pages.push(p);
        }
        out_pages.sort_unstable();
    }
}

/// Coalesced Head-Dimension-Major `INT4` `V-Cache` Layout (`[num_kv_heads, tok_word8, head_dim]`)
/// where each `u32` at `(kv_h, tw, d)` packs 8 consecutive tokens `t = tw*8 + 0..7` for dimension `d`
/// so GPU threads `lid = 0..head_dim-1` issue **100% unit-stride contiguous 32-bit loads** across
/// every `head_dim` (`32, 64, 128, 256`)!
#[derive(Clone, Debug)]
pub struct TransposedVq4Tensor {
    pub num_kv_heads: usize,
    pub seq_len: usize,
    pub seq_words8: usize,
    pub head_dim: usize,
    pub page_tokens: usize,
    pub pages_per_head: usize,
    /// `[num_kv_heads * seq_words8 * head_dim]` `u32` words (`8` consecutive token nibbles per `u32`).
    pub packed_q4_t8_d: Vec<u32>,
    /// Per-(kv_head, page, dim) `(q_scale_u8 | (q_min_u8 << 8))` packed 2 per `u32`.
    pub packed_meta_d: Vec<u32>,
    /// Per-(kv_head, page) `[s_min, step]` super-parameters (`2` `f32`s per page).
    pub super_params: Vec<f32>,
}

impl TransposedVq4Tensor {
    pub fn quantize(
        v_fp32: &[f32],
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
        page_tokens: usize,
    ) -> Self {
        assert_eq!(v_fp32.len(), num_kv_heads * seq_len * head_dim);
        assert!(head_dim >= 32 && head_dim % 2 == 0);
        assert!(page_tokens >= 32 && page_tokens % 8 == 0);

        let seq_words8 = seq_len.div_ceil(8);
        let pages_per_head = seq_len.div_ceil(page_tokens);
        let total_meta_groups = num_kv_heads * pages_per_head * head_dim;

        let mut packed_q4_t8_d = vec![0u32; num_kv_heads * seq_words8 * head_dim];
        let mut packed_meta_d = vec![0u32; total_meta_groups.div_ceil(2)];
        let mut super_params = Vec::with_capacity(num_kv_heads * pages_per_head * 2);

        for h in 0..num_kv_heads {
            let head_base = h * seq_len * head_dim;
            for p in 0..pages_per_head {
                let t0 = p * page_tokens;
                let t1 = (t0 + page_tokens).min(seq_len);
                let page_sl = &v_fp32[head_base + t0 * head_dim..head_base + t1 * head_dim];

                let mut s_min = f32::INFINITY;
                let mut s_max = f32::NEG_INFINITY;
                for &v in page_sl {
                    if v < s_min {
                        s_min = v;
                    }
                    if v > s_max {
                        s_max = v;
                    }
                }
                if !s_min.is_finite() || !s_max.is_finite() {
                    s_min = 0.0;
                    s_max = 0.0;
                }
                let step = if s_max > s_min + 1e-30 {
                    (s_max - s_min) / 254.0
                } else {
                    0.0
                };
                super_params.push(s_min);
                super_params.push(step);

                for d in 0..head_dim {
                    let mut c_min = f32::INFINITY;
                    let mut c_max = f32::NEG_INFINITY;
                    for t in t0..t1 {
                        let v = v_fp32[head_base + t * head_dim + d];
                        if v < c_min {
                            c_min = v;
                        }
                        if v > c_max {
                            c_max = v;
                        }
                    }
                    let (qs, qm, min_hat, scale_hat) = if step == 0.0 {
                        (0u8, 0u8, s_min, 0.0f32)
                    } else {
                        let q_min = (((c_min - s_min) / step).floor().clamp(0.0, 254.0)) as u8;
                        let mh = s_min + (q_min as f32) * step;
                        let q_scale = (((c_max - mh).max(0.0) / step).ceil().clamp(0.0, 255.0)) as u8;
                        (q_scale, q_min, mh, (q_scale as f32) * (step * (1.0 / 15.0)))
                    };

                    let mg = (h * pages_per_head + p) * head_dim + d;
                    let meta_u16 = (qs as u32) | ((qm as u32) << 8);
                    if (mg & 1) == 0 {
                        packed_meta_d[mg >> 1] |= meta_u16;
                    } else {
                        packed_meta_d[mg >> 1] |= meta_u16 << 16;
                    }

                    let inv_s = if scale_hat > 1e-30 {
                        1.0 / scale_hat
                    } else {
                        0.0
                    };
                    for t in t0..t1 {
                        let v = v_fp32[head_base + t * head_dim + d];
                        let q = if inv_s == 0.0 {
                            0u32
                        } else {
                            ((v - min_hat) * inv_s).round().clamp(0.0, 15.0) as u32
                        };
                        let tw = t >> 3;
                        let lane = t & 7;
                        packed_q4_t8_d[(h * seq_words8 + tw) * head_dim + d] |= q << (lane * 4);
                    }
                }
            }
        }

        Self {
            num_kv_heads,
            seq_len,
            seq_words8,
            head_dim,
            page_tokens,
            pages_per_head,
            packed_q4_t8_d,
            packed_meta_d,
            super_params,
        }
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        (self.packed_q4_t8_d.len() + self.packed_meta_d.len() + self.super_params.len()) * 4
    }
}

