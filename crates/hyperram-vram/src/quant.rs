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
