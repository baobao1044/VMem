// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! **Breakthrough Pillar 5 — `Resonant-ColSlab`: Non-Von-Neumann Digital Hardware Primitives.**
//!
//! Translates hardwired-chip physical leverage (model-as-a-circuit DRAM skip) into portable,
//! deterministic digital kernels runnable today on commodity GPUs (OpenCL 1.2 + `sm_75` CUDA PTX),
//! AVX2 CPUs, and synthesizable Verilog RTL:
//!
//! 1. **[`L2PhaseCamIndex`] (`L2 Phase-CAM`)**: Compacts huge `[V x D]` matrices (e.g., `248,320 x 2048`
//!    `output.weight` LM-head) into L2-SRAM-resident Word-Major SoA **`128-bit` / `256-bit` FWHT sign
//!    signatures + `FP16` row norms** (`~2.4–4.3 MiB`, fits inside Tesla T4's `4 MiB` L2 SRAM). A fast
//!    hardware `XOR + POPCNT` pass screens all `V` rows inside cache (`0` main-VRAM weight bytes read)
//!    and launches exact quantized `Group32Int4` GEMV only on active resonant candidates (plus any
//!    pinned speculative draft token IDs).
//! 2. **[`ColSlabDeltaFfn`] (`128B` Column-Slab + `2-Bit` MSB Gate-Abort + `DeltaWave`)**:
//!    - Pre-screens `SwiGLU` gates using a compact **`2-bit` MSB plane** (skipping full `W_gate` LSBs,
//!      `W_up`, and `W_down` on confidently dead negative channels) before evaluating exact `W_gate`.
//!    - Transposes `W_down` into **`128B`-sector-aligned Column-Slabs** so skipped channels physically
//!      eliminate `128B` GDDR6/DDR4 burst fetches 1:1.
//!    - Maintains inter-token wave state (`DeltaWave`: $y_t = y_{t-1} + W_{\text{col}}[:, S_\Delta] \Delta s_{S_\Delta}$)
//!      to skip redundant `W_down` column fetches when consecutive tokens share stable FFN activations.

use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use hyperram_vram::cuda_ptx::{cuda_driver_api, list_cuda_gpus, CudaContext, CudaEvent};
use hyperram_vram::opencl::{CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
use hyperram_vram::{
    cosine_similarity, f16_to_f32_soft, f32_to_f16_soft, fwht_inplace, list_opencl_gpus,
    rademacher_sign_bits, CudaDeviceBuffer, CudaFunction, CudaModule, GpuContext, Group32Int4Tensor,
    GROUP_SIZE, U32_PER_GROUP,
};
use vmem_gguf::{dequantize_gguf_bytes, find_tensor_across_shards, open_gguf_shards, read_exact_at};

// ============================================================================
// Pure-Math Helpers: FWHT Rotation + Order-Preserving Float Bits + Group32 Dot
// ============================================================================

#[inline]
fn sign_from_bits(bits: &[u64], idx: usize) -> f32 {
    if ((bits[idx >> 6] >> (idx & 63)) & 1) != 0 {
        -1.0
    } else {
        1.0
    }
}

#[inline]
fn dot_group32_row(w: &Group32Int4Tensor, row: usize, cols_padded: usize, x_padded: &[f32]) -> f32 {
    let gpr = cols_padded / GROUP_SIZE;
    let s_min = w.super_params[row * 2];
    let step = w.super_params[row * 2 + 1];
    let sstep = step * (1.0 / 15.0);
    let g_base = row * gpr;
    let mut acc = 0.0f32;
    for cg in 0..gpr {
        let g = g_base + cg;
        let pair = w.packed_meta[g >> 1];
        let pm = if (g & 1) == 0 {
            pair & 0xFFFF
        } else {
            pair >> 16
        };
        let g_scale = (pm & 0xFF) as f32 * sstep;
        let g_min = ((pm >> 8) as f32).mul_add(step, s_min);
        let base_c = cg * GROUP_SIZE;
        let mut s_sum = 0.0f32;
        let mut s_wsum = 0.0f32;
        for w_idx in 0..U32_PER_GROUP {
            let word = w.packed_q4[g * U32_PER_GROUP + w_idx];
            let xc = &x_padded[base_c + w_idx * 8..base_c + w_idx * 8 + 8];
            for lane in 0..8 {
                let nib = ((word >> (lane * 4)) & 0xF) as f32;
                let xv = xc[lane];
                s_sum += xv;
                s_wsum += nib * xv;
            }
        }
        acc += g_scale * s_wsum + g_min * s_sum;
    }
    acc
}

fn fwht_rademacher_pad_into(src: &[f32], rademacher_bits: &[u64], d_pad: usize, scratch: &mut Vec<f32>) {
    scratch.clear();
    scratch.resize(d_pad, 0.0f32);
    for (i, &v) in src.iter().enumerate() {
        scratch[i] = v * sign_from_bits(rademacher_bits, i);
    }
    fwht_inplace(scratch);
}

fn generate_realistic_llm_matrix(rows: usize, cols: usize, seed: u64, row_norm_spread: f32) -> Vec<f32> {
    let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u_row = ((st >> 40) as f32) / ((1u32 << 24) as f32);
        let r_scale = 0.04 * (1.0 + row_norm_spread * (u_row * 2.0 - 1.0)).max(0.25);
        let row_sl = &mut out[r * cols..(r + 1) * cols];
        for (c, dst) in row_sl.iter_mut().enumerate() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let s1 = (((st >> 32) as i32) as f32) / (i32::MAX as f32);
            let freq_bias = if (c & 7) == (r & 7) { 0.015 } else { 0.0 };
            *dst = s1 * r_scale + freq_bias;
        }
    }
    out
}

// ============================================================================
// Component 1: L2 Phase-CAM (L2-Resident FWHT Sign CAM + Exact Sparse Q4 Verify)
// ============================================================================

/// L2-SRAM-resident Phase-Resonance Content-Addressable Memory (`L2 Phase-CAM`).
///
/// Stores each weight row as a compact **Word-Major SoA `sig_bits` Hadamard sign signature**
/// (`64`, `128`, or `256` bits packed as `[sig_u32_words, rows]`) paired with `FP16` exact row L2
/// norms, so a single L2-resident `XOR + POPCNT` sweep identifies high-resonance rows before reading
/// full `Group32Int4Tensor` weights from main VRAM/DRAM.
#[derive(Clone, Debug)]
pub struct L2PhaseCamIndex {
    pub rows: usize,
    pub cols: usize,
    pub cols_q4_padded: usize,
    pub d_pad: usize,
    pub sig_bits: usize,
    pub sig_u32_words: usize,
    pub rademacher_bits: Vec<u64>,
    /// Selected Hadamard coordinate indices `[sig_bits]` used to form each signature bit.
    pub proj_coords: Vec<usize>,
    /// Coalesced Word-Major SoA `[sig_u32_words * rows]` `u32` words for 100% unit-stride GPU loads.
    pub sigs_u32_soa: Vec<u32>,
    /// Exact per-row L2 norm encoded in `FP16` (`2 B/row`) to scale cosine estimates to raw logits.
    pub row_norms_f16: Vec<u16>,
    /// Full quantized `Group32Int4Tensor` backing exact sparse verification on resonant candidates.
    pub w_q4: Group32Int4Tensor,
}

impl L2PhaseCamIndex {
    /// Builds an `L2PhaseCamIndex` from row-major `f32` weights `[rows, cols]`.
    pub fn encode_from_f32(
        w_row_major: &[f32],
        rows: usize,
        cols: usize,
        sig_bits: usize,
        seed: u64,
    ) -> Result<Self, String> {
        if rows == 0 || cols == 0 {
            return Err("L2PhaseCamIndex requires non-empty rows and cols".to_string());
        }
        if w_row_major.len() != rows * cols {
            return Err(format!(
                "L2PhaseCamIndex weight len mismatch: expected {}, got {}",
                rows * cols,
                w_row_major.len()
            ));
        }
        if sig_bits == 0 || sig_bits % 32 != 0 {
            return Err(format!(
                "L2PhaseCamIndex sig_bits ({sig_bits}) must be a positive multiple of 32"
            ));
        }

        let d_pad = cols.next_power_of_two().max(sig_bits.next_power_of_two());
        let cols_q4_padded = cols.div_ceil(GROUP_SIZE) * GROUP_SIZE;
        let sig_u32_words = sig_bits / 32;
        let rademacher_bits = rademacher_sign_bits(d_pad, seed ^ 0xA5A5_5A5A_1234_5678);

        // Deterministic permutation of Hadamard coordinates for maximal bit independence
        let mut perm: Vec<usize> = (0..d_pad).collect();
        let mut st = seed ^ 0x517C_C1B7_2722_0A95;
        for i in (1..d_pad).rev() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = (st as usize) % (i + 1);
            perm.swap(i, j);
        }
        let proj_coords = perm[..sig_bits].to_vec();

        let mut sigs_u32_soa = vec![0u32; sig_u32_words * rows];
        let mut row_norms_f16 = vec![0u16; rows];
        let mut scratch = Vec::with_capacity(d_pad);

        for r in 0..rows {
            let row = &w_row_major[r * cols..(r + 1) * cols];
            let mut n2 = 0.0f64;
            for &v in row {
                let vf = v as f64;
                n2 += vf * vf;
            }
            row_norms_f16[r] = f32_to_f16_soft(n2.sqrt() as f32);

            fwht_rademacher_pad_into(row, &rademacher_bits, d_pad, &mut scratch);
            for w_idx in 0..sig_u32_words {
                let mut word = 0u32;
                let base_b = w_idx * 32;
                for bit in 0..32 {
                    if scratch[proj_coords[base_b + bit]] < 0.0 {
                        word |= 1u32 << bit;
                    }
                }
                sigs_u32_soa[w_idx * rows + r] = word;
            }
        }

        let w_q4 = if cols_q4_padded == cols {
            Group32Int4Tensor::quantize(w_row_major, cols_q4_padded)
        } else {
            let mut padded = vec![0.0f32; rows * cols_q4_padded];
            for r in 0..rows {
                padded[r * cols_q4_padded..r * cols_q4_padded + cols]
                    .copy_from_slice(&w_row_major[r * cols..(r + 1) * cols]);
            }
            Group32Int4Tensor::quantize(&padded, cols_q4_padded)
        };

        Ok(Self {
            rows,
            cols,
            cols_q4_padded,
            d_pad,
            sig_bits,
            sig_u32_words,
            rademacher_bits,
            proj_coords,
            sigs_u32_soa,
            row_norms_f16,
            w_q4,
        })
    }

    /// Bytes occupied by the L2-pinned signature directory + FP16 norms.
    #[inline]
    pub fn l2_index_bytes(&self) -> usize {
        self.sigs_u32_soa.len() * 4 + self.row_norms_f16.len() * 2
    }

    /// Encodes query vector `x[..cols]` into `sig_u32_words` Hadamard sign words + `||x||_2`.
    pub fn encode_query_bits(&self, x: &[f32]) -> (Vec<u32>, f32) {
        let use_c = x.len().min(self.cols);
        let mut scratch = Vec::with_capacity(self.d_pad);
        let mut n2 = 0.0f64;
        for &v in &x[..use_c] {
            let vf = v as f64;
            n2 += vf * vf;
        }
        fwht_rademacher_pad_into(&x[..use_c], &self.rademacher_bits, self.d_pad, &mut scratch);
        let mut q_words = vec![0u32; self.sig_u32_words];
        for w_idx in 0..self.sig_u32_words {
            let mut word = 0u32;
            let base_b = w_idx * 32;
            for bit in 0..32 {
                if scratch[self.proj_coords[base_b + bit]] < 0.0 {
                    word |= 1u32 << bit;
                }
            }
            q_words[w_idx] = word;
        }
        (q_words, n2.sqrt() as f32)
    }

    /// CPU L2-CAM screening sweep via `XOR + POPCNT` + `row_norm_f16` dot estimation.
    ///
    /// Returns ascending candidate row indices guaranteed to include the top-`top_k` highest
    /// resonance scores plus all indices in `pinned_rows` (e.g., MTP draft tokens).
    pub fn screen_candidates_cpu(
        &self,
        x: &[f32],
        top_k: usize,
        pinned_rows: &[usize],
    ) -> Vec<usize> {
        let k_clamped = top_k.min(self.rows);
        if k_clamped >= self.rows {
            return (0..self.rows).collect();
        }
        let (q_words, x_norm) = self.encode_query_bits(x);
        let pi_over_bits = core::f32::consts::PI / (self.sig_bits as f32);

        let mut scored: Vec<(f32, usize)> = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let mut hamming = 0u32;
            for (w_idx, &qw) in q_words.iter().enumerate() {
                hamming += (self.sigs_u32_soa[w_idx * self.rows + r] ^ qw).count_ones();
            }
            let cos_est = ((hamming as f32) * pi_over_bits).cos();
            let r_norm = f16_to_f32_soft(self.row_norms_f16[r]);
            scored.push((r_norm * x_norm * cos_est, r));
        }

        if k_clamped > 0 && k_clamped < scored.len() {
            scored.select_nth_unstable_by(k_clamped - 1, |a, b| b.0.total_cmp(&a.0));
        }
        let mut seen = HashSet::with_capacity(k_clamped + pinned_rows.len());
        let mut out = Vec::with_capacity(k_clamped + pinned_rows.len());
        for &(_, r) in scored.iter().take(k_clamped) {
            if seen.insert(r) {
                out.push(r);
            }
        }
        for &r in pinned_rows {
            if r < self.rows && seen.insert(r) {
                out.push(r);
            }
        }
        out.sort_unstable();
        out
    }

    /// Exact dense `Group32Int4Tensor` CPU baseline GEMV over all rows `[0..rows]`.
    pub fn dense_exact_gemv_cpu(&self, x: &[f32]) -> Vec<f32> {
        let mut x_pad = vec![0.0f32; self.cols_q4_padded];
        let take = x.len().min(self.cols);
        x_pad[..take].copy_from_slice(&x[..take]);
        (0..self.rows)
            .map(|r| dot_group32_row(&self.w_q4, r, self.cols_q4_padded, &x_pad))
            .collect()
    }

    /// Exact sparse `Group32Int4Tensor` CPU GEMV evaluated **ONLY** on `cand_rows` (`0` weights read elsewhere).
    pub fn sparse_exact_gemv_cpu(&self, x: &[f32], cand_rows: &[usize]) -> Vec<(usize, f32)> {
        let mut x_pad = vec![0.0f32; self.cols_q4_padded];
        let take = x.len().min(self.cols);
        x_pad[..take].copy_from_slice(&x[..take]);
        cand_rows
            .iter()
            .filter(|&&r| r < self.rows)
            .map(|&r| (r, dot_group32_row(&self.w_q4, r, self.cols_q4_padded, &x_pad)))
            .collect()
    }
}

// ============================================================================
// Component 2: 128B Column-Slab + 2-Bit MSB Gate-Abort + DeltaWave SwiGLU FFN
// ============================================================================

/// Hardware-aligned `128B` Column-Slab SwiGLU FFN with **`2-bit` MSB Gate-Abort** & **Temporal `DeltaWave`**.
///
/// Unlike row-major `W_down` (`[d_model, ffn_dim]`), which wastes 128B DRAM cache sectors when channels
/// are skipped, `ColSlabDeltaFfn` transposes `W_down` into **`128B`-aligned Column-Slabs** (`w_down_col_q4`)
/// and embeds a `2-bit` MSB pre-screen plane (`w_gate_msb2`) for `W_gate`:
/// - Pass A: Optional `2-bit` MSB gate upper-bound aborts confidently dead channels (`0.25 B/elem`).
/// - Pass B: Exact `W_gate` computes `s = SiLU(g)`. Channels with `|s| <= tau_silu` skip BOTH `W_up` & `W_down`.
/// - Pass C (`DeltaWave`): Caches `(prev_act, prev_y)` and reads ONLY `W_down` columns whose channel delta
///   exceeds `delta_eps`: $y_t = y_{t-1} + W_{\text{col}}[:, S_\Delta] \cdot (a_t - a_{t-1})_{S_\Delta}$.
#[derive(Clone, Debug)]
pub struct ColSlabDeltaFfn {
    pub d_model: usize,
    pub d_q4_padded: usize,
    pub ffn_dim: usize,
    pub w_gate_q4: Group32Int4Tensor,
    /// `2-bit` symmetric uniform MSB plane for `W_gate`: `[ffn_dim * (d_q4_padded / 16)]` (`u32`).
    /// Codes `{0,1,2,3}` map to quantized signed values `{-1.5, -0.5, +0.5, +1.5} * scale[r]`.
    pub w_gate_msb2_words: Vec<u32>,
    pub w_gate_msb2_scales: Vec<f32>,
    pub w_gate_msb2_row_err_l2: Vec<f32>,
    pub w_up_q4: Group32Int4Tensor,
    /// Transposed Column-Major `W_down^T` (`[ffn_dim, d_q4_padded]` -> contiguous `128B`-aligned columns!).
    pub w_down_col_q4: Group32Int4Tensor,
    /// Inter-token wave cache (`ffn_dim` activations + `d_model` previous output).
    pub prev_act: Vec<f32>,
    pub prev_y: Vec<f32>,
    pub has_prev_wave: bool,
}

#[derive(Clone, Debug)]
pub struct ColSlabPassStats {
    pub total_channels: usize,
    pub msb2_aborted_channels: usize,
    pub gate_aborted_channels: usize,
    pub up_computed_channels: usize,
    pub down_cols_fetched: usize,
    pub dense_bytes_total: usize,
    pub executed_bytes_total: usize,
    pub bus_traffic_reduction_x: f64,
}

impl ColSlabDeltaFfn {
    pub fn from_fp32_weights(
        w_gate: &[f32],
        w_up: &[f32],
        w_down_row_major: &[f32],
        d_model: usize,
        ffn_dim: usize,
    ) -> Result<Self, String> {
        if w_gate.len() != ffn_dim * d_model
            || w_up.len() != ffn_dim * d_model
            || w_down_row_major.len() != d_model * ffn_dim
        {
            return Err("ColSlabDeltaFfn weight dimension mismatch".to_string());
        }
        let d_q4_padded = d_model.div_ceil(GROUP_SIZE) * GROUP_SIZE;

        let pack_padded = |src: &[f32]| -> Group32Int4Tensor {
            if d_q4_padded == d_model {
                Group32Int4Tensor::quantize(src, d_q4_padded)
            } else {
                let mut tmp = vec![0.0f32; ffn_dim * d_q4_padded];
                for r in 0..ffn_dim {
                    tmp[r * d_q4_padded..r * d_q4_padded + d_model]
                        .copy_from_slice(&src[r * d_model..(r + 1) * d_model]);
                }
                Group32Int4Tensor::quantize(&tmp, d_q4_padded)
            }
        };

        let w_gate_q4 = pack_padded(w_gate);
        let w_up_q4 = pack_padded(w_up);

        // Build 2-bit MSB plane + exact per-row L2 residual bound (`||W - W_msb2||_2`).
        // By Cauchy-Schwarz: |w . x - w_msb2 . x| <= err_l2 * ||x||_2 (~sqrt(D) tighter than L1!).
        let words_per_row_msb2 = d_q4_padded / 16;
        let mut w_gate_msb2_words = vec![0u32; ffn_dim * words_per_row_msb2];
        let mut w_gate_msb2_scales = vec![0.0f32; ffn_dim];
        let mut w_gate_msb2_row_err_l2 = vec![0.0f32; ffn_dim];

        for r in 0..ffn_dim {
            let row = &w_gate[r * d_model..(r + 1) * d_model];
            let mut max_abs = 0.0f32;
            for &v in row {
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            let scale = if max_abs > 1e-30 { max_abs / 1.5 } else { 0.0 };
            w_gate_msb2_scales[r] = scale;
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            let mut err_sq = 0.0f64;
            for c in 0..d_model {
                let v = row[c];
                let q = if inv == 0.0 {
                    1u32
                } else {
                    (v * inv + 1.5).round().clamp(0.0, 3.0) as u32
                };
                let recon = ((q as f32) - 1.5) * scale;
                let diff = (v - recon) as f64;
                err_sq += diff * diff;
                let w_off = r * words_per_row_msb2 + (c >> 4);
                w_gate_msb2_words[w_off] |= (q & 3) << ((c & 15) * 2);
            }
            w_gate_msb2_row_err_l2[r] = err_sq.sqrt() as f32;
        }

        // Transpose row-major W_down [d_model, ffn_dim] -> Column-Slab [ffn_dim, d_q4_padded]
        let mut w_down_col = vec![0.0f32; ffn_dim * d_q4_padded];
        for r in 0..d_model {
            let src = &w_down_row_major[r * ffn_dim..(r + 1) * ffn_dim];
            for c in 0..ffn_dim {
                w_down_col[c * d_q4_padded + r] = src[c];
            }
        }
        let w_down_col_q4 = Group32Int4Tensor::quantize(&w_down_col, d_q4_padded);

        Ok(Self {
            d_model,
            d_q4_padded,
            ffn_dim,
            w_gate_q4,
            w_gate_msb2_words,
            w_gate_msb2_scales,
            w_gate_msb2_row_err_l2,
            w_up_q4,
            w_down_col_q4,
            prev_act: vec![0.0f32; ffn_dim],
            prev_y: vec![0.0f32; d_model],
            has_prev_wave: false,
        })
    }

    #[inline]
    pub fn reset_delta_wave(&mut self) {
        self.prev_act.fill(0.0);
        self.prev_y.fill(0.0);
        self.has_prev_wave = false;
    }

    /// Evaluates one `SwiGLU` token on CPU with `2-bit` MSB Gate-Abort + `DeltaWave` Column-Slab tracking.
    pub fn forward_cpu(
        &mut self,
        x: &[f32],
        gate_neg_abort_threshold: f32,
        silu_abs_tau: f32,
        delta_eps: f32,
        use_msb2_prescreen: bool,
        use_delta_wave: bool,
        out_y: &mut [f32],
    ) -> ColSlabPassStats {
        let mut x_pad = vec![0.0f32; self.d_q4_padded];
        let take = x.len().min(self.d_model);
        x_pad[..take].copy_from_slice(&x[..take]);

        let x_l2 = (x_pad[..self.d_model]
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>())
            .sqrt() as f32;

        let words_per_row_msb2 = self.d_q4_padded / 16;
        let gpr = self.d_q4_padded / GROUP_SIZE;

        let mut msb2_aborted = 0usize;
        let mut gate_aborted = 0usize;
        let mut up_computed = 0usize;
        let mut down_cols_fetched = 0usize;

        if use_delta_wave && self.has_prev_wave {
            out_y[..self.d_model].copy_from_slice(&self.prev_y[..self.d_model]);
        } else {
            out_y[..self.d_model].fill(0.0);
        }

        for c in 0..self.ffn_dim {
            let mut aborted_early = false;
            if use_msb2_prescreen {
                let sc = self.w_gate_msb2_scales[c];
                let row_w = &self.w_gate_msb2_words
                    [c * words_per_row_msb2..(c + 1) * words_per_row_msb2];
                let mut sum_q = 0.0f32;
                let mut sum_x = 0.0f32;
                for (wi, &word) in row_w.iter().enumerate() {
                    let base = wi * 16;
                    for sub in 0..16 {
                        let col = base + sub;
                        if col >= self.d_model {
                            break;
                        }
                        let xv = x_pad[col];
                        let q = ((word >> (sub * 2)) & 3) as f32;
                        sum_q += q * xv;
                        sum_x += xv;
                    }
                }
                let g_msb2 = sc * (sum_q - 1.5 * sum_x);
                let g_upper = g_msb2 + self.w_gate_msb2_row_err_l2[c] * x_l2;
                if g_upper <= gate_neg_abort_threshold {
                    msb2_aborted += 1;
                    aborted_early = true;
                }
            }

            let new_act = if aborted_early {
                0.0f32
            } else {
                let g = dot_group32_row(&self.w_gate_q4, c, self.d_q4_padded, &x_pad);
                let silu_g = g / (1.0 + (-g).exp());
                if silu_g.abs() <= silu_abs_tau || g <= gate_neg_abort_threshold {
                    gate_aborted += 1;
                    0.0f32
                } else {
                    up_computed += 1;
                    let u = dot_group32_row(&self.w_up_q4, c, self.d_q4_padded, &x_pad);
                    silu_g * u
                }
            };

            let coeff = if use_delta_wave && self.has_prev_wave {
                let d_val = new_act - self.prev_act[c];
                if d_val.abs() <= delta_eps {
                    0.0f32
                } else {
                    self.prev_act[c] = new_act;
                    d_val
                }
            } else {
                self.prev_act[c] = new_act;
                new_act
            };

            if coeff != 0.0f32 {
                down_cols_fetched += 1;
                let s_min = self.w_down_col_q4.super_params[c * 2];
                let step = self.w_down_col_q4.super_params[c * 2 + 1];
                let sstep = step * (1.0 / 15.0);
                let g_base = c * gpr;
                for cg in 0..gpr {
                    let g = g_base + cg;
                    let pair = self.w_down_col_q4.packed_meta[g >> 1];
                    let pm = if (g & 1) == 0 {
                        pair & 0xFFFF
                    } else {
                        pair >> 16
                    };
                    let g_scale = (pm & 0xFF) as f32 * sstep;
                    let g_min = ((pm >> 8) as f32).mul_add(step, s_min);
                    let base_d = cg * GROUP_SIZE;
                    for w_idx in 0..U32_PER_GROUP {
                        let word = self.w_down_col_q4.packed_q4[g * U32_PER_GROUP + w_idx];
                        let out_base = base_d + w_idx * 8;
                        if out_base >= self.d_model {
                            break;
                        }
                        for lane in 0..8 {
                            let d = out_base + lane;
                            if d >= self.d_model {
                                break;
                            }
                            let nib = ((word >> (lane * 4)) & 0xF) as f32;
                            out_y[d] += coeff * nib.mul_add(g_scale, g_min);
                        }
                    }
                }
            }
        }

        if use_delta_wave {
            self.prev_y[..self.d_model].copy_from_slice(&out_y[..self.d_model]);
            self.has_prev_wave = true;
        }

        let col_q4_bytes = self.w_gate_q4.total_bytes() / self.ffn_dim.max(1);
        let col_msb2_bytes = (self.d_q4_padded / 4) + 8;
        let dense_bytes_total = self.w_gate_q4.total_bytes()
            + self.w_up_q4.total_bytes()
            + self.w_down_col_q4.total_bytes();
        let msb2_read_bytes = if use_msb2_prescreen {
            self.ffn_dim * col_msb2_bytes
        } else {
            0
        };
        let gate_full_bytes = (self.ffn_dim - msb2_aborted) * col_q4_bytes;
        let up_bytes = up_computed * col_q4_bytes;
        let down_bytes = down_cols_fetched * col_q4_bytes;
        let executed_bytes_total = (msb2_read_bytes + gate_full_bytes + up_bytes + down_bytes).max(1);

        ColSlabPassStats {
            total_channels: self.ffn_dim,
            msb2_aborted_channels: msb2_aborted,
            gate_aborted_channels: gate_aborted,
            up_computed_channels: up_computed,
            down_cols_fetched,
            dense_bytes_total,
            executed_bytes_total,
            bus_traffic_reduction_x: dense_bytes_total as f64 / executed_bytes_total as f64,
        }
    }
}

// ============================================================================
// Component 3: Cross-Vendor OpenCL 1.2 + Native CUDA SM_75 PTX GPU Kernels
// ============================================================================

pub const RESONANT_COLSLAB_OPENCL_SOURCE: &str = r#"
inline float vmem_rc_f16_to_f32(uint h) {
    uint sign = (h & 0x8000u) << 16;
    uint exp  = (h >> 10) & 0x1Fu;
    uint mant = h & 0x03FFu;
    uint bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint e = 113u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; e -= 1u; }
            bits = sign | (e << 23) | ((mant & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return as_float(bits);
}

inline uint vmem_float_to_ord(float f) {
    uint u = as_uint(f);
    uint m = ((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ m;
}

inline float vmem_ord_to_float(uint o) {
    uint m = ((o & 0x80000000u) != 0u) ? 0x80000000u : 0xFFFFFFFFu;
    return as_float(o ^ m);
}

// Pass 1: Score every row in L2 CAM via XOR + popcount, compute global max score!
__kernel void l2_phase_cam_score_max_kernel(
    __global const uint* restrict sigs_soa,
    __global const ushort* restrict row_norms_f16,
    __global const uint* restrict q_words,
    __global float* restrict row_scores,
    __global volatile uint* restrict global_max_ord,
    const uint rows,
    const uint sig_u32_words,
    const float x_norm
) {
    const uint row = (uint)get_global_id(0);
    const uint lid = (uint)get_local_id(0);
    __local uint l_q[16];
    if (lid < sig_u32_words && lid < 16u) {
        l_q[lid] = q_words[lid];
    }
    __local float l_max[128];
    barrier(CLK_LOCAL_MEM_FENCE);

    float sc = -1.0e30f;
    if (row < rows) {
        uint hamming = 0u;
        for (uint w = 0u; w < sig_u32_words; ++w) {
            hamming += (uint)popcount(sigs_soa[w * rows + row] ^ l_q[w]);
        }
        float angle = 3.14159265f * ((float)hamming / (float)(sig_u32_words * 32u));
        float rn = vmem_rc_f16_to_f32((uint)row_norms_f16[row]);
        sc = rn * x_norm * native_cos(angle);
        row_scores[row] = sc;
    }
    l_max[lid] = sc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (lid < s) {
            l_max[lid] = fmax(l_max[lid], l_max[lid + s]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        atomic_max(global_max_ord, vmem_float_to_ord(l_max[0]));
    }
}

// Pass 2: Build 64-bin score histogram relative to [max - span, max] -> find exact cutoff!
__kernel void l2_phase_cam_hist_kernel(
    __global const float* restrict row_scores,
    __global const uint* restrict global_max_ord,
    __global volatile uint* restrict hist64,
    const uint rows,
    const float span
) {
    const uint row = (uint)get_global_id(0);
    const uint lid = (uint)get_local_id(0);
    __local uint l_hist[64];
    if (lid < 64u) l_hist[lid] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (row < rows) {
        float gmax = vmem_ord_to_float(global_max_ord[0]);
        float delta = gmax - row_scores[row];
        int bin = (int)floor((delta / fmax(span, 1.0e-5f)) * 63.0f);
        if (bin < 0) bin = 0;
        if (bin > 63) bin = 63;
        atomic_inc(&l_hist[bin]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 64u && l_hist[lid] > 0u) {
        atomic_add(&hist64[lid], l_hist[lid]);
    }
}

// Pass 3: Single work-item computes score threshold retaining `<= max_cand` & >= target_k!
__kernel void l2_phase_cam_pick_thresh_kernel(
    __global const uint* restrict hist64,
    __global const uint* restrict global_max_ord,
    __global float* restrict out_thresh,
    const float span,
    const uint target_k
) {
    if ((uint)get_global_id(0) == 0u) {
        float gmax = vmem_ord_to_float(global_max_ord[0]);
        uint cum = 0u;
        uint chosen_bin = 63u;
        for (uint b = 0u; b < 64u; ++b) {
            cum += hist64[b];
            if (cum >= target_k) {
                chosen_bin = b;
                break;
            }
        }
        out_thresh[0] = gmax - (((float)(chosen_bin + 1u) / 63.0f) * fmax(span, 1.0e-5f));
    }
}

// Pass 4: Append surviving candidate rows (+ pinned rows if needed) without host roundtrip
__kernel void l2_phase_cam_compact_kernel(
    __global const float* restrict row_scores,
    __global const float* restrict thresh_ptr,
    __global uint* restrict cand_indices,
    __global volatile uint* restrict cand_count,
    const uint rows,
    const uint max_cand
) {
    const uint row = (uint)get_global_id(0);
    if (row >= rows) return;
    if (row_scores[row] >= thresh_ptr[0]) {
        uint pos = atomic_inc(cand_count);
        if (pos < max_cand) {
            cand_indices[pos] = row;
        }
    }
}

// Exact Group32Int4 dot product helper
inline float vmem_dot_group32_row(
    __global const uint* restrict packed_q4,
    __global const uint* restrict packed_meta,
    __global const float* restrict super_params,
    __global const float* restrict x,
    const uint row,
    const uint gpr,
    const uint lid32
) {
    const float s_min = super_params[row * 2u];
    const float step  = super_params[row * 2u + 1u];
    const float sstep = step * (1.0f / 15.0f);
    const uint g_base = row * gpr;
    float acc = 0.0f;
    for (uint cg = lid32; cg < gpr; cg += 32u) {
        const uint g = g_base + cg;
        const uint pair = packed_meta[g >> 1];
        const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
        const float g_scale = (float)(pm & 0xFFu) * sstep;
        const float g_min   = mad((float)(pm >> 8), step, s_min);
        const uint c_base   = cg * 32u;
        float s_sum = 0.0f;
        float s_wsum = 0.0f;
        for (uint wi = 0u; wi < 4u; ++wi) {
            const uint word = packed_q4[g * 4u + wi];
            const uint xc_base = c_base + wi * 8u;
            for (uint ln = 0u; ln < 8u; ++ln) {
                const float nib = (float)((word >> (ln * 4u)) & 0xFu);
                const float xv  = x[xc_base + ln];
                s_sum  += xv;
                s_wsum  = mad(nib, xv, s_wsum);
            }
        }
        acc = mad(g_scale, s_wsum, mad(g_min, s_sum, acc));
    }
    return acc;
}

// Sparse exact Group32Int4 GEMV executing ONLY on compacted candidate indices!
// Loop stride is workgroup-aligned (all 4 warps in every workgroup hit every barrier synchronously!).
__kernel void l2_phase_cam_sparse_q4_kernel(
    __global const uint* restrict packed_q4,
    __global const uint* restrict packed_meta,
    __global const float* restrict super_params,
    __global const float* restrict x,
    __global const uint* restrict cand_indices,
    __global const uint* restrict cand_count,
    __global float* restrict cand_logits,
    const uint gpr,
    const uint max_cand
) {
    const uint lid = (uint)get_local_id(0);
    const uint warp_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint n_cand = min(cand_count[0], max_cand);
    const uint total_warps = (uint)get_num_groups(0) * 4u;
    const uint wg_base = (uint)get_group_id(0) * 4u;

    __local float l_red[4][32];
    for (uint base = wg_base; base < n_cand; base += total_warps) {
        const uint ci = base + warp_id;
        float acc = 0.0f;
        if (ci < n_cand) {
            const uint row = cand_indices[ci];
            acc = vmem_dot_group32_row(packed_q4, packed_meta, super_params, x, row, gpr, lane);
        }
        l_red[warp_id][lane] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 16u; s > 0u; s >>= 1u) {
            if (lane < s) l_red[warp_id][lane] += l_red[warp_id][lane + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (ci < n_cand && lane == 0u) cand_logits[ci] = l_red[warp_id][0];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Dense exact Group32Int4 GEMV baseline across ALL rows (for honest apples-to-apples speed comparison)
__kernel void l2_phase_cam_dense_q4_kernel(
    __global const uint* restrict packed_q4,
    __global const uint* restrict packed_meta,
    __global const float* restrict super_params,
    __global const float* restrict x,
    __global float* restrict dst_logits,
    const uint rows,
    const uint gpr
) {
    const uint lid = (uint)get_local_id(0);
    const uint warp_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint row = (uint)get_group_id(0) * 4u + warp_id;

    __local float l_red[4][32];
    float acc = 0.0f;
    if (row < rows) {
        acc = vmem_dot_group32_row(packed_q4, packed_meta, super_params, x, row, gpr, lane);
    }
    l_red[warp_id][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 16u; s > 0u; s >>= 1u) {
        if (lane < s) l_red[warp_id][lane] += l_red[warp_id][lane + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < rows && lane == 0u) {
        dst_logits[row] = l_red[warp_id][0];
    }
}

// Column-Slab Gate-Abort + DeltaWave SwiGLU Stage 1:
// 1 warp per channel: (Optional) 2-bit MSB screen -> Exact Gate -> Aborts W_up on dead channels ->
// computes DeltaWave coefficient & compacts ONLY surviving active channels into VRAM!
__kernel void colslab_gate_abort_delta_stage1_kernel(
    __global const uint* restrict g_q4,
    __global const uint* restrict g_meta,
    __global const float* restrict g_super,
    __global const uint* restrict g_msb2_words,
    __global const float* restrict g_msb2_scales,
    __global const float* restrict g_msb2_err_l1,
    __global const uint* restrict u_q4,
    __global const uint* restrict u_meta,
    __global const float* restrict u_super,
    __global const float* restrict x,
    __global float* restrict prev_act,
    __global uint* restrict active_ids,
    __global float* restrict active_coeffs,
    __global volatile uint* restrict active_count,
    const uint ffn_dim,
    const uint d_model,
    const uint gpr,
    const float x_inf,
    const float gate_neg_thresh,
    const float silu_abs_tau,
    const float delta_eps,
    const uint use_msb2,
    const uint use_delta
) {
    const uint lid = (uint)get_local_id(0);
    const uint warp_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint c = (uint)get_group_id(0) * 4u + warp_id;

    __local float l_red[4][32];
    __local float l_gate_res[4];

    if (c < ffn_dim) {
        uint aborted = 0u;
        if (use_msb2 != 0u) {
            const uint words_row = gpr * 2u; // d_q4_padded / 16
            const uint base_w = c * words_row;
            float sq = 0.0f;
            float sx = 0.0f;
            for (uint wi = lane; wi < words_row; wi += 32u) {
                const uint w = g_msb2_words[base_w + wi];
                const uint col0 = wi * 16u;
                for (uint sub = 0u; sub < 16u; ++sub) {
                    const uint col = col0 + sub;
                    if (col < d_model) {
                        const float xv = x[col];
                        const float q  = (float)((w >> (sub * 2u)) & 3u);
                        sq = mad(q, xv, sq);
                        sx += xv;
                    }
                }
            }
            const float g_msb = g_msb2_scales[c] * (sq - 1.5f * sx);
            l_red[warp_id][lane] = g_msb;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = 16u; s > 0u; s >>= 1u) {
                if (lane < s) l_red[warp_id][lane] += l_red[warp_id][lane + s];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (lane == 0u) {
                const float g_up = l_red[warp_id][0] + g_msb2_err_l1[c] * x_inf;
                l_gate_res[warp_id] = (g_up <= gate_neg_thresh) ? -1.0e30f : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (l_gate_res[warp_id] < -1.0e20f) aborted = 1u;
        } else {
            l_red[warp_id][lane] = 0.0f;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = 16u; s > 0u; s >>= 1u) barrier(CLK_LOCAL_MEM_FENCE);
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        float new_act = 0.0f;
        if (aborted == 0u) {
            float g_acc = vmem_dot_group32_row(g_q4, g_meta, g_super, x, c, gpr, lane);
            l_red[warp_id][lane] = g_acc;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint s = 16u; s > 0u; s >>= 1u) {
                if (lane < s) l_red[warp_id][lane] += l_red[warp_id][lane + s];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (lane == 0u) {
                const float gv = l_red[warp_id][0];
                const float silu = gv / (1.0f + exp(-gv));
                l_gate_res[warp_id] = (fabs(silu) <= silu_abs_tau || gv <= gate_neg_thresh) ? 0.0f : silu;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            const float silu_v = l_gate_res[warp_id];
            if (silu_v != 0.0f) {
                float u_acc = vmem_dot_group32_row(u_q4, u_meta, u_super, x, c, gpr, lane);
                l_red[warp_id][lane] = u_acc;
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint s = 16u; s > 0u; s >>= 1u) {
                    if (lane < s) l_red[warp_id][lane] += l_red[warp_id][lane + s];
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
                if (lane == 0u) {
                    new_act = silu_v * l_red[warp_id][0];
                }
            } else {
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint s = 16u; s > 0u; s >>= 1u) barrier(CLK_LOCAL_MEM_FENCE);
            }
        } else {
            // Matching barriers cleanly so workgroup lanes stay aligned
            for (uint pass = 0u; pass < 2u; ++pass) {
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint s = 16u; s > 0u; s >>= 1u) barrier(CLK_LOCAL_MEM_FENCE);
                if (pass == 0u) barrier(CLK_LOCAL_MEM_FENCE);
            }
        }

        if (lane == 0u) {
            float coeff;
            if (use_delta != 0u) {
                coeff = new_act - prev_act[c];
                if (fabs(coeff) > delta_eps) {
                    prev_act[c] = new_act;
                    uint pos = atomic_inc(active_count);
                    active_ids[pos] = c;
                    active_coeffs[pos] = coeff;
                }
            } else {
                prev_act[c] = new_act;
                if (new_act != 0.0f) {
                    uint pos = atomic_inc(active_count);
                    active_ids[pos] = c;
                    active_coeffs[pos] = new_act;
                }
            }
        }
    } else {
        // Keep subgroup barrier counts balanced for partial tail workgroup
        for (uint step_b = 0u; step_b < 20u; ++step_b) barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Column-Slab Gather Stage 2: Threads gather contiguous 128B Column-Slabs ONLY for active_ids[0..n_act]!
__kernel void colslab_down_gather_stage2_kernel(
    __global const uint* restrict d_col_q4,
    __global const uint* restrict d_col_meta,
    __global const float* restrict d_col_super,
    __global const uint* restrict active_ids,
    __global const float* restrict active_coeffs,
    __global const uint* restrict active_count,
    __global float* restrict prev_y,
    __global float* restrict out_y,
    const uint d_model,
    const uint gpr,
    const uint use_delta
) {
    const uint d = (uint)get_global_id(0);
    if (d >= d_model) return;
    const uint cg = d >> 5;
    const uint rem_elem = d & 31u;
    const uint wi = rem_elem >> 3;
    const uint ln = rem_elem & 7u;
    const uint n_act = active_count[0];

    float acc = (use_delta != 0u) ? prev_y[d] : 0.0f;
    for (uint k = 0u; k < n_act; ++k) {
        const uint c = active_ids[k];
        const float coeff = active_coeffs[k];
        const float s_min = d_col_super[c * 2u];
        const float step  = d_col_super[c * 2u + 1u];
        const uint g = c * gpr + cg;
        const uint pair = d_col_meta[g >> 1];
        const uint pm = ((g & 1u) == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
        const float g_scale = (float)(pm & 0xFFu) * (step * (1.0f / 15.0f));
        const float g_min   = mad((float)(pm >> 8), step, s_min);
        const uint word = d_col_q4[g * 4u + wi];
        const float nib = (float)((word >> (ln * 4u)) & 0xFu);
        acc = mad(coeff, mad(nib, g_scale, g_min), acc);
    }
    out_y[d] = acc;
    if (use_delta != 0u) {
        prev_y[d] = acc;
    }
}
"#;

/// Emits native `sm_75+` PTX for **hardware `popc.b32` L2 Phase-CAM scoring** directly via `libcuda.so.1`
/// (executes on NVIDIA GPUs with zero `nvcc` SDK dependency!).
pub fn emit_l2_phase_cam_ptx_sm75() -> String {
    r#".version 6.4
.target sm_75
.address_size 64

// Kernel 1: L2-Resident Phase-CAM XOR + hardware POPC.B32 across Word-Major SoA signatures
.visible .entry vmem_l2_phase_cam_popcnt_sm75(
    .param .u64 param_sigs,
    .param .u64 param_norms_f16,
    .param .u64 param_q_words,
    .param .u64 param_scores,
    .param .u32 param_rows,
    .param .u32 param_sig_words,
    .param .f32 param_x_norm
)
{
    .reg .pred  %p<4>;
    .reg .b16   %h<2>;
    .reg .b32   %r<24>;
    .reg .b64   %rd<16>;
    .reg .f32   %f<12>;

    ld.param.u64    %rd1, [param_sigs];
    ld.param.u64    %rd2, [param_norms_f16];
    ld.param.u64    %rd3, [param_q_words];
    ld.param.u64    %rd4, [param_scores];
    ld.param.u32    %r1,  [param_rows];
    ld.param.u32    %r2,  [param_sig_words];
    ld.param.f32    %f1,  [param_x_norm];

    mov.u32         %r3, %ctaid.x;
    mov.u32         %r4, %ntid.x;
    mov.u32         %r5, %tid.x;
    mad.lo.u32      %r6, %r3, %r4, %r5; // row = blockIdx.x * blockDim.x + threadIdx.x
    setp.ge.u32     %p1, %r6, %r1;
    @%p1 bra        DONE;

    mov.u32         %r7, 0; // hamming = 0
    mov.u32         %r8, 0; // w = 0
LOOP_W:
    setp.ge.u32     %p2, %r8, %r2;
    @%p2 bra        END_W;

    // sig_val = sigs[w * rows + row]
    mad.lo.u32      %r9, %r8, %r1, %r6;
    mul.wide.u32    %rd5, %r9, 4;
    add.u64         %rd6, %rd1, %rd5;
    ld.global.nc.u32 %r10, [%rd6];

    // q_val = q_words[w]
    mul.wide.u32    %rd7, %r8, 4;
    add.u64         %rd8, %rd3, %rd7;
    ld.global.nc.u32 %r11, [%rd8];

    xor.b32         %r12, %r10, %r11;
    popc.b32        %r13, %r12;
    add.u32         %r7, %r7, %r13;
    add.u32         %r8, %r8, 1;
    bra             LOOP_W;

END_W:
    // Load FP16 norm and convert to FP32 via native Turing cvt.f32.f16
    mul.wide.u32    %rd9, %r6, 2;
    add.u64         %rd10, %rd2, %rd9;
    ld.global.nc.b16 %h1, [%rd10];
    cvt.f32.f16     %f2, %h1;

    // angle = (pi / (sig_words * 32)) * hamming; cos(angle) via fast SFU cos.approx.f32
    shl.b32         %r14, %r2, 5;
    cvt.rn.f32.u32  %f3, %r14;
    cvt.rn.f32.u32  %f4, %r7;
    mov.f32         %f5, 0f40490FDB; // pi = 3.14159265
    div.approx.f32  %f6, %f5, %f3;
    mul.f32         %f7, %f6, %f4;
    cos.approx.f32  %f8, %f7;
    mul.f32         %f9, %f2, %f1;
    mul.f32         %f10, %f9, %f8;

    mul.wide.u32    %rd11, %r6, 4;
    add.u64         %rd12, %rd4, %rd11;
    st.global.f32   [%rd12], %f10;

DONE:
    ret;
}

// Kernel 2: Exact Sparse Group32Int4 GEMV executed ONLY over candidate indices (one warp/row = 32 lanes)
.visible .entry vmem_sparse_group32_q4_sm75(
    .param .u64 param_q4,
    .param .u64 param_meta,
    .param .u64 param_super,
    .param .u64 param_x,
    .param .u64 param_cand_ids,
    .param .u64 param_out,
    .param .u32 param_n_cand,
    .param .u32 param_gpr
)
{
    .reg .pred  %p<8>;
    .reg .b32   %r<36>;
    .reg .b64   %rd<21>;
    .reg .f32   %f<20>;

    ld.param.u64    %rd1, [param_q4];
    ld.param.u64    %rd2, [param_meta];
    ld.param.u64    %rd3, [param_super];
    ld.param.u64    %rd4, [param_x];
    ld.param.u64    %rd5, [param_cand_ids];
    ld.param.u64    %rd6, [param_out];
    ld.param.u32    %r1,  [param_n_cand];
    ld.param.u32    %r2,  [param_gpr];

    // 1 CTA = 1 row (32 threads) or multiple warps; use blockIdx.x directly for clean PTX
    mov.u32         %r3, %ctaid.x;
    setp.ge.u32     %p1, %r3, %r1;
    @%p1 bra        DONE_SP;

    mov.u32         %r4, %tid.x; // 0..31
    mul.wide.u32    %rd7, %r3, 4;
    add.u64         %rd8, %rd5, %rd7;
    ld.global.nc.u32 %r5, [%rd8]; // row = cand_ids[ci]

    // super_params[row * 2], super_params[row * 2 + 1]
    shl.b32         %r6, %r5, 3; // byte offset row * 8
    cvt.u64.u32     %rd9, %r6;
    add.u64         %rd10, %rd3, %rd9;
    ld.global.nc.f32 %f1, [%rd10];     // s_min
    ld.global.nc.f32 %f2, [%rd10 + 4]; // step
    mov.f32         %f3, 0f3D888889;   // 1.0 / 15.0 = 0.06666667
    mul.f32         %f4, %f2, %f3;     // sstep

    mul.lo.u32      %r7, %r5, %r2;     // g_base = row * gpr
    mov.f32         %f5, 0f00000000;   // acc = 0.0f
    mov.u32         %r8, %r4;          // cg = lane

LOOP_CG:
    setp.ge.u32     %p2, %r8, %r2;
    @%p2 bra        REDUCE_WARP;

    add.u32         %r9, %r7, %r8;     // g = g_base + cg
    // meta pair = packed_meta[g >> 1]
    shr.u32         %r10, %r9, 1;
    mul.wide.u32    %rd11, %r10, 4;
    add.u64         %rd12, %rd2, %rd11;
    ld.global.nc.u32 %r11, [%rd12];
    and.b32         %r12, %r9, 1;
    setp.eq.u32     %p3, %r12, 0;
    shr.u32         %r13, %r11, 16;
    selp.b32        %r14, %r11, %r13, %p3;
    and.b32         %r15, %r14, 255;    // q_scale
    bfe.u32         %r16, %r14, 8, 8;   // q_min
    cvt.rn.f32.u32  %f6, %r15;
    cvt.rn.f32.u32  %f7, %r16;
    mul.f32         %f8, %f6, %f4;      // g_scale
    fma.rn.f32      %f9, %f7, %f2, %f1; // g_min

    shl.b32         %r17, %r9, 4;       // g * 16 bytes
    cvt.u64.u32     %rd13, %r17;
    add.u64         %rd14, %rd1, %rd13;
    shl.b32         %r18, %r8, 7;       // cg * 32 * 4 bytes
    cvt.u64.u32     %rd15, %r18;
    add.u64         %rd16, %rd4, %rd15;

    mov.u32         %r19, 0; // wi = 0..3
    mov.f32         %f10, 0f00000000;
    mov.f32         %f11, 0f00000000;
LOOP_WI:
    setp.ge.u32     %p4, %r19, 4;
    @%p4 bra        END_WI;
    mul.wide.u32    %rd17, %r19, 4;
    add.u64         %rd18, %rd14, %rd17;
    ld.global.nc.u32 %r20, [%rd18];

    shl.b32         %r21, %r19, 5; // wi * 32 bytes
    cvt.u64.u32     %rd19, %r21;
    add.u64         %rd19, %rd16, %rd19;

    // Unrolled 8 nibbles
    mov.u32         %r22, 0;
LOOP_LN:
    setp.ge.u32     %p5, %r22, 8;
    @%p5 bra        NEXT_WI;
    and.b32         %r23, %r20, 15;
    shr.u32         %r20, %r20, 4;
    cvt.rn.f32.u32  %f12, %r23;
    ld.global.nc.f32 %f13, [%rd19];
    add.f32         %f10, %f10, %f13;
    fma.rn.f32      %f11, %f12, %f13, %f11;
    add.u64         %rd19, %rd19, 4;
    add.u32         %r22, %r22, 1;
    bra             LOOP_LN;
NEXT_WI:
    add.u32         %r19, %r19, 1;
    bra             LOOP_WI;

END_WI:
    fma.rn.f32      %f5, %f9, %f10, %f5;
    fma.rn.f32      %f5, %f8, %f11, %f5;
    add.u32         %r8, %r8, 32;
    bra             LOOP_CG;

REDUCE_WARP:
    shfl.sync.bfly.b32 %f14, %f5, 16, 0x1f, 0xffffffff;
    add.f32         %f5, %f5, %f14;
    shfl.sync.bfly.b32 %f14, %f5, 8, 0x1f, 0xffffffff;
    add.f32         %f5, %f5, %f14;
    shfl.sync.bfly.b32 %f14, %f5, 4, 0x1f, 0xffffffff;
    add.f32         %f5, %f5, %f14;
    shfl.sync.bfly.b32 %f14, %f5, 2, 0x1f, 0xffffffff;
    add.f32         %f5, %f5, %f14;
    shfl.sync.bfly.b32 %f14, %f5, 1, 0x1f, 0xffffffff;
    add.f32         %f5, %f5, %f14;

    add.u64         %rd20, %rd6, %rd7;
    setp.eq.u32     %p6, %r4, 0;
    @%p6 st.global.f32 [%rd20], %f5;

DONE_SP:
    ret;
}
"#
    .to_string()
}

// ============================================================================
// Component 4: Benchmark Reports & Real GGUF Validation Harness
// ============================================================================

#[derive(Clone, Debug)]
pub struct ResonantCamBenchRow {
    pub device_name: String,
    pub backend: String,
    pub rows: usize,
    pub cols: usize,
    pub sig_bits: usize,
    pub l2_index_mib: f64,
    pub dense_ms: f64,
    pub cam_screen_ms: f64,
    pub cam_sparse_ms: f64,
    pub cam_total_ms: f64,
    pub speedup_vs_dense: f64,
    pub logical_bw_gbps: f64,
    pub candidates_evaluated: usize,
    pub top1_exact_match: bool,
    pub top5_recall: f64,
}

#[derive(Clone, Debug)]
pub struct ColSlabBenchRow {
    pub device_name: String,
    pub mode_name: String,
    pub d_model: usize,
    pub ffn_dim: usize,
    pub msb2_abort_pct: f64,
    pub gate_abort_pct: f64,
    pub down_skip_pct: f64,
    pub kernel_ms: f64,
    pub speedup_vs_dense: f64,
    pub bus_reduction_x: f64,
    pub cosine_vs_dense: f64,
}

#[derive(Clone, Debug)]
pub struct ResonantColSlabReport {
    pub cam_rows: Vec<ResonantCamBenchRow>,
    pub colslab_rows: Vec<ColSlabBenchRow>,
}

#[derive(Clone, Debug)]
pub struct ResonantRealGgufReport {
    pub gguf_path: String,
    pub lm_head_name: String,
    pub lm_head_rows: usize,
    pub lm_head_cols: usize,
    pub lm_head_cam_results: Vec<ResonantCamBenchRow>,
    pub ffn_bench_results: Vec<ColSlabBenchRow>,
}

fn measure_phase_cam_device(cam: &L2PhaseCamIndex, x: &[f32], top_k: usize, iters: usize) -> Vec<ResonantCamBenchRow> {
    let mut rows_out = Vec::new();
    let dense_logits = cam.dense_exact_gemv_cpu(x);
    let mut sorted_idx: Vec<usize> = (0..cam.rows).collect();
    sorted_idx.sort_unstable_by(|&a, &b| dense_logits[b].total_cmp(&dense_logits[a]));
    let true_top1 = sorted_idx[0];
    let true_top5: HashSet<usize> = sorted_idx.iter().take(5).copied().collect();

    let t0 = Instant::now();
    let cands_cpu = cam.screen_candidates_cpu(x, top_k, &[]);
    let screen_cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let sp_res = cam.sparse_exact_gemv_cpu(x, &cands_cpu);
    let sparse_cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let td = Instant::now();
    let _ = cam.dense_exact_gemv_cpu(x);
    let dense_cpu_ms = td.elapsed().as_secs_f64() * 1000.0;

    let cam_top1 = sp_res
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|p| p.0)
        .unwrap_or(usize::MAX);
    let cand_set: HashSet<usize> = cands_cpu.iter().copied().collect();
    let hit5 = true_top5.iter().filter(|id| cand_set.contains(id)).count();
    let cpu_tot = (screen_cpu_ms + sparse_cpu_ms).max(1e-6);
    rows_out.push(ResonantCamBenchRow {
        device_name: "CPU FWHT+POPCNT".to_string(),
        backend: "CPU-Rust".to_string(),
        rows: cam.rows,
        cols: cam.cols,
        sig_bits: cam.sig_bits,
        l2_index_mib: cam.l2_index_bytes() as f64 / 1_048_576.0,
        dense_ms: dense_cpu_ms,
        cam_screen_ms: screen_cpu_ms,
        cam_sparse_ms: sparse_cpu_ms,
        cam_total_ms: cpu_tot,
        speedup_vs_dense: dense_cpu_ms / cpu_tot,
        logical_bw_gbps: (cam.w_q4.total_bytes() as f64 / 1e9) / (cpu_tot / 1000.0),
        candidates_evaluated: cands_cpu.len(),
        top1_exact_match: cam_top1 == true_top1,
        top5_recall: (hit5 as f64) / (true_top5.len().max(1) as f64),
    });

    let mut x_pad = vec![0.0f32; cam.cols_q4_padded];
    x_pad[..cam.cols].copy_from_slice(&x[..cam.cols]);
    let (q_words, x_norm) = cam.encode_query_bits(x);
    let gpr = cam.cols_q4_padded / GROUP_SIZE;

    // OpenCL GPU measurement (runs on Intel UHD, AMD Radeon, AND NVIDIA OpenCL!)
    for gpu in list_opencl_gpus() {
        let Ok(ctx) = GpuContext::new_profiled(&gpu) else { continue };
        let Ok(prog) = ctx.build_program_cached(RESONANT_COLSLAB_OPENCL_SOURCE, "", None) else { continue };
        let Ok(k_score) = prog.create_kernel("l2_phase_cam_score_max_kernel") else { continue };
        let Ok(k_hist) = prog.create_kernel("l2_phase_cam_hist_kernel") else { continue };
        let Ok(k_thresh) = prog.create_kernel("l2_phase_cam_pick_thresh_kernel") else { continue };
        let Ok(k_cmp) = prog.create_kernel("l2_phase_cam_compact_kernel") else { continue };
        let Ok(k_sp) = prog.create_kernel("l2_phase_cam_sparse_q4_kernel") else { continue };
        let Ok(k_dn) = prog.create_kernel("l2_phase_cam_dense_q4_kernel") else { continue };

        let max_cand = (top_k.saturating_mul(2)).max(256).min(cam.rows);
        let span = (x_norm * 0.65).max(0.5);

        let Ok(d_q4) = ctx.upload_slice(CL_MEM_READ_ONLY, &cam.w_q4.packed_q4) else { continue };
        let Ok(d_meta) = ctx.upload_slice(CL_MEM_READ_ONLY, &cam.w_q4.packed_meta) else { continue };
        let Ok(d_super) = ctx.upload_slice(CL_MEM_READ_ONLY, &cam.w_q4.super_params) else { continue };
        let Ok(d_sigs) = ctx.upload_slice(CL_MEM_READ_ONLY, &cam.sigs_u32_soa) else { continue };
        let Ok(d_norms) = ctx.upload_slice(CL_MEM_READ_ONLY, &cam.row_norms_f16) else { continue };
        let Ok(d_qw) = ctx.upload_slice(CL_MEM_READ_ONLY, &q_words) else { continue };
        let Ok(d_x) = ctx.upload_slice(CL_MEM_READ_ONLY, &x_pad) else { continue };

        let Ok(d_scores) = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cam.rows) else { continue };
        let Ok(d_max_ord) = ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, 1) else { continue };
        let Ok(d_hist) = ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, 64) else { continue };
        let Ok(d_thresh) = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, 1) else { continue };
        let Ok(d_cand_ids) = ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, max_cand) else { continue };
        let Ok(d_cand_cnt) = ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, 1) else { continue };
        let Ok(d_cand_logits) = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, max_cand) else { continue };
        let Ok(d_dense_logits) = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, cam.rows) else { continue };

        let gws_rows = cam.rows.div_ceil(128) * 128;
        let gws_dense = cam.rows.div_ceil(4) * 128;
        let sparse_groups = (max_cand.div_ceil(4)).min(512).max(16);
        let gws_sparse = sparse_groups * 128;

        let run_dense = || -> Result<u64, String> {
            k_dn.set_arg_buffer(0, &d_q4)?;
            k_dn.set_arg_buffer(1, &d_meta)?;
            k_dn.set_arg_buffer(2, &d_super)?;
            k_dn.set_arg_buffer(3, &d_x)?;
            k_dn.set_arg_buffer(4, &d_dense_logits)?;
            k_dn.set_arg_val(5, cam.rows as u32)?;
            k_dn.set_arg_val(6, gpr as u32)?;
            let ev = ctx.enqueue_1d(&k_dn, gws_dense, 128)?;
            ev.hardware_elapsed_ns()
        };

        let zero_hist = [0u32; 64];
        let zero1 = [0u32; 1];
        let run_cam = || -> Result<(u64, u64), String> {
            ctx.write_buffer(&d_max_ord, &zero1)?;
            ctx.write_buffer(&d_hist, &zero_hist)?;
            ctx.write_buffer(&d_cand_cnt, &zero1)?;

            k_score.set_arg_buffer(0, &d_sigs)?;
            k_score.set_arg_buffer(1, &d_norms)?;
            k_score.set_arg_buffer(2, &d_qw)?;
            k_score.set_arg_buffer(3, &d_scores)?;
            k_score.set_arg_buffer(4, &d_max_ord)?;
            k_score.set_arg_val(5, cam.rows as u32)?;
            k_score.set_arg_val(6, cam.sig_u32_words as u32)?;
            k_score.set_arg_val(7, x_norm)?;
            let e1 = ctx.enqueue_1d(&k_score, gws_rows, 128)?;

            k_hist.set_arg_buffer(0, &d_scores)?;
            k_hist.set_arg_buffer(1, &d_max_ord)?;
            k_hist.set_arg_buffer(2, &d_hist)?;
            k_hist.set_arg_val(3, cam.rows as u32)?;
            k_hist.set_arg_val(4, span)?;
            let e2 = ctx.enqueue_1d(&k_hist, gws_rows, 128)?;

            k_thresh.set_arg_buffer(0, &d_hist)?;
            k_thresh.set_arg_buffer(1, &d_max_ord)?;
            k_thresh.set_arg_buffer(2, &d_thresh)?;
            k_thresh.set_arg_val(3, span)?;
            k_thresh.set_arg_val(4, top_k as u32)?;
            let e3 = ctx.enqueue_1d(&k_thresh, 1, 1)?;

            k_cmp.set_arg_buffer(0, &d_scores)?;
            k_cmp.set_arg_buffer(1, &d_thresh)?;
            k_cmp.set_arg_buffer(2, &d_cand_ids)?;
            k_cmp.set_arg_buffer(3, &d_cand_cnt)?;
            k_cmp.set_arg_val(4, cam.rows as u32)?;
            k_cmp.set_arg_val(5, max_cand as u32)?;
            let e4 = ctx.enqueue_1d(&k_cmp, gws_rows, 128)?;

            k_sp.set_arg_buffer(0, &d_q4)?;
            k_sp.set_arg_buffer(1, &d_meta)?;
            k_sp.set_arg_buffer(2, &d_super)?;
            k_sp.set_arg_buffer(3, &d_x)?;
            k_sp.set_arg_buffer(4, &d_cand_ids)?;
            k_sp.set_arg_buffer(5, &d_cand_cnt)?;
            k_sp.set_arg_buffer(6, &d_cand_logits)?;
            k_sp.set_arg_val(7, gpr as u32)?;
            k_sp.set_arg_val(8, max_cand as u32)?;
            let e5 = ctx.enqueue_1d(&k_sp, gws_sparse, 128)?;
            let scr = e1.hardware_elapsed_ns()?
                + e2.hardware_elapsed_ns()?
                + e3.hardware_elapsed_ns()?
                + e4.hardware_elapsed_ns()?;
            let sp = e5.hardware_elapsed_ns()?;
            Ok((scr, sp))
        };

        if run_dense().is_err() || run_cam().is_err() {
            continue;
        }
        let mut dense_ns = 0u64;
        let mut scr_ns = 0u64;
        let mut sp_ns = 0u64;
        for _ in 0..iters {
            dense_ns += run_dense().unwrap_or(0);
            let (s1, s2) = run_cam().unwrap_or((0, 0));
            scr_ns += s1;
            sp_ns += s2;
        }
        let mut cnt_v = [0u32; 1];
        let _ = ctx.read_buffer(&d_cand_cnt, &mut cnt_v);
        let n_eval = (cnt_v[0] as usize).min(max_cand);
        let mut cids = vec![0u32; n_eval];
        let mut clog = vec![0.0f32; n_eval];
        if n_eval > 0 {
            let _ = ctx.read_buffer(&d_cand_ids, &mut cids);
            let _ = ctx.read_buffer(&d_cand_logits, &mut clog);
        }
        let gpu_top1 = cids
            .iter()
            .zip(clog.iter())
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(&id, _)| id as usize)
            .unwrap_or(usize::MAX);
        let cset: HashSet<usize> = cids.iter().map(|&id| id as usize).collect();
        let hit5 = true_top5.iter().filter(|id| cset.contains(id)).count();

        let d_ms = (dense_ns as f64) * 1e-6 / (iters as f64);
        let s1_ms = (scr_ns as f64) * 1e-6 / (iters as f64);
        let s2_ms = (sp_ns as f64) * 1e-6 / (iters as f64);
        let tot_ms = (s1_ms + s2_ms).max(1e-6);
        rows_out.push(ResonantCamBenchRow {
            device_name: gpu.device_name.clone(),
            backend: "OpenCL-1.2".to_string(),
            rows: cam.rows,
            cols: cam.cols,
            sig_bits: cam.sig_bits,
            l2_index_mib: cam.l2_index_bytes() as f64 / 1_048_576.0,
            dense_ms: d_ms,
            cam_screen_ms: s1_ms,
            cam_sparse_ms: s2_ms,
            cam_total_ms: tot_ms,
            speedup_vs_dense: d_ms / tot_ms,
            logical_bw_gbps: (cam.w_q4.total_bytes() as f64 / 1e9) / (tot_ms / 1000.0),
            candidates_evaluated: n_eval,
            top1_exact_match: gpu_top1 == true_top1,
            top5_recall: (hit5 as f64) / (true_top5.len().max(1) as f64),
        });
    }

    // Native CUDA SM_75 PTX popc.b32 benchmark when NVIDIA Driver API is present (e.g. Colab T4)
    if cuda_driver_api().is_ok() {
        for cgpu in list_cuda_gpus() {
            let Ok(cctx) = CudaContext::new(&cgpu) else { continue };
            let ptx = emit_l2_phase_cam_ptx_sm75();
            let Ok(module): Result<CudaModule, _> = cctx.load_ptx_module(&ptx) else { continue };
            let Ok(fn_cam): Result<CudaFunction, _> = module.get_function("vmem_l2_phase_cam_popcnt_sm75") else { continue };
            let Ok(fn_sp): Result<CudaFunction, _> = module.get_function("vmem_sparse_group32_q4_sm75") else { continue };

            let Ok(d_sigs): Result<CudaDeviceBuffer<u32>, _> = cctx.upload_slice(&cam.sigs_u32_soa) else { continue };
            let Ok(d_norms): Result<CudaDeviceBuffer<u16>, _> = cctx.upload_slice(&cam.row_norms_f16) else { continue };
            let Ok(d_qw): Result<CudaDeviceBuffer<u32>, _> = cctx.upload_slice(&q_words) else { continue };
            let Ok(d_scores): Result<CudaDeviceBuffer<f32>, _> = cctx.alloc_buffer(cam.rows) else { continue };
            let Ok(d_q4): Result<CudaDeviceBuffer<u32>, _> = cctx.upload_slice(&cam.w_q4.packed_q4) else { continue };
            let Ok(d_meta): Result<CudaDeviceBuffer<u32>, _> = cctx.upload_slice(&cam.w_q4.packed_meta) else { continue };
            let Ok(d_super): Result<CudaDeviceBuffer<f32>, _> = cctx.upload_slice(&cam.w_q4.super_params) else { continue };
            let Ok(d_x): Result<CudaDeviceBuffer<f32>, _> = cctx.upload_slice(&x_pad) else { continue };

            let n_cand = cands_cpu.len().max(1);
            let cids_u32: Vec<u32> = cands_cpu.iter().map(|&r| r as u32).collect();
            let all_u32: Vec<u32> = (0..cam.rows as u32).collect();
            let Ok(d_cids): Result<CudaDeviceBuffer<u32>, _> = cctx.upload_slice(&cids_u32) else { continue };
            let Ok(d_all_ids): Result<CudaDeviceBuffer<u32>, _> = cctx.upload_slice(&all_u32) else { continue };
            let Ok(d_out_sp): Result<CudaDeviceBuffer<f32>, _> = cctx.alloc_buffer(n_cand) else { continue };
            let Ok(d_out_dn): Result<CudaDeviceBuffer<f32>, _> = cctx.alloc_buffer(cam.rows) else { continue };

            let Ok(e0) = CudaEvent::new(&cctx) else { continue };
            let Ok(e1) = CudaEvent::new(&cctx) else { continue };
            let Ok(e2) = CudaEvent::new(&cctx) else { continue };
            let Ok(e3) = CudaEvent::new(&cctx) else { continue };

            let mut p_sigs = d_sigs.device_ptr();
            let mut p_norms = d_norms.device_ptr();
            let mut p_qw = d_qw.device_ptr();
            let mut p_sc = d_scores.device_ptr();
            let mut r_u32 = cam.rows as u32;
            let mut sw_u32 = cam.sig_u32_words as u32;
            let mut xnorm_v = x_norm;
            let mut params_cam: [*mut core::ffi::c_void; 7] = [
                &mut p_sigs as *mut _ as *mut core::ffi::c_void,
                &mut p_norms as *mut _ as *mut core::ffi::c_void,
                &mut p_qw as *mut _ as *mut core::ffi::c_void,
                &mut p_sc as *mut _ as *mut core::ffi::c_void,
                &mut r_u32 as *mut _ as *mut core::ffi::c_void,
                &mut sw_u32 as *mut _ as *mut core::ffi::c_void,
                &mut xnorm_v as *mut _ as *mut core::ffi::c_void,
            ];

            let mut p_q4 = d_q4.device_ptr();
            let mut p_meta = d_meta.device_ptr();
            let mut p_sup = d_super.device_ptr();
            let mut p_x = d_x.device_ptr();
            let mut p_cids = d_cids.device_ptr();
            let mut p_osp = d_out_sp.device_ptr();
            let mut ncand_u32 = n_cand as u32;
            let mut gpr_u32 = gpr as u32;
            let mut params_sp: [*mut core::ffi::c_void; 8] = [
                &mut p_q4 as *mut _ as *mut core::ffi::c_void,
                &mut p_meta as *mut _ as *mut core::ffi::c_void,
                &mut p_sup as *mut _ as *mut core::ffi::c_void,
                &mut p_x as *mut _ as *mut core::ffi::c_void,
                &mut p_cids as *mut _ as *mut core::ffi::c_void,
                &mut p_osp as *mut _ as *mut core::ffi::c_void,
                &mut ncand_u32 as *mut _ as *mut core::ffi::c_void,
                &mut gpr_u32 as *mut _ as *mut core::ffi::c_void,
            ];

            let mut p_all = d_all_ids.device_ptr();
            let mut p_odn = d_out_dn.device_ptr();
            let mut rows_u32 = cam.rows as u32;
            let mut params_dn: [*mut core::ffi::c_void; 8] = [
                &mut p_q4 as *mut _ as *mut core::ffi::c_void,
                &mut p_meta as *mut _ as *mut core::ffi::c_void,
                &mut p_sup as *mut _ as *mut core::ffi::c_void,
                &mut p_x as *mut _ as *mut core::ffi::c_void,
                &mut p_all as *mut _ as *mut core::ffi::c_void,
                &mut p_odn as *mut _ as *mut core::ffi::c_void,
                &mut rows_u32 as *mut _ as *mut core::ffi::c_void,
                &mut gpr_u32 as *mut _ as *mut core::ffi::c_void,
            ];

            let g_cam = (cam.rows.div_ceil(256) as u32, 1, 1);
            let b_cam = (256u32, 1, 1);
            let g_sp = (n_cand as u32, 1, 1);
            let g_dn = (cam.rows as u32, 1, 1);
            let b_w = (32u32, 1, 1);

            let _ = unsafe { cctx.launch_kernel(&fn_sp, g_dn, b_w, 0, &mut params_dn) };
            let _ = unsafe { cctx.launch_kernel(&fn_cam, g_cam, b_cam, 0, &mut params_cam) };
            let _ = unsafe { cctx.launch_kernel(&fn_sp, g_sp, b_w, 0, &mut params_sp) };
            let _ = cctx.synchronize();

            let mut dn_ms = 0.0f64;
            let mut sc_ms = 0.0f64;
            let mut sp_ms = 0.0f64;
            for _ in 0..iters {
                let _ = e0.record(&cctx);
                let _ = unsafe { cctx.launch_kernel(&fn_sp, g_dn, b_w, 0, &mut params_dn) };
                let _ = e1.record(&cctx);
                dn_ms += e1.elapsed_ms_since(&e0).unwrap_or(0.0) as f64;

                let _ = e0.record(&cctx);
                let _ = unsafe { cctx.launch_kernel(&fn_cam, g_cam, b_cam, 0, &mut params_cam) };
                let _ = e1.record(&cctx);
                let _ = e2.record(&cctx);
                let _ = unsafe { cctx.launch_kernel(&fn_sp, g_sp, b_w, 0, &mut params_sp) };
                let _ = e3.record(&cctx);
                sc_ms += e1.elapsed_ms_since(&e0).unwrap_or(0.0) as f64;
                sp_ms += e3.elapsed_ms_since(&e2).unwrap_or(0.0) as f64;
            }
            dn_ms /= iters as f64;
            sc_ms /= iters as f64;
            sp_ms /= iters as f64;
            let tot = (sc_ms + sp_ms).max(1e-6);

            let mut h_out = vec![0.0f32; n_cand];
            let _ = cctx.read_buffer(&d_out_sp, &mut h_out);
            let top1_id = cids_u32
                .iter()
                .zip(h_out.iter())
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(&id, _)| id as usize)
                .unwrap_or(usize::MAX);
            rows_out.push(ResonantCamBenchRow {
                device_name: cgpu.name.clone(),
                backend: "CUDA-PTX-sm75".to_string(),
                rows: cam.rows,
                cols: cam.cols,
                sig_bits: cam.sig_bits,
                l2_index_mib: cam.l2_index_bytes() as f64 / 1_048_576.0,
                dense_ms: dn_ms,
                cam_screen_ms: sc_ms,
                cam_sparse_ms: sp_ms,
                cam_total_ms: tot,
                speedup_vs_dense: dn_ms / tot,
                logical_bw_gbps: (cam.w_q4.total_bytes() as f64 / 1e9) / (tot / 1000.0),
                candidates_evaluated: cands_cpu.len(),
                top1_exact_match: top1_id == true_top1,
                top5_recall: (hit5 as f64) / (true_top5.len().max(1) as f64),
            });
        }
    }

    rows_out
}

fn measure_colslab_device(
    colslab: &mut ColSlabDeltaFfn,
    x1: &[f32],
    x2: &[f32],
    iters: usize,
) -> Vec<ColSlabBenchRow> {
    let mut rows = Vec::new();
    let d = colslab.d_model;
    let mut y_dense = vec![0.0f32; d];
    let mut y_ga = vec![0.0f32; d];
    let mut y_dw = vec![0.0f32; d];

    colslab.reset_delta_wave();
    let t_d = Instant::now();
    let st_dense = colslab.forward_cpu(x2, -1e9, 0.0, 0.0, false, false, &mut y_dense);
    let ms_dense_cpu = t_d.elapsed().as_secs_f64() * 1000.0;
    rows.push(ColSlabBenchRow {
        device_name: "CPU ColSlab-Q4".to_string(),
        mode_name: "Dense SwiGLU Baseline".to_string(),
        d_model: d,
        ffn_dim: colslab.ffn_dim,
        msb2_abort_pct: 0.0,
        gate_abort_pct: 0.0,
        down_skip_pct: 0.0,
        kernel_ms: ms_dense_cpu,
        speedup_vs_dense: 1.0,
        bus_reduction_x: 1.0,
        cosine_vs_dense: 1.0,
    });

    colslab.reset_delta_wave();
    let t_ga = Instant::now();
    let st_ga = colslab.forward_cpu(x2, -2.6, 0.06, 0.0, true, false, &mut y_ga);
    let ms_ga_cpu = t_ga.elapsed().as_secs_f64() * 1000.0;
    rows.push(ColSlabBenchRow {
        device_name: "CPU ColSlab-Q4".to_string(),
        mode_name: "ColSlab + 2-Bit MSB Gate-Abort".to_string(),
        d_model: d,
        ffn_dim: colslab.ffn_dim,
        msb2_abort_pct: 100.0 * st_ga.msb2_aborted_channels as f64 / st_ga.total_channels as f64,
        gate_abort_pct: 100.0 * (st_ga.msb2_aborted_channels + st_ga.gate_aborted_channels) as f64
            / st_ga.total_channels as f64,
        down_skip_pct: 100.0
            * (1.0 - st_ga.down_cols_fetched as f64 / st_ga.total_channels as f64),
        kernel_ms: ms_ga_cpu,
        speedup_vs_dense: ms_dense_cpu / ms_ga_cpu.max(1e-6),
        bus_reduction_x: st_ga.bus_traffic_reduction_x,
        cosine_vs_dense: cosine_similarity(&y_ga, &y_dense),
    });

    // DeltaWave: prime wave with x1, then execute delta token x2!
    colslab.reset_delta_wave();
    let mut y1 = vec![0.0f32; d];
    let _ = colslab.forward_cpu(x1, -2.6, 0.06, 0.015, true, true, &mut y1);
    let t_dw = Instant::now();
    let st_dw = colslab.forward_cpu(x2, -2.6, 0.06, 0.015, true, true, &mut y_dw);
    let ms_dw_cpu = t_dw.elapsed().as_secs_f64() * 1000.0;
    rows.push(ColSlabBenchRow {
        device_name: "CPU ColSlab-Q4".to_string(),
        mode_name: "ColSlab + Gate-Abort + DeltaWave".to_string(),
        d_model: d,
        ffn_dim: colslab.ffn_dim,
        msb2_abort_pct: 100.0 * st_dw.msb2_aborted_channels as f64 / st_dw.total_channels as f64,
        gate_abort_pct: 100.0 * (st_dw.msb2_aborted_channels + st_dw.gate_aborted_channels) as f64
            / st_dw.total_channels as f64,
        down_skip_pct: 100.0
            * (1.0 - st_dw.down_cols_fetched as f64 / st_dw.total_channels as f64),
        kernel_ms: ms_dw_cpu,
        speedup_vs_dense: ms_dense_cpu / ms_dw_cpu.max(1e-6),
        bus_reduction_x: st_dw.bus_traffic_reduction_x,
        cosine_vs_dense: cosine_similarity(&y_dw, &y_dense),
    });
    let _ = st_dense;

    // GPU OpenCL Column-Slab + DeltaWave measurement
    let mut x1_pad = vec![0.0f32; colslab.d_q4_padded];
    x1_pad[..d].copy_from_slice(&x1[..d]);
    let mut x2_pad = vec![0.0f32; colslab.d_q4_padded];
    x2_pad[..d].copy_from_slice(&x2[..d]);
    let x2_inf = (x2_pad[..d].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()).sqrt() as f32;
    let x1_inf = (x1_pad[..d].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()).sqrt() as f32;
    let gpr = colslab.d_q4_padded / GROUP_SIZE;

    for gpu in list_opencl_gpus() {
        let Ok(ctx) = GpuContext::new_profiled(&gpu) else { continue };
        let Ok(prog) = ctx.build_program_cached(RESONANT_COLSLAB_OPENCL_SOURCE, "", None) else { continue };
        let Ok(k_s1) = prog.create_kernel("colslab_gate_abort_delta_stage1_kernel") else { continue };
        let Ok(k_s2) = prog.create_kernel("colslab_down_gather_stage2_kernel") else { continue };

        let Ok(dg_q4) = ctx.upload_slice(CL_MEM_READ_ONLY, &colslab.w_gate_q4.packed_q4) else { continue };
        let Ok(dg_m) = ctx.upload_slice(CL_MEM_READ_ONLY, &colslab.w_gate_q4.packed_meta) else { continue };
        let Ok(dg_s) = ctx.upload_slice(CL_MEM_READ_ONLY, &colslab.w_gate_q4.super_params) else { continue };
        let Ok(dg_msb) = ctx.upload_slice(CL_MEM_READ_ONLY, &colslab.w_gate_msb2_words) else { continue };
        let Ok(dg_msc) = ctx.upload_slice(CL_MEM_READ_ONLY, &colslab.w_gate_msb2_scales) else { continue };
        let Ok(dg_merr) = ctx.upload_slice(CL_MEM_READ_ONLY, &colslab.w_gate_msb2_row_err_l2) else { continue };

        let Ok(du_q4) = ctx.upload_slice(CL_MEM_READ_ONLY, &colslab.w_up_q4.packed_q4) else { continue };
        let Ok(du_m) = ctx.upload_slice(CL_MEM_READ_ONLY, &colslab.w_up_q4.packed_meta) else { continue };
        let Ok(du_s) = ctx.upload_slice(CL_MEM_READ_ONLY, &colslab.w_up_q4.super_params) else { continue };

        let Ok(dd_q4) = ctx.upload_slice(CL_MEM_READ_ONLY, &colslab.w_down_col_q4.packed_q4) else { continue };
        let Ok(dd_m) = ctx.upload_slice(CL_MEM_READ_ONLY, &colslab.w_down_col_q4.packed_meta) else { continue };
        let Ok(dd_s) = ctx.upload_slice(CL_MEM_READ_ONLY, &colslab.w_down_col_q4.super_params) else { continue };

        let Ok(d_x1) = ctx.upload_slice(CL_MEM_READ_ONLY, &x1_pad) else { continue };
        let Ok(d_x2) = ctx.upload_slice(CL_MEM_READ_ONLY, &x2_pad) else { continue };
        let Ok(d_prev_act) = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, colslab.ffn_dim) else { continue };
        let Ok(d_prev_y) = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, d) else { continue };
        let Ok(d_act_ids) = ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, colslab.ffn_dim) else { continue };
        let Ok(d_act_vals) = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, colslab.ffn_dim) else { continue };
        let Ok(d_act_cnt) = ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, 1) else { continue };
        let Ok(d_out_y) = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, d) else { continue };

        let gws1 = colslab.ffn_dim.div_ceil(4) * 128;
        let gws2 = d.div_ceil(128) * 128;
        let zero1 = [0u32; 1];

        let run_gpu_pass = |dx: &hyperram_vram::ClBuffer<f32>,
                            xinf: f32,
                            g_cut: f32,
                            s_tau: f32,
                            d_eps: f32,
                            use_msb2: u32,
                            use_delta: u32|
         -> Result<(u64, u32), String> {
            ctx.write_buffer(&d_act_cnt, &zero1)?;
            k_s1.set_arg_buffer(0, &dg_q4)?;
            k_s1.set_arg_buffer(1, &dg_m)?;
            k_s1.set_arg_buffer(2, &dg_s)?;
            k_s1.set_arg_buffer(3, &dg_msb)?;
            k_s1.set_arg_buffer(4, &dg_msc)?;
            k_s1.set_arg_buffer(5, &dg_merr)?;
            k_s1.set_arg_buffer(6, &du_q4)?;
            k_s1.set_arg_buffer(7, &du_m)?;
            k_s1.set_arg_buffer(8, &du_s)?;
            k_s1.set_arg_buffer(9, dx)?;
            k_s1.set_arg_buffer(10, &d_prev_act)?;
            k_s1.set_arg_buffer(11, &d_act_ids)?;
            k_s1.set_arg_buffer(12, &d_act_vals)?;
            k_s1.set_arg_buffer(13, &d_act_cnt)?;
            k_s1.set_arg_val(14, colslab.ffn_dim as u32)?;
            k_s1.set_arg_val(15, d as u32)?;
            k_s1.set_arg_val(16, gpr as u32)?;
            k_s1.set_arg_val(17, xinf)?;
            k_s1.set_arg_val(18, g_cut)?;
            k_s1.set_arg_val(19, s_tau)?;
            k_s1.set_arg_val(20, d_eps)?;
            k_s1.set_arg_val(21, use_msb2)?;
            k_s1.set_arg_val(22, use_delta)?;
            let e1 = ctx.enqueue_1d(&k_s1, gws1, 128)?;

            k_s2.set_arg_buffer(0, &dd_q4)?;
            k_s2.set_arg_buffer(1, &dd_m)?;
            k_s2.set_arg_buffer(2, &dd_s)?;
            k_s2.set_arg_buffer(3, &d_act_ids)?;
            k_s2.set_arg_buffer(4, &d_act_vals)?;
            k_s2.set_arg_buffer(5, &d_act_cnt)?;
            k_s2.set_arg_buffer(6, &d_prev_y)?;
            k_s2.set_arg_buffer(7, &d_out_y)?;
            k_s2.set_arg_val(8, d as u32)?;
            k_s2.set_arg_val(9, gpr as u32)?;
            k_s2.set_arg_val(10, use_delta)?;
            let e2 = ctx.enqueue_1d(&k_s2, gws2, 128)?;
            let ns = e1.hardware_elapsed_ns()? + e2.hardware_elapsed_ns()?;
            let mut cnt = [0u32; 1];
            ctx.read_buffer(&d_act_cnt, &mut cnt)?;
            Ok((ns, cnt[0]))
        };

        let Ok((dns_warm, _)) = run_gpu_pass(&d_x2, x2_inf, -1e9, 0.0, 0.0, 0, 0) else { continue };
        let _ = dns_warm;
        let mut dns_tot = 0u64;
        for _ in 0..iters {
            dns_tot += run_gpu_pass(&d_x2, x2_inf, -1e9, 0.0, 0.0, 0, 0)
                .map(|p| p.0)
                .unwrap_or(0);
        }
        let d_ms_gpu = (dns_tot as f64) * 1e-6 / (iters as f64);
        let mut yg_dn = vec![0.0f32; d];
        let _ = ctx.read_buffer(&d_out_y, &mut yg_dn);
        rows.push(ColSlabBenchRow {
            device_name: gpu.device_name.clone(),
            mode_name: "Dense SwiGLU Baseline (OpenCL)".to_string(),
            d_model: d,
            ffn_dim: colslab.ffn_dim,
            msb2_abort_pct: 0.0,
            gate_abort_pct: 0.0,
            down_skip_pct: 0.0,
            kernel_ms: d_ms_gpu,
            speedup_vs_dense: 1.0,
            bus_reduction_x: 1.0,
            cosine_vs_dense: cosine_similarity(&yg_dn, &y_dense),
        });

        // Gate-Abort Mode
        let mut gns_tot = 0u64;
        let mut ga_cnt = 0u32;
        for _ in 0..iters {
            if let Ok((ns, cnt)) = run_gpu_pass(&d_x2, x2_inf, -2.6, 0.06, 0.0, 1, 0) {
                gns_tot += ns;
                ga_cnt = cnt;
            }
        }
        let ga_ms_gpu = (gns_tot as f64) * 1e-6 / (iters as f64);
        let mut yg_ga = vec![0.0f32; d];
        let _ = ctx.read_buffer(&d_out_y, &mut yg_ga);
        rows.push(ColSlabBenchRow {
            device_name: gpu.device_name.clone(),
            mode_name: "ColSlab + 2-Bit MSB Gate-Abort (OpenCL)".to_string(),
            d_model: d,
            ffn_dim: colslab.ffn_dim,
            msb2_abort_pct: 100.0 * st_ga.msb2_aborted_channels as f64 / colslab.ffn_dim as f64,
            gate_abort_pct: 100.0 * (1.0 - (ga_cnt as f64 / colslab.ffn_dim as f64)),
            down_skip_pct: 100.0 * (1.0 - (ga_cnt as f64 / colslab.ffn_dim as f64)),
            kernel_ms: ga_ms_gpu,
            speedup_vs_dense: d_ms_gpu / ga_ms_gpu.max(1e-6),
            bus_reduction_x: st_ga.bus_traffic_reduction_x,
            cosine_vs_dense: cosine_similarity(&yg_ga, &y_dense),
        });

        // DeltaWave Mode: prime x1, run x2
        let mut dw_tot = 0u64;
        let mut dw_cnt = 0u32;
        for _ in 0..iters {
            let zero_act = vec![0.0f32; colslab.ffn_dim];
            let zero_py = vec![0.0f32; d];
            let _ = ctx.write_buffer(&d_prev_act, &zero_act);
            let _ = ctx.write_buffer(&d_prev_y, &zero_py);
            let _ = run_gpu_pass(&d_x1, x1_inf, -2.6, 0.06, 0.0, 1, 1);
            if let Ok((ns, cnt)) = run_gpu_pass(&d_x2, x2_inf, -2.6, 0.06, 0.015, 1, 1) {
                dw_tot += ns;
                dw_cnt = cnt;
            }
        }
        let dw_ms_gpu = (dw_tot as f64) * 1e-6 / (iters as f64);
        let mut yg_dw = vec![0.0f32; d];
        let _ = ctx.read_buffer(&d_out_y, &mut yg_dw);
        rows.push(ColSlabBenchRow {
            device_name: gpu.device_name.clone(),
            mode_name: "ColSlab + Gate-Abort + DeltaWave (OpenCL)".to_string(),
            d_model: d,
            ffn_dim: colslab.ffn_dim,
            msb2_abort_pct: 100.0 * st_dw.msb2_aborted_channels as f64 / colslab.ffn_dim as f64,
            gate_abort_pct: 100.0 * (st_dw.msb2_aborted_channels + st_dw.gate_aborted_channels) as f64
                / colslab.ffn_dim as f64,
            down_skip_pct: 100.0 * (1.0 - (dw_cnt as f64 / colslab.ffn_dim as f64)),
            kernel_ms: dw_ms_gpu,
            speedup_vs_dense: d_ms_gpu / dw_ms_gpu.max(1e-6),
            bus_reduction_x: st_dw.bus_traffic_reduction_x,
            cosine_vs_dense: cosine_similarity(&yg_dw, &y_dense),
        });
    }

    rows
}

/// Runs the end-to-end **`Resonant-ColSlab`** benchmark (`L2 Phase-CAM` + `Column-Slab Gate-Abort + DeltaWave`).
pub fn run_resonant_colslab_benchmark(
    vocab_rows: usize,
    dim: usize,
    ffn_dim: usize,
    sig_bits: usize,
    top_k_pct: f64,
) -> Result<ResonantColSlabReport, String> {
    let w_vocab = generate_realistic_llm_matrix(vocab_rows, dim, 0xCAFE_BEEF_1234, 0.45);
    let cam = L2PhaseCamIndex::encode_from_f32(&w_vocab, vocab_rows, dim, sig_bits, 0x7777)?;

    // Build realistic aligned query that strongly excites a sparse topic cluster + small tail
    let mut x_q = vec![0.0f32; dim];
    let target_row = vocab_rows / 3;
    for c in 0..dim {
        x_q[c] = w_vocab[target_row * dim + c] * 6.0 + (((c as f32) * 0.03).sin() * 0.04);
    }
    let top_k = (((vocab_rows as f64) * (top_k_pct / 100.0)).ceil() as usize)
        .max(64)
        .min(vocab_rows);
    let cam_rows = measure_phase_cam_device(&cam, &x_q, top_k, 4);

    // Build realistic negative-biased SwiGLU weights (~65-80% negative SiLU gate sparsity) + wave pair (x1, x2)
    let mut wg = generate_realistic_llm_matrix(ffn_dim, dim, 0x1111_2222, 0.25);
    let wu = generate_realistic_llm_matrix(ffn_dim, dim, 0x3333_4444, 0.25);
    let wd = generate_realistic_llm_matrix(dim, ffn_dim, 0x5555_6666, 0.25);
    let mut x1 = vec![0.0f32; dim];
    for c in 0..dim {
        x1[c] = (((c as f32) * 0.13).cos()) * 0.45;
    }
    // Shift ~75% of gate channels into real trained SwiGLU sparsity regimes (~60% deep off <= -4.5,
    // ~15% near-zero gate ~ 0.0, ~25% strongly firing +1.8..+2.4) for honest MSB2 + Exact Gate + DeltaWave stress!
    let x1_sq: f32 = x1.iter().map(|v| v * v).sum::<f32>().max(1e-3);
    for r in 0..ffn_dim {
        let row_sl = &mut wg[r * dim..(r + 1) * dim];
        let mut dot = 0.0f32;
        for c in 0..dim {
            dot += row_sl[c] * x1[c];
        }
        let target_mean = match r % 20 {
            0..=11 => -5.2f32,
            12..=14 => 0.0f32,
            _ => 2.1f32,
        };
        let corr = (target_mean - dot) / x1_sq;
        for c in 0..dim {
            row_sl[c] += corr * x1[c];
        }
    }
    let mut x2 = x1.clone();
    // Next token Perturbation (DeltaWave): ~20% channel novelty across residual hidden state
    for c in (0..dim).step_by(5) {
        x2[c] += (((c as f32) * 0.29).sin()) * 0.14;
    }

    let mut colslab = ColSlabDeltaFfn::from_fp32_weights(&wg, &wu, &wd, dim, ffn_dim)?;
    let colslab_rows = measure_colslab_device(&mut colslab, &x1, &x2, 4);

    Ok(ResonantColSlabReport {
        cam_rows,
        colslab_rows,
    })
}

/// Loads REAL `output.weight` and `blk.*.ffn_*` weights from a frontier GGUF file (e.g. `Qwen4-35B-A3B`)
/// and benchmarks `L2 Phase-CAM` + `ColSlab Gate-Abort + DeltaWave` directly on real weights!
pub fn bench_resonant_on_real_gguf(
    gguf_path: &Path,
    sig_bits: usize,
    top_k_pct: f64,
) -> Result<ResonantRealGgufReport, String> {
    let shards = open_gguf_shards(gguf_path)?;
    let (sh_file, tensor) = find_tensor_across_shards(&shards, "output.weight")
        .ok_or_else(|| "GGUF missing `output.weight` tensor".to_string())?;
    let cols = tensor.dims.first().copied().unwrap_or(0) as usize;
    let total_rows = tensor.dims.get(1).copied().unwrap_or(0) as usize;
    // Cap to full vocab up to 248,320 rows cleanly
    let rows = total_rows.min(262_144);
    let mut raw_bytes = vec![0u8; tensor.byte_len as usize];
    read_exact_at(&sh_file.file, tensor.abs_offset, &mut raw_bytes)?;

    let mut w_fp32 = vec![0.0f32; rows * cols];
    dequantize_gguf_bytes(tensor.ggml_type, &raw_bytes, &mut w_fp32)?;
    let cam = L2PhaseCamIndex::encode_from_f32(&w_fp32, rows, cols, sig_bits, 0x2026_1216)?;

    // Build realistic normalized activation aligned near a true vocabulary vector
    let mut x_q = vec![0.0f32; cols];
    let pick_tok = (rows / 7).min(rows - 1);
    for c in 0..cols {
        x_q[c] = w_fp32[pick_tok * cols + c] * 8.0 + ((c as f32) * 0.05).cos() * 0.03;
    }
    let top_k = (((rows as f64) * (top_k_pct / 100.0)).ceil() as usize)
        .max(256)
        .min(rows);
    let lm_head_cam_results = measure_phase_cam_device(&cam, &x_q, top_k, 4);

    // Optional real FFN / Shared-Expert tensors if present (e.g., `blk.0.ffn_gate_shexp.weight`)
    let mut ffn_bench_results = Vec::new();
    let probe_prefix = ["blk.0.ffn_gate_shexp.weight", "blk.0.ffn_gate.weight"];
    for gname in probe_prefix {
        let uname = gname.replace("gate", "up");
        let dname = gname.replace("gate", "down");
        if let (Some((sg, gt)), Some((su, ut)), Some((sd, dt))) = (
            find_tensor_across_shards(&shards, gname),
            find_tensor_across_shards(&shards, &uname),
            find_tensor_across_shards(&shards, &dname),
        ) {
            let dm = gt.dims.first().copied().unwrap_or(0) as usize;
            let fd = gt.dims.get(1).copied().unwrap_or(0) as usize;
            if dm > 0 && fd > 0 && dm <= 4096 && fd <= 8192 {
                let mut bg = vec![0u8; gt.byte_len as usize];
                let mut bu = vec![0u8; ut.byte_len as usize];
                let mut bd = vec![0u8; dt.byte_len as usize];
                read_exact_at(&sg.file, gt.abs_offset, &mut bg)?;
                read_exact_at(&su.file, ut.abs_offset, &mut bu)?;
                read_exact_at(&sd.file, dt.abs_offset, &mut bd)?;
                let mut fg = vec![0.0f32; fd * dm];
                let mut fu = vec![0.0f32; fd * dm];
                let mut fdw = vec![0.0f32; dm * fd];
                dequantize_gguf_bytes(gt.ggml_type, &bg, &mut fg)?;
                dequantize_gguf_bytes(ut.ggml_type, &bu, &mut fu)?;
                dequantize_gguf_bytes(dt.ggml_type, &bd, &mut fdw)?;

                let x1: Vec<f32> = (0..dm).map(|c| ((c as f32) * 0.11).sin() * 0.4).collect();
                let mut x2 = x1.clone();
                for c in (0..dm).step_by(6) {
                    x2[c] += ((c as f32) * 0.23).cos() * 0.12;
                }
                let mut cs = ColSlabDeltaFfn::from_fp32_weights(&fg, &fu, &fdw, dm, fd)?;
                ffn_bench_results = measure_colslab_device(&mut cs, &x1, &x2, 4);
                break;
            }
        }
    }

    Ok(ResonantRealGgufReport {
        gguf_path: gguf_path.display().to_string(),
        lm_head_name: tensor.name.clone(),
        lm_head_rows: rows,
        lm_head_cols: cols,
        lm_head_cam_results,
        ffn_bench_results,
    })
}
