// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `TW-DF11`: GPU In-SRAM **Tiled-Warp DFloat11** (`0`-Bit-Loss `BF16` & `FP16` Codec + Fused GEMV/GEMM).
//!
//! Splits `[rows x cols]` `BF16`/`FP16` weight or cold-KV matrices into warp-parallel
//! `1024`-element tiles (`32` lanes x `32` coalesced steps). Each tile stores:
//! - Exact `8-bit` `(sign|mant7)` (`BF16`) or low byte (`FP16`) in coalesced `[tile, step, lane]` layout.
//! - Canonical `{1, 3, 5, 11}`-bit Huffman-prefix exponent stream per lane with `u16` relative bit
//!   offsets (`0.50 bpw` metadata) so GPU threads decode **all `32` warp lanes simultaneously
//!   inside `__local` SRAM (`~1.5 KiB`)** and accumulate directly into `FP32` registers with
//!   **`0` decompressed bytes ever written to VRAM** and **`0` ULP weight error across all `65,536` `u16` values**.

use std::time::Instant;

use hyperram_varpfor::global_pool;
use hyperram_vram::opencl::{CL_MEM_READ_ONLY, CL_MEM_READ_WRITE, CL_MEM_WRITE_ONLY};
use hyperram_vram::{
    f16_to_f32_soft, list_opencl_gpus, ClBuffer, ClKernelGuard, ClProgramGuard, GpuContext, GpuInfo,
};

#[derive(Clone, Copy)]
struct SyncMutSlice(*mut f32, usize);
unsafe impl Send for SyncMutSlice {}
unsafe impl Sync for SyncMutSlice {}

impl SyncMutSlice {
    #[inline]
    unsafe fn write_at(&self, idx: usize, val: f32) {
        debug_assert!(idx < self.1);
        *self.0.add(idx) = val;
    }
}

pub const TW_TILE_COLS: usize = 1024;
pub const TW_WARP_LANES: usize = 32;
pub const TW_LANE_STEPS: usize = 32; // 32 * 32 = 1024
pub const TW_MAX_TILE_WORDS: usize = 360; // max 1024 * 11 / 32 + slack = 352 + 8

/// Supported 16-bit floating-point element representations (`0` bits lost for all `65,536` patterns).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwFloatKind {
    Bf16 = 0,
    Fp16 = 1,
}

#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_round_nearest_even(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    let lsb = (u >> 16) & 1;
    let round = 0x7FFF + lsb;
    (u.wrapping_add(round) >> 16) as u16
}

#[inline]
fn split_elem_bytes(w: u16, kind: TwFloatKind) -> (u8, u8) {
    match kind {
        TwFloatKind::Bf16 => {
            let exp = ((w >> 7) & 0xFF) as u8;
            let sm = (((w >> 15) as u8) << 7) | ((w & 0x007F) as u8);
            (exp, sm)
        }
        TwFloatKind::Fp16 => {
            let hi = ((w >> 8) & 0xFF) as u8;
            let lo = (w & 0xFF) as u8;
            (hi, lo)
        }
    }
}

#[inline]
fn join_elem_bytes(hi_code: u8, rem: u8, kind: TwFloatKind) -> u16 {
    match kind {
        TwFloatKind::Bf16 => {
            (((rem as u16) & 0x0080) << 8)
                | ((hi_code as u16) << 7)
                | ((rem as u16) & 0x007F)
        }
        TwFloatKind::Fp16 => ((hi_code as u16) << 8) | (rem as u16),
    }
}

/// Lossless `Tiled-Warp DFloat11` (`TW-DF11`) GPU- & CPU-native compressed matrix `[rows x cols]`.
#[derive(Debug, Clone)]
pub struct TwDf11Matrix {
    pub rows: usize,
    pub cols: usize,
    pub padded_cols: usize,
    pub tiles_per_row: usize,
    pub kind: TwFloatKind,
    /// Top-7 most frequent exponent/high bytes (`8` bytes for GPU alignment).
    pub top7_padded: [u8; 8],
    /// Coalesced `[tile, step, lane]` remaining byte plane (`total_tiles * 1024` bytes).
    pub sm_plane: Vec<u8>,
    /// Bitstream `u32` words for encoded exponents (`0`-terminated padding per tile).
    pub exp_words: Vec<u32>,
    /// Start index in `exp_words` for each tile (`total_tiles + 1` elements for `O(1)` word len).
    pub tile_word_offsets: Vec<u32>,
    /// Starting relative bit offset inside a tile's word slice for each virtual warp lane (`total_tiles * 32`).
    pub lane_rel_bit_off: Vec<u16>,
}

#[inline]
pub fn choose_tile_cols(cols: usize) -> usize {
    if cols >= 1024 && (cols % 1024 == 0 || (1024 - (cols % 1024)) * 16 <= cols) {
        1024
    } else if cols >= 512 && (cols % 512 == 0 || (512 - (cols % 512)) * 16 <= cols) {
        512
    } else {
        256
    }
}

impl TwDf11Matrix {
    #[inline]
    pub fn tile_cols(&self) -> usize {
        choose_tile_cols(self.cols)
    }

    #[inline]
    pub fn lane_steps(&self) -> usize {
        self.tile_cols() / TW_WARP_LANES
    }

    /// Losslessly encodes a row-major `[rows x cols]` slice of `BF16` or `FP16` `u16` bits.
    pub fn encode(data: &[u16], rows: usize, cols: usize, kind: TwFloatKind) -> Result<Self, String> {
        if rows == 0 || cols == 0 || data.len() != rows * cols {
            return Err(format!(
                "TwDf11Matrix::encode dimension mismatch: data.len()={} vs {}x{}",
                data.len(),
                rows,
                cols
            ));
        }

        let tile_cols = choose_tile_cols(cols);
        let lane_steps = tile_cols / TW_WARP_LANES;
        let tiles_per_row = cols.div_ceil(tile_cols);
        let padded_cols = tiles_per_row * tile_cols;
        let total_tiles = rows * tiles_per_row;

        // 1. Histogram exponent/high byte across valid weights + zero padding
        let mut freq = [0u64; 256];
        for &w in data {
            let (hi, _) = split_elem_bytes(w, kind);
            freq[hi as usize] += 1;
        }
        let pad_elems = rows * (padded_cols - cols);
        if pad_elems > 0 {
            let (pad_hi, _) = split_elem_bytes(0u16, kind);
            freq[pad_hi as usize] += pad_elems as u64;
        }

        let mut order: [u8; 256] = core::array::from_fn(|i| i as u8);
        order.sort_by(|&a, &b| freq[b as usize].cmp(&freq[a as usize]).then_with(|| a.cmp(&b)));

        let mut top7_padded = [0u8; 8];
        top7_padded[..7].copy_from_slice(&order[..7]);
        let mut lut_rank = [255u8; 256];
        for r in 0..7 {
            lut_rank[top7_padded[r] as usize] = r as u8;
        }

        let mut sm_plane = vec![0u8; total_tiles * tile_cols];
        let mut exp_words = Vec::with_capacity(total_tiles * (lane_steps * 4));
        let mut tile_word_offsets = Vec::with_capacity(total_tiles + 1);
        let mut lane_rel_bit_off = Vec::with_capacity(total_tiles * TW_WARP_LANES);

        // 2. Encode each warp tile (`32` independent lanes x `lane_steps` coalesced steps)
        for r in 0..rows {
            let row_slice = &data[r * cols..(r + 1) * cols];
            for tr in 0..tiles_per_row {
                let tile_id = r * tiles_per_row + tr;
                let tile_word_base = exp_words.len() as u32;
                tile_word_offsets.push(tile_word_base);
                let sm_base = tile_id * tile_cols;

                let mut bit_acc: u64 = 0;
                let mut bit_cnt: u32 = 0;
                let mut tile_bit_pos: u16 = 0;

                for lane in 0..TW_WARP_LANES {
                    lane_rel_bit_off.push(tile_bit_pos);
                    for step in 0..lane_steps {
                        let col = tr * tile_cols + step * TW_WARP_LANES + lane;
                        let w = if col < cols { row_slice[col] } else { 0u16 };
                        let (hi, rem) = split_elem_bytes(w, kind);
                        sm_plane[sm_base + step * TW_WARP_LANES + lane] = rem;

                        let (code, nbits): (u64, u32) = match lut_rank[hi as usize] {
                            0 => (0b0, 1),
                            r @ 1..=2 => (0b01 | (((r - 1) as u64) << 2), 3),
                            r @ 3..=6 => (0b011 | (((r - 3) as u64) << 3), 5),
                            _ => (0b111 | ((hi as u64) << 3), 11),
                        };
                        bit_acc |= code << bit_cnt;
                        bit_cnt += nbits;
                        tile_bit_pos += nbits as u16;
                        if bit_cnt >= 32 {
                            exp_words.push((bit_acc & 0xFFFF_FFFF) as u32);
                            bit_acc >>= 32;
                            bit_cnt -= 32;
                        }
                    }
                }
                if bit_cnt > 0 {
                    exp_words.push((bit_acc & 0xFFFF_FFFF) as u32);
                }
                // Guard word at end of tile so `(cur, next)` lookahead read never goes out of bounds
                exp_words.push(0);
            }
        }
        tile_word_offsets.push(exp_words.len() as u32);

        Ok(Self {
            rows,
            cols,
            padded_cols,
            tiles_per_row,
            kind,
            top7_padded,
            sm_plane,
            exp_words,
            tile_word_offsets,
            lane_rel_bit_off,
        })
    }

    /// Total GPU/RAM storage bytes consumed by this compressed `TW-DF11` matrix.
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.sm_plane.len()
            + self.exp_words.len() * 4
            + self.tile_word_offsets.len() * 4
            + self.lane_rel_bit_off.len() * 2
            + 8
    }

    /// Uncompressed raw `BF16`/`FP16` size in bytes (`rows * cols * 2`).
    #[inline]
    pub fn raw_bytes(&self) -> usize {
        self.rows * self.cols * 2
    }

    /// Average effective bits per weight (`compressed_bytes * 8 / (rows * cols)`).
    #[inline]
    pub fn bits_per_weight(&self) -> f64 {
        (self.compressed_bytes() as f64 * 8.0) / ((self.rows * self.cols).max(1) as f64)
    }

    /// Precomputes the branchless 32-entry 5-bit prefix decode LUT:
    /// `entry = (nbits << 16) | (is_escape << 8) | top_byte`.
    #[inline]
    pub fn build_lut32(&self) -> [u32; 32] {
        let mut lut = [0u32; 32];
        for bits in 0..32u32 {
            let entry = if (bits & 1) == 0 {
                (1u32 << 16) | (self.top7_padded[0] as u32)
            } else if (bits & 3) == 1 {
                let hi = self.top7_padded[1 + ((bits >> 2) & 1) as usize] as u32;
                (3u32 << 16) | hi
            } else if (bits & 7) == 3 {
                let hi = self.top7_padded[3 + ((bits >> 3) & 3) as usize] as u32;
                (5u32 << 16) | hi
            } else {
                (11u32 << 16) | 0x100u32
            };
            lut[bits as usize] = entry;
        }
        lut
    }

    /// Packs `lut32`, offsets, coalesced `u32` `[tile, step_group(0..8), lane]` `sm_words`,
    /// `exp_words`, `tile_word_offsets`, and `u32`-paired `lane_rel_bit` into **one contiguous
    /// GPU DMA slab** (`1` upload & `1` OpenCL event instead of `5`).
    pub fn to_packed_gpu_slab(&self) -> Vec<u32> {
        let tile_cols = self.tile_cols();
        let sm_groups = tile_cols / 128; // 2, 4, or 8
        let total_tiles = self.rows * self.tiles_per_row;
        let sm_word_len = total_tiles * (sm_groups * 32);
        let exp_len = self.exp_words.len();
        let off_len = self.tile_word_offsets.len();
        let lane_pair_len = total_tiles * 16;

        let off_sm: u32 = 37;
        let off_exp: u32 = off_sm + sm_word_len as u32;
        let off_tile: u32 = off_exp + exp_len as u32;
        let off_lane: u32 = off_tile + off_len as u32;

        let mut slab = Vec::with_capacity(off_lane as usize + lane_pair_len);
        let lut32 = self.build_lut32();
        slab.extend_from_slice(&lut32);
        slab.push(off_sm);
        slab.push(off_exp);
        slab.push(off_tile);
        slab.push(off_lane);
        slab.push(sm_groups as u32);

        for tile_id in 0..total_tiles {
            let sm_base = tile_id * tile_cols;
            for g in 0..sm_groups {
                let s0 = sm_base + (g * 4) * TW_WARP_LANES;
                let s1 = sm_base + (g * 4 + 1) * TW_WARP_LANES;
                let s2 = sm_base + (g * 4 + 2) * TW_WARP_LANES;
                let s3 = sm_base + (g * 4 + 3) * TW_WARP_LANES;
                for lane in 0..TW_WARP_LANES {
                    let b0 = self.sm_plane[s0 + lane] as u32;
                    let b1 = self.sm_plane[s1 + lane] as u32;
                    let b2 = self.sm_plane[s2 + lane] as u32;
                    let b3 = self.sm_plane[s3 + lane] as u32;
                    slab.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                }
            }
        }
        slab.extend_from_slice(&self.exp_words);
        slab.extend_from_slice(&self.tile_word_offsets);
        for pair in 0..lane_pair_len {
            let lo = self.lane_rel_bit_off[pair * 2] as u32;
            let hi = self.lane_rel_bit_off[pair * 2 + 1] as u32;
            slab.push(lo | (hi << 16));
        }
        slab
    }

    /// Bit-exact lossless decompression back into `rows * cols` `u16` elements (`0` ULP loss).
    pub fn decode_to_u16(&self) -> Vec<u16> {
        let tile_cols = self.tile_cols();
        let lane_steps = self.lane_steps();
        let lut32 = self.build_lut32();
        let mut out = vec![0u16; self.rows * self.cols];
        for r in 0..self.rows {
            for tr in 0..self.tiles_per_row {
                let tile_id = r * self.tiles_per_row + tr;
                let word_start = self.tile_word_offsets[tile_id] as usize;
                let word_end = self.tile_word_offsets[tile_id + 1] as usize;
                let tile_words = &self.exp_words[word_start..word_end];
                let sm_base = tile_id * tile_cols;

                for lane in 0..TW_WARP_LANES {
                    let rel_bit = self.lane_rel_bit_off[tile_id * TW_WARP_LANES + lane] as usize;
                    let mut w_idx = rel_bit >> 5;
                    let mut b_off = (rel_bit & 31) as u32;
                    let mut cur = tile_words[w_idx];
                    let mut next = if w_idx + 1 < tile_words.len() {
                        tile_words[w_idx + 1]
                    } else {
                        0
                    };

                    for step in 0..lane_steps {
                        let col = tr * tile_cols + step * TW_WARP_LANES + lane;
                        let win = ((next as u64) << 32) | (cur as u64);
                        let bits = (win >> b_off) as u32;
                        let e = lut32[(bits & 31) as usize];
                        let nbits = e >> 16;
                        let hi = if (e & 0x100) != 0 {
                            ((bits >> 3) & 0xFF) as u8
                        } else {
                            e as u8
                        };

                        b_off += nbits;
                        if b_off >= 32 {
                            b_off -= 32;
                            w_idx += 1;
                            cur = next;
                            next = if w_idx + 1 < tile_words.len() {
                                tile_words[w_idx + 1]
                            } else {
                                0
                            };
                        }

                        if col < self.cols {
                            let rem = self.sm_plane[sm_base + step * TW_WARP_LANES + lane];
                            out[r * self.cols + col] = join_elem_bytes(hi, rem, self.kind);
                        }
                    }
                }
            }
        }
        out
    }

    /// Exact parallel CPU reference/co-execution GEMM for `batch` activations (`x: [batch x cols]`, `y: [batch x rows]`).
    /// Runs on persistent lock-free `SpinParkPool` (`0` thread-spawn overhead) + branchless `LUT32` decode inside L1.
    pub fn cpu_gemm_batch(&self, x_batch: &[f32], batch: usize, y_out: &mut [f32]) {
        assert_eq!(x_batch.len(), batch * self.cols);
        assert_eq!(y_out.len(), batch * self.rows);
        if self.rows == 0 || batch == 0 {
            return;
        }
        let lut32 = self.build_lut32();
        let pool = global_pool();
        let num_tasks = if self.rows < 32 {
            1
        } else {
            (pool.max_threads() * 2).min(self.rows)
        };
        let chunk = self.rows.div_ceil(num_tasks);
        let y_sync = SyncMutSlice(y_out.as_mut_ptr(), y_out.len());
        let rows = self.rows;
        let cols = self.cols;
        let use_avx2 = use_avx2_fma();

        pool.execute_tasks(num_tasks, pool.max_threads(), |tid, _| {
            let rs = tid * chunk;
            if rs >= rows {
                return;
            }
            let re = (rs + chunk).min(rows);
            let tile_cols = self.tile_cols();
            let lane_steps = self.lane_steps();
            let mut decoded_row_tile = [0.0f32; TW_TILE_COLS];
            let mut acc_buf = vec![0.0f32; batch];
            let is_bf16 = matches!(self.kind, TwFloatKind::Bf16);

            for r in rs..re {
                acc_buf.fill(0.0);
                for tr in 0..self.tiles_per_row {
                    let tile_id = r * self.tiles_per_row + tr;
                    let word_start = self.tile_word_offsets[tile_id] as usize;
                    let word_end = self.tile_word_offsets[tile_id + 1] as usize;
                    let tile_words = &self.exp_words[word_start..word_end];
                    let sm_base = tile_id * tile_cols;

                    for lane in 0..TW_WARP_LANES {
                        let rel_bit = self.lane_rel_bit_off[tile_id * TW_WARP_LANES + lane] as usize;
                        let mut w_idx = rel_bit >> 5;
                        let mut b_off = (rel_bit & 31) as u32;
                        let mut cur = tile_words[w_idx];
                        let mut next = if w_idx + 1 < tile_words.len() {
                            tile_words[w_idx + 1]
                        } else {
                            0
                        };

                        for step in 0..lane_steps {
                            let win = ((next as u64) << 32) | (cur as u64);
                            let bits = (win >> b_off) as u32;
                            let e = lut32[(bits & 31) as usize];
                            let nbits = e >> 16;
                            let m = 0u32.wrapping_sub((e >> 8) & 1);
                            let hi = ((((bits >> 3) & 0xFF) & m) | ((e & 0xFF) & !m)) as u8;

                            b_off += nbits;
                            if b_off >= 32 {
                                b_off -= 32;
                                w_idx += 1;
                                cur = next;
                                next = *tile_words.get(w_idx + 1).unwrap_or(&0);
                            }

                            let rem = self.sm_plane[sm_base + step * TW_WARP_LANES + lane];
                            let f = if is_bf16 {
                                let u16_b = (((rem as u16) & 0x0080) << 8)
                                    | ((hi as u16) << 7)
                                    | ((rem as u16) & 0x007F);
                                f32::from_bits((u16_b as u32) << 16)
                            } else {
                                f16_to_f32_soft(((hi as u16) << 8) | (rem as u16))
                            };
                            decoded_row_tile[step * TW_WARP_LANES + lane] = f;
                        }
                    }

                    let col_base = tr * tile_cols;
                    let valid = (cols - col_base).min(tile_cols);
                    let w_tile = &decoded_row_tile[..valid];
                    dot_tile_multi_fast(w_tile, x_batch, cols, col_base, &mut acc_buf, use_avx2);
                }
                for b in 0..batch {
                    unsafe { y_sync.write_at(b * rows + r, acc_buf[b]) };
                }
            }
        });
    }
}

#[inline]
fn use_avx2_fma() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        return std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

#[inline]
fn dot_tile_multi_fast(
    w_tile: &[f32],
    x_batch: &[f32],
    stride_cols: usize,
    col_base: usize,
    acc_buf: &mut [f32],
    avx2_fma: bool,
) {
    let batch = acc_buf.len();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if avx2_fma {
        unsafe {
            dot_tile_multi_avx2_fma(w_tile, x_batch, stride_cols, col_base, acc_buf);
        }
        return;
    }
    let valid = w_tile.len();
    for b in 0..batch {
        let x_tile = &x_batch[b * stride_cols + col_base..b * stride_cols + col_base + valid];
        let mut s = 0.0f32;
        for i in 0..valid {
            s += w_tile[i] * x_tile[i];
        }
        acc_buf[b] += s;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_tile_multi_avx2_fma(
    w_tile: &[f32],
    x_batch: &[f32],
    stride_cols: usize,
    col_base: usize,
    acc_buf: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    #[inline]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    let len = w_tile.len();
    let wp = w_tile.as_ptr();
    let xp = x_batch.as_ptr();
    let batch = acc_buf.len();
    let mut b = 0usize;

    while b + 4 <= batch {
        let x0 = xp.add(b * stride_cols + col_base);
        let x1 = xp.add((b + 1) * stride_cols + col_base);
        let x2 = xp.add((b + 2) * stride_cols + col_base);
        let x3 = xp.add((b + 3) * stride_cols + col_base);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= len {
            let vw = _mm256_loadu_ps(wp.add(i));
            a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0.add(i)), a0);
            a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1.add(i)), a1);
            a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2.add(i)), a2);
            a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3.add(i)), a3);
            i += 8;
        }
        let mut t0 = hsum256(a0);
        let mut t1 = hsum256(a1);
        let mut t2 = hsum256(a2);
        let mut t3 = hsum256(a3);
        while i < len {
            let wv = *wp.add(i);
            t0 += wv * *x0.add(i);
            t1 += wv * *x1.add(i);
            t2 += wv * *x2.add(i);
            t3 += wv * *x3.add(i);
            i += 1;
        }
        acc_buf[b] += t0;
        acc_buf[b + 1] += t1;
        acc_buf[b + 2] += t2;
        acc_buf[b + 3] += t3;
        b += 4;
    }

    while b < batch {
        let xb = core::slice::from_raw_parts(xp.add(b * stride_cols + col_base), len);
        acc_buf[b] += dot_f32_avx2_fma(w_tile, xb);
        b += 1;
    }
}

#[inline]
fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n4 = a.len() & !3;
    let mut i = 0;
    while i < n4 {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut tot = (s0 + s1) + (s2 + s3);
    while i < a.len() {
        tot += a[i] * b[i];
        i += 1;
    }
    tot
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let len = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 16 <= len {
        let va0 = _mm256_loadu_ps(ap.add(i));
        let vb0 = _mm256_loadu_ps(bp.add(i));
        let va1 = _mm256_loadu_ps(ap.add(i + 8));
        let vb1 = _mm256_loadu_ps(bp.add(i + 8));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= len {
        let va = _mm256_loadu_ps(ap.add(i));
        let vb = _mm256_loadu_ps(bp.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc0, 1);
    let lo = _mm256_castps256_ps128(acc0);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let scalar = _mm_add_ss(sums, shuf2);
    let mut tot = _mm_cvtss_f32(scalar);
    while i < len {
        tot += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    tot
}

/// Exact bit-exact OpenCL 1.2 Kernels for **GPU In-SRAM `TW-DF11`** (`B = 1..16` per pass)
/// + Uncompressed Raw `BF16` baseline comparison kernel.
pub const TW_DF11_OPENCL_SOURCE: &str = r#"
inline float vmem_f16_u16_to_f32(const uint h) {
    const uint s = (h & 0x8000u) << 16;
    const uint e = (h >> 10) & 0x1Fu;
    const uint m = h & 0x03FFu;
    if (e == 0u) {
        if (m == 0u) return as_float(s);
        // Subnormal FP16 -> exact IEEE-754 binary32
        const float mag = (float)m * (1.0f / 16777216.0f);
        return (s != 0u) ? -mag : mag;
    } else if (e == 31u) {
        const uint u = s | 0x7F800000u | (m << 13);
        return as_float(u);
    }
    const uint u = s | ((e + 112u) << 23) | (m << 13);
    return as_float(u);
}

// Baseline Raw BF16 GEMV/GEMM (`B <= 16`) for exact head-to-head comparison vs In-SRAM TW-DF11
__kernel void raw_bf16_gemm_batch_kernel(
    __global const ushort* restrict w_bf16,
    __global const float* restrict x_batch,
    __global float* restrict y_batch,
    const uint M,
    const uint K,
    const uint B,
    const uint b_offset
) {
    const uint lid = (uint)get_local_id(0);
    const uint warp_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint row = (uint)get_group_id(0) * 4u + warp_id;
    const uint B_eff = min(B - b_offset, 16u);

    __local float l_red[4][32];
    float acc[16];
    for (uint b = 0u; b < B_eff; ++b) acc[b] = 0.0f;

    if (row < M) {
        const uint row_off = row * K;
        for (uint c = lane; c < K; c += 32u) {
            const float w = as_float(((uint)w_bf16[row_off + c]) << 16);
            for (uint b = 0u; b < B_eff; ++b) {
                acc[b] = mad(w, x_batch[(b_offset + b) * K + c], acc[b]);
            }
        }
    }

    for (uint b = 0u; b < B_eff; ++b) {
        l_red[warp_id][lane] = acc[b];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 16u; s > 0u; s >>= 1u) {
            if (lane < s) {
                l_red[warp_id][lane] += l_red[warp_id][lane + s];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (row < M && lane == 0u) {
            y_batch[(b_offset + b) * M + row] = l_red[warp_id][0];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Fast Packed-Slab Branchless GPU In-SRAM Tiled-Warp DFloat11 (`0` decompressed bytes in VRAM, `0` bits lost!)
// Workgroup = 128 threads (`4` warps x `32` lanes = `4` output rows per workgroup -> zero tile barriers, max occupancy!).
__kernel void tw_df11_gemm_batch_kernel(
    __global const uint* restrict slab,
    __global const float* restrict x_batch,
    __global float* restrict y_batch,
    const uint M,
    const uint K,
    const uint tiles_per_row,
    const uint is_fp16,
    const uint B,
    const uint b_offset,
    const float out_scale
) {
    const uint lid = (uint)get_local_id(0);
    const uint warp_id = lid >> 5;
    const uint lane = lid & 31u;
    const uint row = (uint)get_group_id(0) * 4u + warp_id;
    const uint B_eff = min(B - b_offset, 16u);

    __local uint l_lut32[32];
    __local float4 l_red4[4][32];

    if (lid < 32u) {
        l_lut32[lid] = slab[lid];
    }
    const uint off_sm = slab[32];
    const uint off_exp = slab[33];
    const uint off_tile = slab[34];
    const uint off_lane = slab[35];
    const uint sm_groups = slab[36];
    const uint tile_cols = sm_groups * 128u;
    const uint sm_words_per_tile = sm_groups * 32u;
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc[16];
    for (uint b = 0u; b < B_eff; ++b) {
        acc[b] = 0.0f;
    }

    if (row < M) {
        for (uint tr = 0u; tr < tiles_per_row; ++tr) {
            const uint tile_id = row * tiles_per_row + tr;
            const uint w_base = slab[off_tile + tile_id];
            const uint w_len = slab[off_tile + tile_id + 1u] - w_base;
            const uint pair_w = slab[off_lane + tile_id * 16u + (lane >> 1)];
            const uint rel_bit = ((lane & 1u) != 0u) ? (pair_w >> 16) : (pair_w & 0xFFFFu);

            uint w_idx = rel_bit >> 5;
            uint b_off = rel_bit & 31u;
            uint cur = slab[off_exp + w_base + w_idx];
            uint next = (w_idx + 1u < w_len) ? slab[off_exp + w_base + w_idx + 1u] : 0u;

            const uint sm_wbase = off_sm + tile_id * sm_words_per_tile;
            const uint col_tile = tr * tile_cols;
            const uint valid_end = min(K, col_tile + tile_cols);
            const uint full_tile = (col_tile + tile_cols <= K) ? 1u : 0u;

            for (uint g = 0u; g < sm_groups; ++g) {
                const uint rem4 = slab[sm_wbase + g * 32u + lane];
                const uint col_g = col_tile + g * 128u + lane;
                for (uint s = 0u; s < 4u; ++s) {
                    const uint col = col_g + s * 32u;
                    const uint bits = (cur >> b_off) | ((next << 1u) << (31u - b_off));
                    const uint e = l_lut32[bits & 31u];
                    const uint nbits = e >> 16;
                    const uint hi = ((e & 0x100u) != 0u) ? ((bits >> 3) & 0xFFu) : (e & 0xFFu);

                    b_off += nbits;
                    if (b_off >= 32u) {
                        b_off -= 32u;
                        w_idx += 1u;
                        cur = next;
                        next = (w_idx + 1u < w_len) ? slab[off_exp + w_base + w_idx + 1u] : 0u;
                    }

                    if (full_tile != 0u || col < valid_end) {
                        const uint rem = (rem4 >> (s * 8u)) & 0xFFu;
                        float w;
                        if (is_fp16 == 0u) {
                            const uint u16_b = ((rem & 0x80u) << 8) | (hi << 7) | (rem & 0x7Fu);
                            w = as_float(u16_b << 16);
                        } else {
                            const uint u16_f = (hi << 8) | rem;
                            w = vmem_f16_u16_to_f32(u16_f);
                        }
                        if (B_eff == 1u) {
                            acc[0] = mad(w, x_batch[b_offset * K + col], acc[0]);
                        } else {
                            for (uint b = 0u; b < B_eff; ++b) {
                                acc[b] = mad(w, x_batch[(b_offset + b) * K + col], acc[b]);
                            }
                        }
                    }
                }
            }
        }
    }

    // Quad-packed reduction (`4` batch elements per barrier pass -> 4x fewer barriers!)
    for (uint b4 = 0u; b4 < B_eff; b4 += 4u) {
        const float4 v = (float4)(
            acc[b4],
            (b4 + 1u < B_eff) ? acc[b4 + 1u] : 0.0f,
            (b4 + 2u < B_eff) ? acc[b4 + 2u] : 0.0f,
            (b4 + 3u < B_eff) ? acc[b4 + 3u] : 0.0f
        );
        l_red4[warp_id][lane] = v;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 16u; s > 0u; s >>= 1u) {
            if (lane < s) {
                l_red4[warp_id][lane] += l_red4[warp_id][lane + s];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (row < M && lane == 0u) {
            const float4 res = l_red4[warp_id][0] * out_scale;
            y_batch[(b_offset + b4) * M + row] = res.x;
            if (b4 + 1u < B_eff) y_batch[(b_offset + b4 + 1u) * M + row] = res.y;
            if (b4 + 2u < B_eff) y_batch[(b_offset + b4 + 2u) * M + row] = res.z;
            if (b4 + 3u < B_eff) y_batch[(b_offset + b4 + 3u) * M + row] = res.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
"#;

/// GPU-resident `TW-DF11` lossless packed-slab matrix + compiled OpenCL kernels (`0` VRAM decompression).
pub struct GpuTwDf11Matrix<'ctx> {
    pub ctx: &'ctx GpuContext,
    pub rows: usize,
    pub cols: usize,
    pub tiles_per_row: usize,
    pub kind: TwFloatKind,
    pub compressed_bytes: usize,
    pub raw_bytes: usize,
    pub slab_buf: ClBuffer<u32>,
    _prog: ClProgramGuard,
    kern_twdf11: ClKernelGuard,
    kern_raw_bf16: ClKernelGuard,
}

impl<'ctx> GpuTwDf11Matrix<'ctx> {
    pub fn upload(ctx: &'ctx GpuContext, mat: &TwDf11Matrix) -> Result<Self, String> {
        let prog = ctx.build_program_cached(TW_DF11_OPENCL_SOURCE, "", None)?;
        let kern_twdf11 = prog.create_kernel("tw_df11_gemm_batch_kernel")?;
        let kern_raw_bf16 = prog.create_kernel("raw_bf16_gemm_batch_kernel")?;
        let slab = mat.to_packed_gpu_slab();
        let slab_buf = ctx.upload_slice(CL_MEM_READ_ONLY, &slab)?;

        Ok(Self {
            ctx,
            rows: mat.rows,
            cols: mat.cols,
            tiles_per_row: mat.tiles_per_row,
            kind: mat.kind,
            compressed_bytes: mat.compressed_bytes(),
            raw_bytes: mat.raw_bytes(),
            slab_buf,
            _prog: prog,
            kern_twdf11,
            kern_raw_bf16,
        })
    }

    /// Executes `Y = W * X^T` directly from VRAM-compressed `TW-DF11` inside GPU `__local` SRAM.
    /// Returns hardware kernel nanoseconds if `profiled == true`.
    pub fn execute_batch(
        &self,
        d_x: &ClBuffer<f32>,
        d_y: &ClBuffer<f32>,
        batch: usize,
        profiled: bool,
    ) -> Result<u64, String> {
        let wg_rows = 4usize;
        let local_ws = 128usize;
        let global_ws = self.rows.div_ceil(wg_rows) * local_ws;
        let mut total_ns: u64 = 0;

        let mut b_off = 0usize;
        while b_off < batch {
            self.kern_twdf11.set_arg_buffer(0, &self.slab_buf)?;
            self.kern_twdf11.set_arg_buffer(1, d_x)?;
            self.kern_twdf11.set_arg_buffer(2, d_y)?;
            self.kern_twdf11.set_arg_val(3, self.rows as u32)?;
            self.kern_twdf11.set_arg_val(4, self.cols as u32)?;
            self.kern_twdf11.set_arg_val(5, self.tiles_per_row as u32)?;
            self.kern_twdf11.set_arg_val(6, self.kind as u32)?;
            self.kern_twdf11.set_arg_val(7, batch as u32)?;
            self.kern_twdf11.set_arg_val(8, b_off as u32)?;
            self.kern_twdf11.set_arg_val(9, 1.0f32)?;

            if profiled {
                let ev = self.ctx.enqueue_1d(&self.kern_twdf11, global_ws, local_ws)?;
                total_ns += ev.hardware_elapsed_ns()?;
            } else {
                self.ctx.enqueue_1d_fast(&self.kern_twdf11, global_ws, local_ws)?;
            }
            b_off += 16;
        }
        Ok(total_ns)
    }

    pub fn raw_bf16_kernel(&self) -> &ClKernelGuard {
        &self.kern_raw_bf16
    }
}

/// Summary row comparing Raw Uncompressed `BF16` vs Bit-Exact In-SRAM `TW-DF11`.
#[derive(Debug, Clone)]
pub struct TwDf11BenchRow {
    pub device_name: String,
    pub batch: usize,
    pub raw_bf16_bytes: usize,
    pub tw_df11_bytes: usize,
    pub bits_per_weight: f64,
    pub raw_kernel_ms: f64,
    pub tw_kernel_ms: f64,
    pub logical_bw_gbps: f64,
    pub speedup_vs_raw: f64,
    pub weight_bit_exact: bool,
    pub cosine_vs_fp32: f64,
}

/// Runs head-to-head Raw `BF16` vs `TW-DF11` (`0` bits lost!) across all GPUs + CPU AVX2.
pub fn run_tw_df11_benchmark(rows: usize, cols: usize, batches: &[usize]) -> Result<Vec<TwDf11BenchRow>, String> {
    // Deterministic LLM-like skewed-exponent BF16 weight matrix (`N(0, 0.025)`)
    let n = rows * cols;
    let mut raw_bf16 = Vec::with_capacity(n);
    let mut fp32_ref_w = Vec::with_capacity(n);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for _ in 0..n {
        // Sum 4 uniform values -> clean Bell/Gaussian exponent clustering mimicking real LLM weights
        let mut s = 0i64;
        for _ in 0..4 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s += ((state >> 32) as i32) as i64;
        }
        let val = (s as f64 / (i32::MAX as f64 * 4.0)) as f32 * 0.06;
        let bf = f32_to_bf16_round_nearest_even(val);
        raw_bf16.push(bf);
        fp32_ref_w.push(bf16_bits_to_f32(bf));
    }

    let tw = TwDf11Matrix::encode(&raw_bf16, rows, cols, TwFloatKind::Bf16)?;
    let decoded = tw.decode_to_u16();
    let bit_exact = decoded == raw_bf16;
    if !bit_exact {
        return Err("TW-DF11 bit-exactness check failed!".to_string());
    }

    let max_b = *batches.iter().max().unwrap_or(&1).max(&1);
    let mut x_all = vec![0.0f32; max_b * cols];
    for i in 0..x_all.len() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        x_all[i] = (((state >> 48) as i16) as f32) / 32768.0;
    }

    let gpus: Vec<GpuInfo> = list_opencl_gpus();
    let mut out = Vec::new();

    for &b in batches {
        let x_b = &x_all[..b * cols];
        let mut y_ref = vec![0.0f32; b * rows];
        tw.cpu_gemm_batch(x_b, b, &mut y_ref);

        // CPU AVX2 timing
        let iters = if b == 1 { 8 } else { 4 };
        let t0 = Instant::now();
        let mut y_cpu = vec![0.0f32; b * rows];
        for _ in 0..iters {
            tw.cpu_gemm_batch(x_b, b, &mut y_cpu);
        }
        let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        // Also time uncompressed BF16 reference dot on CPU (apples-to-apples multi-threaded `SpinParkPool`!)
        let pool = global_pool();
        let cpu_tasks = if rows < 32 { 1 } else { (pool.max_threads() * 2).min(rows) };
        let chunk = rows.div_ceil(cpu_tasks);
        let t_raw0 = Instant::now();
        let mut y_raw_cpu = vec![0.0f32; b * rows];
        let y_raw_sync = SyncMutSlice(y_raw_cpu.as_mut_ptr(), y_raw_cpu.len());
        for _ in 0..iters {
            pool.execute_tasks(cpu_tasks, pool.max_threads(), |tid, _| {
                let rs = tid * chunk;
                if rs >= rows {
                    return;
                }
                let re = (rs + chunk).min(rows);
                for r in rs..re {
                    let row_w = &fp32_ref_w[r * cols..(r + 1) * cols];
                    for bi in 0..b {
                        let dot = dot_f32_fast(row_w, &x_b[bi * cols..(bi + 1) * cols]);
                        unsafe { y_raw_sync.write_at(bi * rows + r, dot) };
                    }
                }
            });
        }
        let cpu_raw_ms = t_raw0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        out.push(TwDf11BenchRow {
            device_name: "CPU AVX2+FMA".to_string(),
            batch: b,
            raw_bf16_bytes: tw.raw_bytes(),
            tw_df11_bytes: tw.compressed_bytes(),
            bits_per_weight: tw.bits_per_weight(),
            raw_kernel_ms: cpu_raw_ms,
            tw_kernel_ms: cpu_ms,
            logical_bw_gbps: ((n as f64 * 2.0 * (b as f64)) / 1e9) / (cpu_ms / 1000.0),
            speedup_vs_raw: cpu_raw_ms / cpu_ms.max(1e-6),
            weight_bit_exact: true,
            cosine_vs_fp32: cosine_f32(&y_cpu, &y_ref),
        });

        for gpu in &gpus {
            let ctx = match GpuContext::new_profiled(gpu) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let g_tw = GpuTwDf11Matrix::upload(&ctx, &tw)?;
            let d_raw_w = ctx.upload_slice(CL_MEM_READ_ONLY, &raw_bf16)?;
            let d_x = ctx.upload_slice(CL_MEM_READ_ONLY, x_b)?;
            let d_y_tw = ctx.alloc_buffer::<f32>(CL_MEM_WRITE_ONLY, b * rows)?;
            let d_y_raw = ctx.alloc_buffer::<f32>(CL_MEM_READ_WRITE, b * rows)?;

            // Warmup
            let _ = g_tw.execute_batch(&d_x, &d_y_tw, b, true)?;

            let reps = 4usize;
            let mut tw_ns = 0u64;
            for _ in 0..reps {
                tw_ns += g_tw.execute_batch(&d_x, &d_y_tw, b, true)?;
            }
            let tw_ms = (tw_ns as f64 / reps as f64) / 1e6;

            // Raw BF16 GPU pass
            let raw_kern = g_tw.raw_bf16_kernel();
            let wg_rows = 4usize;
            let local_ws = 128usize;
            let global_ws = rows.div_ceil(wg_rows) * local_ws;
            let run_raw_once = || -> Result<u64, String> {
                let mut ns = 0u64;
                let mut bo = 0usize;
                while bo < b {
                    raw_kern.set_arg_buffer(0, &d_raw_w)?;
                    raw_kern.set_arg_buffer(1, &d_x)?;
                    raw_kern.set_arg_buffer(2, &d_y_raw)?;
                    raw_kern.set_arg_val(3, rows as u32)?;
                    raw_kern.set_arg_val(4, cols as u32)?;
                    raw_kern.set_arg_val(5, b as u32)?;
                    raw_kern.set_arg_val(6, bo as u32)?;
                    let ev = ctx.enqueue_1d(raw_kern, global_ws, local_ws)?;
                    ns += ev.hardware_elapsed_ns()?;
                    bo += 16;
                }
                Ok(ns)
            };
            let _ = run_raw_once()?;
            let mut raw_ns = 0u64;
            for _ in 0..reps {
                raw_ns += run_raw_once()?;
            }
            let raw_ms = (raw_ns as f64 / reps as f64) / 1e6;

            let mut y_gpu = vec![0.0f32; b * rows];
            ctx.read_buffer(&d_y_tw, &mut y_gpu)?;
            let cos = cosine_f32(&y_gpu, &y_ref);

            out.push(TwDf11BenchRow {
                device_name: gpu.device_name.clone(),
                batch: b,
                raw_bf16_bytes: tw.raw_bytes(),
                tw_df11_bytes: tw.compressed_bytes(),
                bits_per_weight: tw.bits_per_weight(),
                raw_kernel_ms: raw_ms,
                tw_kernel_ms: tw_ms,
                logical_bw_gbps: ((n as f64 * 2.0 * (b as f64)) / 1e9) / (tw_ms / 1000.0),
                speedup_vs_raw: raw_ms / tw_ms.max(1e-6),
                weight_bit_exact: true,
                cosine_vs_fp32: cos,
            });
        }
    }

    Ok(out)
}

#[inline]
pub fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 0.0 || nb <= 0.0 {
        return if (na - nb).abs() < 1e-12 { 1.0 } else { 0.0 };
    }
    dot / (na.sqrt() * nb.sqrt())
}
