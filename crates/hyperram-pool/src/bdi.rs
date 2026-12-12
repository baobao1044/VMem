// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Base-Delta-Immediate v2 (`BdiPage`) 64-byte cache-line codec with O(1) popcnt-free sub-page random access.
//!
//! Each 4,096-byte page is partitioned into 64 independent 64-byte cache lines.
//! A fixed 128-byte directory (`64 x u16` little-endian entries) precedes the tightly
//! packed 4-byte-aligned cache-line payloads inside a single `Box<[u8]>`, enabling direct O(1)
//! lookup of any single cache line or `u64` word without touching neighboring cache lines.
//!
//! v5.0 Modes (`0..=7`):
//! - `0` ([`BdiLineMode::Zero`]): `0 B`
//! - `1` ([`BdiLineMode::RepeatU64`]): `8 B`
//! - `2` ([`BdiLineMode::Base8Delta1`]): `16 B`
//! - `3` ([`BdiLineMode::Base4Delta1`]): `20 B`
//! - `4` ([`BdiLineMode::Base8Delta2`]): `24 B`
//! - `5` ([`BdiLineMode::Raw64`]): `64 B`
//! - `6` ([`BdiLineMode::ZeroMask8Delta1`]): `16 B` fixed-slot (`8B base + 8B slots` with `0x80` zero sentinel;
//!   solves `NULL` / `0` adjacent to 64-bit pointers in `16 B` with `O(1)` popcnt-free lookup!)
//! - `7` ([`BdiLineMode::FloatExpSplit`]): `28..56 B` 4-byte-aligned extended `ZeroMask8 + Base8Delta2` (`28 B`)
//!   and `FloatExpSplit` (`BF16` / `FP16` / `FP32` / `u32` spans, `36..56 B`) with `O(1)` popcnt-free lookup.

use hyperram_simd::{bdi_decode_line, bdi_nonzero_mask8, BdiSimdMode};

pub const PAGE_SIZE: usize = 4096;
pub const CACHE_LINE_SIZE: usize = 64;
pub const CACHE_LINES_PER_PAGE: usize = PAGE_SIZE / CACHE_LINE_SIZE;
pub const DIR_BYTES: usize = CACHE_LINES_PER_PAGE * 2; // 128 bytes

const ZM8_DELTA1_ZERO_SENTINEL: u8 = 0x80; // -128i8 reserved for exact 0u64 lanes

// Sub-mode discriminators stored in `payload[0]` when `BdiLineMode::FloatExpSplit` (tag = 7):
const SUB_ZM8_DELTA2: u8 = 0; // 28 B: [0, nz_mask8, 0, 0] + u64 base + 8 x i16 deltas
const SUB_ZM16_BASE4_DELTA2: u8 = 1; // 40 B: [1, 0, mask_lo, mask_hi] + u32 base + 16 x i16 deltas
const SUB_F16_EXP2B: u8 = 2; // 48 B: [2, base_mag_hi, 0, 0] + u32 signs + 8B 2-bit mag_hi + 32B lo
const SUB_F16_EXP4B: u8 = 3; // 56 B: [3, base_mag_hi, 0, 0] + u32 signs + 16B 4-bit mag_hi + 32B lo
const SUB_U32_CONST_HI16: u8 = 4; // 36 B: [4, 0, hi_lo, hi_hi] + 16 x u16 low halves
const SUB_U32_CONST_LO16: u8 = 5; // 36 B: [5, 0, lo_lo, lo_hi] + 16 x u16 high halves

/// Lossless encoding mode chosen for an individual 64-byte cache line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BdiLineMode {
    /// All 64 bytes are zero (`0` payload bytes).
    Zero = 0,
    /// 8 identical little-endian `u64` words (`8` payload bytes).
    RepeatU64 = 1,
    /// `u64` base + 8 signed `i8` wrapping deltas (`16` payload bytes).
    Base8Delta1 = 2,
    /// `u32` base + 16 signed `i8` wrapping deltas (`20` payload bytes).
    Base4Delta1 = 3,
    /// `u64` base + 8 signed `i16` wrapping deltas (`24` payload bytes).
    Base8Delta2 = 4,
    /// Uncompressed 64-byte cache line (`64` payload bytes).
    Raw64 = 5,
    /// `ZeroMask8 + Base8Delta1`: `u64` base + 8 fixed 1-byte slots (`0x80` = `0u64`, `-127..=127` = `i8` delta; `16` payload bytes).
    ZeroMask8Delta1 = 6,
    /// Extended `ZeroMask8 + Base8Delta2` (`28 B`) / `FloatExpSplit` (`BF16`/`FP16`/`FP32`/`u32` spans, `36..56 B`).
    FloatExpSplit = 7,
}

impl BdiLineMode {
    #[inline]
    pub const fn from_tag(tag: u16) -> Self {
        match tag {
            0 => Self::Zero,
            1 => Self::RepeatU64,
            2 => Self::Base8Delta1,
            3 => Self::Base4Delta1,
            4 => Self::Base8Delta2,
            5 => Self::Raw64,
            6 => Self::ZeroMask8Delta1,
            7 => Self::FloatExpSplit,
            _ => unreachable!(),
        }
    }
}

/// Upper-bound payload byte count for `mode_tag` (`0..=7`) used by AMAC Stage-1 L1d prefetching
/// prior to reading the payload header.
#[inline]
pub const fn mode_max_prefetch_bytes(mode_tag: u8) -> usize {
    match mode_tag & 0x7 {
        0 => 0,
        1 => 8,
        2 | 6 => 16,
        3 => 20,
        4 => 24,
        7 => 56,
        _ => 64,
    }
}

#[cfg(test)]
#[inline]
fn ext_submode_payload_len(sub_tag: u8) -> usize {
    match sub_tag {
        SUB_ZM8_DELTA2 => 28,
        SUB_U32_CONST_HI16 | SUB_U32_CONST_LO16 => 36,
        SUB_ZM16_BASE4_DELTA2 => 40,
        SUB_F16_EXP2B => 48,
        SUB_F16_EXP4B => 56,
        _ => panic!("corrupt BdiLineMode::FloatExpSplit sub-mode tag {sub_tag}"),
    }
}

#[inline]
fn write_dir_entry(buf: &mut [u8], line_idx: usize, mode: BdiLineMode, payload_offset: usize) {
    debug_assert_eq!(payload_offset & 3, 0);
    let word_offset = (payload_offset >> 2) as u16;
    let entry = (word_offset << 3) | (mode as u16);
    let eb = entry.to_le_bytes();
    buf[line_idx * 2] = eb[0];
    buf[line_idx * 2 + 1] = eb[1];
}

/// Classifies and encodes a single 64-byte cache line into `out_payload[..len]`,
/// strictly choosing the smallest lossless representation (`len` is always a multiple of 4).
#[inline]
pub fn encode_line_into(
    line: &[u8; CACHE_LINE_SIZE],
    out_payload: &mut [u8; CACHE_LINE_SIZE],
) -> (BdiLineMode, usize) {
    let nz_mask = bdi_nonzero_mask8(line);
    if nz_mask == 0 {
        return (BdiLineMode::Zero, 0);
    }

    let mut w = [0u64; 8];
    for k in 0..8 {
        let s = k * 8;
        w[k] = u64::from_le_bytes(line[s..s + 8].try_into().unwrap());
    }

    let w0 = w[0];
    if nz_mask == 0xFF
        && (w[1] == w0)
        && (w[2] == w0)
        && (w[3] == w0)
        && (w[4] == w0)
        && (w[5] == w0)
        && (w[6] == w0)
        && (w[7] == w0)
    {
        out_payload[..8].copy_from_slice(&w0.to_le_bytes());
        return (BdiLineMode::RepeatU64, 8);
    }

    // Compute u64 relative differences against w0 for Base8Delta1 (16 B) and Base8Delta2 (24 B).
    let mut rel8 = [0i64; 8];
    let mut min8 = 0i64;
    let mut max8 = 0i64;
    let mut fits_i16_window = true;
    for k in 1..8 {
        let r = w[k].wrapping_sub(w0) as i64;
        if !(-65535..=65535).contains(&r) {
            fits_i16_window = false;
            break;
        }
        rel8[k] = r;
        if r < min8 {
            min8 = r;
        }
        if r > max8 {
            max8 = r;
        }
    }

    // Mode 2: Base8Delta1 = 16 B
    if fits_i16_window && (max8 - min8) <= 255 {
        let shift = if min8 >= -128 && max8 <= 127 {
            0
        } else {
            min8 + 128
        };
        let base = w0.wrapping_add(shift as u64);
        out_payload[..8].copy_from_slice(&base.to_le_bytes());
        for k in 0..8 {
            out_payload[8 + k] = ((rel8[k] - shift) as i8) as u8;
        }
        return (BdiLineMode::Base8Delta1, 16);
    }

    // Precompute non-zero u64 anchor differences when `0 < nz_mask < 0xFF` for Mode 6 (16 B) and Mode 7.0 (28 B).
    let mut zm8_fits_i16 = false;
    let mut zm8_anchor = 0u64;
    let mut zm8_rel = [0i64; 8];
    let mut zm8_min = 0i64;
    let mut zm8_max = 0i64;
    if nz_mask != 0xFF {
        let first_nz = nz_mask.trailing_zeros() as usize;
        zm8_anchor = w[first_nz];
        zm8_fits_i16 = true;
        for k in (first_nz + 1)..8 {
            if (nz_mask & (1u8 << k)) == 0 {
                continue;
            }
            let r = w[k].wrapping_sub(zm8_anchor) as i64;
            if !(-65535..=65535).contains(&r) {
                zm8_fits_i16 = false;
                break;
            }
            zm8_rel[k] = r;
            if r < zm8_min {
                zm8_min = r;
            }
            if r > zm8_max {
                zm8_max = r;
            }
        }

        // Mode 6: ZeroMask8Delta1 = 16 B (8 B base + 8 x 1 B fixed slots, 0x80 = zero sentinel, -127..=127 deltas)
        if zm8_fits_i16 && (zm8_max - zm8_min) <= 254 {
            let shift = if zm8_min >= -127 && zm8_max <= 127 {
                0
            } else {
                zm8_min + 127
            };
            let base = zm8_anchor.wrapping_add(shift as u64);
            out_payload[..8].copy_from_slice(&base.to_le_bytes());
            for k in 0..8 {
                if (nz_mask & (1u8 << k)) == 0 {
                    out_payload[8 + k] = ZM8_DELTA1_ZERO_SENTINEL;
                } else {
                    let d = ((zm8_rel[k] - shift) as i8) as u8;
                    debug_assert_ne!(d, ZM8_DELTA1_ZERO_SENTINEL);
                    out_payload[8 + k] = d;
                }
            }
            return (BdiLineMode::ZeroMask8Delta1, 16);
        }
    }

    // Extract 16 x u32 lanes once for Mode 3 (Base4Delta1 = 20 B) and Mode 7 u32/FP32 sub-modes.
    let mut u = [0u32; 16];
    let mut nz_mask16 = 0u16;
    for k in 0..8 {
        let lo = w[k] as u32;
        let hi = (w[k] >> 32) as u32;
        u[k * 2] = lo;
        u[k * 2 + 1] = hi;
        if lo != 0 {
            nz_mask16 |= 1u16 << (k * 2);
        }
        if hi != 0 {
            nz_mask16 |= 1u16 << (k * 2 + 1);
        }
    }

    // Mode 3: Base4Delta1 = 20 B
    {
        let u0 = u[0];
        let mut rel4 = [0i64; 16];
        let mut min4 = 0i64;
        let mut max4 = 0i64;
        let mut fits_u32_d1 = true;
        for j in 1..16 {
            let r = (u[j].wrapping_sub(u0) as i32) as i64;
            if !(-255..=255).contains(&r) {
                fits_u32_d1 = false;
                break;
            }
            rel4[j] = r;
            if r < min4 {
                min4 = r;
            }
            if r > max4 {
                max4 = r;
            }
        }
        if fits_u32_d1 && (max4 - min4) <= 255 {
            let shift = if min4 >= -128 && max4 <= 127 {
                0
            } else {
                min4 + 128
            };
            let base = u0.wrapping_add(shift as i32 as u32);
            out_payload[..4].copy_from_slice(&base.to_le_bytes());
            for j in 0..16 {
                out_payload[4 + j] = ((rel4[j] - shift) as i8) as u8;
            }
            return (BdiLineMode::Base4Delta1, 20);
        }
    }

    // Mode 4: Base8Delta2 = 24 B
    if fits_i16_window && (max8 - min8) <= 65535 {
        let shift = if min8 >= -32768 && max8 <= 32767 {
            0
        } else {
            min8 + 32768
        };
        let base = w0.wrapping_add(shift as u64);
        out_payload[..8].copy_from_slice(&base.to_le_bytes());
        for k in 0..8 {
            let db = ((rel8[k] - shift) as i16).to_le_bytes();
            out_payload[8 + k * 2] = db[0];
            out_payload[8 + k * 2 + 1] = db[1];
        }
        return (BdiLineMode::Base8Delta2, 24);
    }

    // Mode 7 (Sub-mode 0): ZeroMask8 + Base8Delta2 = 28 B (64-bit pointers + NULLs across +-32 KiB)
    if zm8_fits_i16 && (zm8_max - zm8_min) <= 65535 {
        let shift = if zm8_min >= -32768 && zm8_max <= 32767 {
            0
        } else {
            zm8_min + 32768
        };
        let base = zm8_anchor.wrapping_add(shift as u64);
        out_payload[0] = SUB_ZM8_DELTA2;
        out_payload[1] = nz_mask;
        out_payload[2] = 0;
        out_payload[3] = 0;
        out_payload[4..12].copy_from_slice(&base.to_le_bytes());
        for k in 0..8 {
            let d = if (nz_mask & (1u8 << k)) != 0 {
                (zm8_rel[k] - shift) as i16
            } else {
                0i16
            };
            let db = d.to_le_bytes();
            out_payload[12 + k * 2] = db[0];
            out_payload[12 + k * 2 + 1] = db[1];
        }
        return (BdiLineMode::FloatExpSplit, 28);
    }

    // Mode 7 (Sub-mode 4 / 5): Constant upper-16 (`u32` 16-bit spans) or constant lower-16 (`BF16`-in-`FP32`) = 36 B
    {
        let hi0 = (u[0] >> 16) as u16;
        let lo0 = (u[0] & 0xFFFF) as u16;
        let mut same_hi = true;
        let mut same_lo = true;
        for &val in &u[1..16] {
            if ((val >> 16) as u16) != hi0 {
                same_hi = false;
            }
            if ((val & 0xFFFF) as u16) != lo0 {
                same_lo = false;
            }
            if !same_hi && !same_lo {
                break;
            }
        }
        if same_hi {
            let cb = hi0.to_le_bytes();
            out_payload[0] = SUB_U32_CONST_HI16;
            out_payload[1] = 0;
            out_payload[2] = cb[0];
            out_payload[3] = cb[1];
            for j in 0..16 {
                let vb = ((u[j] & 0xFFFF) as u16).to_le_bytes();
                out_payload[4 + j * 2] = vb[0];
                out_payload[4 + j * 2 + 1] = vb[1];
            }
            return (BdiLineMode::FloatExpSplit, 36);
        }
        if same_lo {
            let cb = lo0.to_le_bytes();
            out_payload[0] = SUB_U32_CONST_LO16;
            out_payload[1] = 0;
            out_payload[2] = cb[0];
            out_payload[3] = cb[1];
            for j in 0..16 {
                let vb = ((u[j] >> 16) as u16).to_le_bytes();
                out_payload[4 + j * 2] = vb[0];
                out_payload[4 + j * 2 + 1] = vb[1];
            }
            return (BdiLineMode::FloatExpSplit, 36);
        }
    }

    // Mode 7 (Sub-mode 1): ZeroMask16 + Base4Delta2 = 40 B (`u32` +-32 Ki spans + zeros & narrow-exp `FP32` + 0.0f32)
    if nz_mask16 != 0 {
        let first_nz = nz_mask16.trailing_zeros() as usize;
        let anchor32 = u[first_nz];
        let mut rel4_nz = [0i64; 16];
        let mut min4_nz = 0i64;
        let mut max4_nz = 0i64;
        let mut fits_u32_d2 = true;
        for j in (first_nz + 1)..16 {
            if (nz_mask16 & (1u16 << j)) == 0 {
                continue;
            }
            let r = (u[j].wrapping_sub(anchor32) as i32) as i64;
            if !(-65535..=65535).contains(&r) {
                fits_u32_d2 = false;
                break;
            }
            rel4_nz[j] = r;
            if r < min4_nz {
                min4_nz = r;
            }
            if r > max4_nz {
                max4_nz = r;
            }
        }
        if fits_u32_d2 && (max4_nz - min4_nz) <= 65535 {
            let shift = if min4_nz >= -32768 && max4_nz <= 32767 {
                0
            } else {
                min4_nz + 32768
            };
            let base32 = anchor32.wrapping_add(shift as i32 as u32);
            let mb = nz_mask16.to_le_bytes();
            out_payload[0] = SUB_ZM16_BASE4_DELTA2;
            out_payload[1] = 0;
            out_payload[2] = mb[0];
            out_payload[3] = mb[1];
            out_payload[4..8].copy_from_slice(&base32.to_le_bytes());
            for j in 0..16 {
                let d = if (nz_mask16 & (1u16 << j)) != 0 {
                    (rel4_nz[j] - shift) as i16
                } else {
                    0i16
                };
                let db = d.to_le_bytes();
                out_payload[8 + j * 2] = db[0];
                out_payload[8 + j * 2 + 1] = db[1];
            }
            return (BdiLineMode::FloatExpSplit, 40);
        }
    }

    // Mode 7 (Sub-mode 2 = 48 B / Sub-mode 3 = 56 B): `FloatExpSplit` for `32 x BF16 / FP16 / i16`
    // Separates 1-bit sign plane (`32b = 4B`), 7-bit upper exponent/magnitude plane (`mag_hi`), and 8-bit mantissa/low plane (`32B`).
    {
        let mut signs32 = 0u32;
        let mut mag_hi = [0u8; 32];
        let mut lo_bytes = [0u8; 32];
        let mut min_nz_hi = 127u8;
        let mut max_nz_hi = 0u8;
        let mut any_nz_hi = false;

        for m in 0..32 {
            let val16 = u16::from_le_bytes([line[m * 2], line[m * 2 + 1]]);
            if (val16 & 0x8000) != 0 {
                signs32 |= 1u32 << m;
            }
            let mh = ((val16 >> 8) & 0x7F) as u8;
            mag_hi[m] = mh;
            lo_bytes[m] = (val16 & 0xFF) as u8;
            if mh != 0 {
                any_nz_hi = true;
                if mh < min_nz_hi {
                    min_nz_hi = mh;
                }
                if mh > max_nz_hi {
                    max_nz_hi = mh;
                }
            }
        }

        let base_mag_hi = if any_nz_hi { min_nz_hi } else { 0 };
        let span_hi = if any_nz_hi {
            max_nz_hi - min_nz_hi
        } else {
            0
        };

        if span_hi <= 2 {
            // 2-bit codes: 0 => mag_hi == 0, 1..=3 => base_mag_hi + (code - 1) -> 48 B total
            out_payload[0] = SUB_F16_EXP2B;
            out_payload[1] = base_mag_hi;
            out_payload[2] = 0;
            out_payload[3] = 0;
            out_payload[4..8].copy_from_slice(&signs32.to_le_bytes());
            for word_idx in 0..8 {
                let mut packed_byte = 0u8;
                for sub in 0..4 {
                    let m = word_idx * 4 + sub;
                    let mh = mag_hi[m];
                    let code = if mh == 0 { 0u8 } else { (mh - base_mag_hi) + 1 };
                    debug_assert!(code <= 3);
                    packed_byte |= code << (sub * 2);
                }
                out_payload[8 + word_idx] = packed_byte;
            }
            out_payload[16..48].copy_from_slice(&lo_bytes);
            return (BdiLineMode::FloatExpSplit, 48);
        } else if span_hi <= 14 {
            // 4-bit codes: 0 => mag_hi == 0, 1..=15 => base_mag_hi + (code - 1) -> 56 B total
            out_payload[0] = SUB_F16_EXP4B;
            out_payload[1] = base_mag_hi;
            out_payload[2] = 0;
            out_payload[3] = 0;
            out_payload[4..8].copy_from_slice(&signs32.to_le_bytes());
            for byte_idx in 0..16 {
                let m0 = byte_idx * 2;
                let m1 = m0 + 1;
                let c0 = if mag_hi[m0] == 0 {
                    0u8
                } else {
                    (mag_hi[m0] - base_mag_hi) + 1
                };
                let c1 = if mag_hi[m1] == 0 {
                    0u8
                } else {
                    (mag_hi[m1] - base_mag_hi) + 1
                };
                debug_assert!(c0 <= 15 && c1 <= 15);
                out_payload[8 + byte_idx] = c0 | (c1 << 4);
            }
            out_payload[24..56].copy_from_slice(&lo_bytes);
            return (BdiLineMode::FloatExpSplit, 56);
        }
    }

    // Mode 5: Raw64 = 64 B
    out_payload.copy_from_slice(line);
    (BdiLineMode::Raw64, CACHE_LINE_SIZE)
}

/// Encodes a 4,096-byte page directly into caller-provided `out` (`128 + 4096 = 4224` B).
/// Returns `Some(total_len)` iff `total_len < 4096`, or `None` if incompressible.
pub fn encode_page_into(
    page: &[u8; PAGE_SIZE],
    out: &mut [u8; DIR_BYTES + PAGE_SIZE],
) -> Option<usize> {
    let mut write_pos = DIR_BYTES;
    let mut scratch = [0u8; CACHE_LINE_SIZE];

    for line_idx in 0..CACHE_LINES_PER_PAGE {
        let line: &[u8; CACHE_LINE_SIZE] = page
            [line_idx * CACHE_LINE_SIZE..(line_idx + 1) * CACHE_LINE_SIZE]
            .try_into()
            .unwrap();
        let (mode, plen) = encode_line_into(line, &mut scratch);
        if write_pos + plen >= PAGE_SIZE {
            return None;
        }
        write_dir_entry(out, line_idx, mode, write_pos - DIR_BYTES);
        if plen > 0 {
            out[write_pos..write_pos + plen].copy_from_slice(&scratch[..plen]);
            write_pos += plen;
        }
    }

    if write_pos >= PAGE_SIZE {
        None
    } else {
        Some(write_pos)
    }
}

#[inline]
fn decode_ext_line_into(data: &[u8], offset: usize, out: &mut [u8; CACHE_LINE_SIZE]) {
    let sub_tag = data[offset];
    match sub_tag {
        SUB_ZM8_DELTA2 => {
            let nz = data[offset + 1];
            let base = u64::from_le_bytes(data[offset + 4..offset + 12].try_into().unwrap());
            let deltas = &data[offset + 12..offset + 28];
            for k in 0..8 {
                let val = if (nz & (1u8 << k)) == 0 {
                    0u64
                } else {
                    let d = i16::from_le_bytes([deltas[k * 2], deltas[k * 2 + 1]]) as i64 as u64;
                    base.wrapping_add(d)
                };
                out[k * 8..(k + 1) * 8].copy_from_slice(&val.to_le_bytes());
            }
        }
        SUB_ZM16_BASE4_DELTA2 => {
            let nz16 = u16::from_le_bytes([data[offset + 2], data[offset + 3]]);
            let base32 = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());
            let deltas = &data[offset + 8..offset + 40];
            for j in 0..16 {
                let val = if (nz16 & (1u16 << j)) == 0 {
                    0u32
                } else {
                    let d = i16::from_le_bytes([deltas[j * 2], deltas[j * 2 + 1]]) as i32 as u32;
                    base32.wrapping_add(d)
                };
                out[j * 4..(j + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        SUB_F16_EXP2B => {
            let base_mag_hi = data[offset + 1];
            let signs32 = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());
            let crumbs = &data[offset + 8..offset + 16];
            let lo_bytes = &data[offset + 16..offset + 48];
            for word_idx in 0..8 {
                let cb = crumbs[word_idx];
                for sub in 0..4 {
                    let m = word_idx * 4 + sub;
                    let code = (cb >> (sub * 2)) & 0x3;
                    let mh = if code == 0 {
                        0u16
                    } else {
                        (base_mag_hi.wrapping_add(code - 1) & 0x7F) as u16
                    };
                    let sign = (((signs32 >> m) & 1) as u16) << 15;
                    let val16 = sign | (mh << 8) | (lo_bytes[m] as u16);
                    let vb = val16.to_le_bytes();
                    out[m * 2] = vb[0];
                    out[m * 2 + 1] = vb[1];
                }
            }
        }
        SUB_F16_EXP4B => {
            let base_mag_hi = data[offset + 1];
            let signs32 = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());
            let nibs = &data[offset + 8..offset + 24];
            let lo_bytes = &data[offset + 24..offset + 56];
            for byte_idx in 0..16 {
                let nb = nibs[byte_idx];
                let codes = [nb & 0x0F, nb >> 4];
                for sub in 0..2 {
                    let m = byte_idx * 2 + sub;
                    let code = codes[sub];
                    let mh = if code == 0 {
                        0u16
                    } else {
                        (base_mag_hi.wrapping_add(code - 1) & 0x7F) as u16
                    };
                    let sign = (((signs32 >> m) & 1) as u16) << 15;
                    let val16 = sign | (mh << 8) | (lo_bytes[m] as u16);
                    let vb = val16.to_le_bytes();
                    out[m * 2] = vb[0];
                    out[m * 2 + 1] = vb[1];
                }
            }
        }
        SUB_U32_CONST_HI16 => {
            let hi_b0 = data[offset + 2];
            let hi_b1 = data[offset + 3];
            let lows = &data[offset + 4..offset + 36];
            for j in 0..16 {
                out[j * 4] = lows[j * 2];
                out[j * 4 + 1] = lows[j * 2 + 1];
                out[j * 4 + 2] = hi_b0;
                out[j * 4 + 3] = hi_b1;
            }
        }
        SUB_U32_CONST_LO16 => {
            let lo_b0 = data[offset + 2];
            let lo_b1 = data[offset + 3];
            let highs = &data[offset + 4..offset + 36];
            for j in 0..16 {
                out[j * 4] = lo_b0;
                out[j * 4 + 1] = lo_b1;
                out[j * 4 + 2] = highs[j * 2];
                out[j * 4 + 3] = highs[j * 2 + 1];
            }
        }
        _ => panic!("corrupt BdiLineMode::FloatExpSplit sub-mode tag {sub_tag}"),
    }
}

#[inline]
fn read_ext_u64(data: &[u8], offset: usize, word_idx: usize) -> u64 {
    let sub_tag = data[offset];
    match sub_tag {
        SUB_ZM8_DELTA2 => {
            let nz = data[offset + 1];
            if (nz & (1u8 << word_idx)) == 0 {
                0
            } else {
                let base = u64::from_le_bytes(data[offset + 4..offset + 12].try_into().unwrap());
                let d_off = offset + 12 + word_idx * 2;
                let d = i16::from_le_bytes([data[d_off], data[d_off + 1]]) as i64 as u64;
                base.wrapping_add(d)
            }
        }
        SUB_ZM16_BASE4_DELTA2 => {
            let nz16 = u16::from_le_bytes([data[offset + 2], data[offset + 3]]);
            let base32 = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());
            let j0 = word_idx * 2;
            let j1 = j0 + 1;
            let lo = if (nz16 & (1u16 << j0)) == 0 {
                0u32
            } else {
                let off0 = offset + 8 + j0 * 2;
                let d0 = i16::from_le_bytes([data[off0], data[off0 + 1]]) as i32 as u32;
                base32.wrapping_add(d0)
            };
            let hi = if (nz16 & (1u16 << j1)) == 0 {
                0u32
            } else {
                let off1 = offset + 8 + j1 * 2;
                let d1 = i16::from_le_bytes([data[off1], data[off1 + 1]]) as i32 as u32;
                base32.wrapping_add(d1)
            };
            (lo as u64) | ((hi as u64) << 32)
        }
        SUB_F16_EXP2B => {
            let base_mag_hi = data[offset + 1];
            let signs32 = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());
            let cb = data[offset + 8 + word_idx];
            let lo_base = offset + 16 + word_idx * 4;
            let mut acc = 0u64;
            for sub in 0..4 {
                let m = word_idx * 4 + sub;
                let code = (cb >> (sub * 2)) & 0x3;
                let mh = if code == 0 {
                    0u16
                } else {
                    (base_mag_hi.wrapping_add(code - 1) & 0x7F) as u16
                };
                let sign = (((signs32 >> m) & 1) as u16) << 15;
                let val16 = (sign | (mh << 8) | (data[lo_base + sub] as u16)) as u64;
                acc |= val16 << (sub * 16);
            }
            acc
        }
        SUB_F16_EXP4B => {
            let base_mag_hi = data[offset + 1];
            let signs32 = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());
            let nib_off = offset + 8 + word_idx * 2;
            let nib16 = u16::from_le_bytes([data[nib_off], data[nib_off + 1]]);
            let lo_base = offset + 24 + word_idx * 4;
            let mut acc = 0u64;
            for sub in 0..4 {
                let m = word_idx * 4 + sub;
                let code = ((nib16 >> (sub * 4)) & 0x0F) as u8;
                let mh = if code == 0 {
                    0u16
                } else {
                    (base_mag_hi.wrapping_add(code - 1) & 0x7F) as u16
                };
                let sign = (((signs32 >> m) & 1) as u16) << 15;
                let val16 = (sign | (mh << 8) | (data[lo_base + sub] as u16)) as u64;
                acc |= val16 << (sub * 16);
            }
            acc
        }
        SUB_U32_CONST_HI16 => {
            let const_hi = u16::from_le_bytes([data[offset + 2], data[offset + 3]]) as u32;
            let v_off = offset + 4 + word_idx * 4;
            let lo0 = u16::from_le_bytes([data[v_off], data[v_off + 1]]) as u32;
            let lo1 = u16::from_le_bytes([data[v_off + 2], data[v_off + 3]]) as u32;
            let u0 = (const_hi << 16) | lo0;
            let u1 = (const_hi << 16) | lo1;
            (u0 as u64) | ((u1 as u64) << 32)
        }
        SUB_U32_CONST_LO16 => {
            let const_lo = u16::from_le_bytes([data[offset + 2], data[offset + 3]]) as u32;
            let v_off = offset + 4 + word_idx * 4;
            let hi0 = u16::from_le_bytes([data[v_off], data[v_off + 1]]) as u32;
            let hi1 = u16::from_le_bytes([data[v_off + 2], data[v_off + 3]]) as u32;
            let u0 = (hi0 << 16) | const_lo;
            let u1 = (hi1 << 16) | const_lo;
            (u0 as u64) | ((u1 as u64) << 32)
        }
        _ => panic!("corrupt BdiLineMode::FloatExpSplit sub-mode tag {sub_tag}"),
    }
}

/// Decodes a single 64-byte BDI cache line from `data` at `(mode_tag, payload_off)`,
/// delegating modes `1..=5` to `hyperram_simd::bdi_decode_line` (AVX2).
#[inline]
pub fn decode_line_from_slice(
    data: &[u8],
    mode_tag: u8,
    payload_off: usize,
) -> [u8; CACHE_LINE_SIZE] {
    let mode = BdiLineMode::from_tag((mode_tag & 0x7) as u16);
    let mut out = [0u8; CACHE_LINE_SIZE];
    match mode {
        BdiLineMode::Zero => {}
        BdiLineMode::RepeatU64 => {
            bdi_decode_line(
                BdiSimdMode::RepeatU64,
                &data[payload_off..payload_off + 8],
                &mut out,
            );
        }
        BdiLineMode::Base8Delta1 => {
            bdi_decode_line(
                BdiSimdMode::Base8Delta1,
                &data[payload_off..payload_off + 16],
                &mut out,
            );
        }
        BdiLineMode::Base4Delta1 => {
            bdi_decode_line(
                BdiSimdMode::Base4Delta1,
                &data[payload_off..payload_off + 20],
                &mut out,
            );
        }
        BdiLineMode::Base8Delta2 => {
            bdi_decode_line(
                BdiSimdMode::Base8Delta2,
                &data[payload_off..payload_off + 24],
                &mut out,
            );
        }
        BdiLineMode::Raw64 => {
            out.copy_from_slice(&data[payload_off..payload_off + CACHE_LINE_SIZE]);
        }
        BdiLineMode::ZeroMask8Delta1 => {
            let base =
                u64::from_le_bytes(data[payload_off..payload_off + 8].try_into().unwrap());
            let slots = &data[payload_off + 8..payload_off + 16];
            for k in 0..8 {
                let raw_d = slots[k];
                let val = if raw_d == ZM8_DELTA1_ZERO_SENTINEL {
                    0u64
                } else {
                    base.wrapping_add((raw_d as i8) as i64 as u64)
                };
                out[k * 8..(k + 1) * 8].copy_from_slice(&val.to_le_bytes());
            }
        }
        BdiLineMode::FloatExpSplit => {
            decode_ext_line_into(data, payload_off, &mut out);
        }
    }
    out
}

/// O(1) popcnt-free single-word extraction of `u64` lane `word_idx` (`0..8`) from `data`
/// at `(mode_tag, payload_off)` without decoding neighboring words.
#[inline]
pub fn read_line_u64_from_slice(
    data: &[u8],
    mode_tag: u8,
    payload_off: usize,
    word_idx: usize,
) -> u64 {
    debug_assert!(word_idx < 8);
    match BdiLineMode::from_tag((mode_tag & 0x7) as u16) {
        BdiLineMode::Zero => 0,
        BdiLineMode::RepeatU64 => {
            u64::from_le_bytes(data[payload_off..payload_off + 8].try_into().unwrap())
        }
        BdiLineMode::Base8Delta1 => {
            let base =
                u64::from_le_bytes(data[payload_off..payload_off + 8].try_into().unwrap());
            let d = (data[payload_off + 8 + word_idx] as i8) as i64 as u64;
            base.wrapping_add(d)
        }
        BdiLineMode::Base4Delta1 => {
            let base =
                u32::from_le_bytes(data[payload_off..payload_off + 4].try_into().unwrap());
            let u32_idx = word_idx * 2;
            let d_lo = (data[payload_off + 4 + u32_idx] as i8) as i32 as u32;
            let d_hi = (data[payload_off + 4 + u32_idx + 1] as i8) as i32 as u32;
            let lo = base.wrapping_add(d_lo) as u64;
            let hi = base.wrapping_add(d_hi) as u64;
            lo | (hi << 32)
        }
        BdiLineMode::Base8Delta2 => {
            let base =
                u64::from_le_bytes(data[payload_off..payload_off + 8].try_into().unwrap());
            let d_off = payload_off + 8 + word_idx * 2;
            let d = i16::from_le_bytes([data[d_off], data[d_off + 1]]) as i64 as u64;
            base.wrapping_add(d)
        }
        BdiLineMode::Raw64 => {
            let s = payload_off + word_idx * 8;
            u64::from_le_bytes(data[s..s + 8].try_into().unwrap())
        }
        BdiLineMode::ZeroMask8Delta1 => {
            let raw_d = data[payload_off + 8 + word_idx];
            if raw_d == ZM8_DELTA1_ZERO_SENTINEL {
                0
            } else {
                let base =
                    u64::from_le_bytes(data[payload_off..payload_off + 8].try_into().unwrap());
                base.wrapping_add((raw_d as i8) as i64 as u64)
            }
        }
        BdiLineMode::FloatExpSplit => read_ext_u64(data, payload_off, word_idx),
    }
}

/// Compressed 4 KB page supporting O(1) random cache-line and `u64` reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BdiPage {
    /// Bytes `[0..128]`: 64 x `u16` LE directory entries (`bits 0..3 = mode`, `bits 3..16 = payload_offset / 4`).
    /// Bytes `[128..]`: packed 4-byte-aligned cache-line payloads.
    data: Box<[u8]>,
}

impl BdiPage {
    /// Encodes a 4,096-byte page into the smallest lossless BDI v2 form per 64-byte cache line.
    /// Returns `None` if the total compressed representation (directory + payloads) is `>= 4096` bytes.
    pub fn encode(page: &[u8; PAGE_SIZE]) -> Option<Self> {
        let mut buf = [0u8; DIR_BYTES + PAGE_SIZE];
        let written = encode_page_into(page, &mut buf)?;
        Some(Self {
            data: buf[..written].into(),
        })
    }

    /// Total in-RAM size of the compressed buffer (128-byte O(1) directory + packed payloads).
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.data.len()
    }

    /// O(1) directory lookup returning `(mode, absolute_payload_byte_offset)` for `line_idx`.
    #[inline]
    fn lookup_line(&self, line_idx: usize) -> (BdiLineMode, usize) {
        assert!(
            line_idx < CACHE_LINES_PER_PAGE,
            "cache line index {line_idx} out of bounds (max 63)"
        );
        let entry = u16::from_le_bytes([self.data[line_idx * 2], self.data[line_idx * 2 + 1]]);
        let mode = BdiLineMode::from_tag(entry & 0x7);
        let offset = DIR_BYTES + (((entry >> 3) as usize) << 2);
        assert!(
            offset <= self.data.len(),
            "corrupt BDI directory offset {offset} out of bounds (len {})",
            self.data.len()
        );
        (mode, offset)
    }

    /// Returns the `BdiLineMode` selected for `line_idx` (`0..64`) in O(1).
    #[inline]
    pub fn line_mode(&self, line_idx: usize) -> BdiLineMode {
        self.lookup_line(line_idx).0
    }

    /// Decodes ONLY the single requested 64-byte cache line in O(1).
    #[inline]
    pub fn decode_cache_line(&self, line_idx: usize) -> [u8; CACHE_LINE_SIZE] {
        let (mode, offset) = self.lookup_line(line_idx);
        decode_line_from_slice(&self.data, mode as u8, offset)
    }

    /// Reads a little-endian `u64` at `byte_offset` (`byte_offset + 8 <= 4096`) in O(1),
    /// touching ONLY the target cache line (or the 2 straddled lines if unaligned across a 64B boundary).
    #[inline]
    pub fn read_u64(&self, byte_offset: usize) -> u64 {
        assert!(
            byte_offset + 8 <= PAGE_SIZE,
            "u64 byte_offset {byte_offset} out of bounds"
        );
        let line_idx = byte_offset >> 6;
        let in_line = byte_offset & 63;

        // Fast direct word extraction when 8-byte aligned inside the target cache line.
        if (in_line & 7) == 0 {
            let word_idx = in_line >> 3;
            let (mode, offset) = self.lookup_line(line_idx);
            return read_line_u64_from_slice(&self.data, mode as u8, offset, word_idx);
        }

        // Unaligned within a single 64-byte cache line: decode ONLY target cache line.
        if in_line <= CACHE_LINE_SIZE - 8 {
            let line = self.decode_cache_line(line_idx);
            return u64::from_le_bytes(line[in_line..in_line + 8].try_into().unwrap());
        }

        // Unaligned across a 64-byte cache line boundary: decode ONLY the two straddled lines.
        let line_a = self.decode_cache_line(line_idx);
        let line_b = self.decode_cache_line(line_idx + 1);
        let first_len = CACHE_LINE_SIZE - in_line;
        let mut bytes = [0u8; 8];
        bytes[..first_len].copy_from_slice(&line_a[in_line..]);
        bytes[first_len..].copy_from_slice(&line_b[..8 - first_len]);
        u64::from_le_bytes(bytes)
    }

    /// Reconstructs the full 4,096-byte page from its 64 encoded cache lines.
    pub fn decode_full(&self) -> [u8; PAGE_SIZE] {
        let mut out = [0u8; PAGE_SIZE];
        for line_idx in 0..CACHE_LINES_PER_PAGE {
            let decoded = self.decode_cache_line(line_idx);
            out[line_idx * CACHE_LINE_SIZE..(line_idx + 1) * CACHE_LINE_SIZE]
                .copy_from_slice(&decoded);
        }
        out
    }

    /// Exact 4,096-byte comparison with early exit on the first mismatching 64-byte cache line.
    pub(crate) fn equals_raw_page(&self, raw: &[u8; PAGE_SIZE]) -> bool {
        for line_idx in 0..CACHE_LINES_PER_PAGE {
            let decoded = self.decode_cache_line(line_idx);
            if decoded != raw[line_idx * CACHE_LINE_SIZE..(line_idx + 1) * CACHE_LINE_SIZE] {
                return false;
            }
        }
        true
    }

    /// Test-only helper that poisons directory entries (using an out-of-bounds `word_offset = 0x1FFF`
    /// canary so all 8 tags `0..=7` remain valid modes!) and payload bytes of all 63 cache lines other
    /// than `keep_line`, proving `decode_cache_line` and `read_u64` never touch any other line.
    #[cfg(test)]
    pub(crate) fn poison_all_lines_except(&mut self, keep_line: usize) {
        let (keep_mode, keep_offset) = self.lookup_line(keep_line);
        let keep_len = match keep_mode {
            BdiLineMode::Zero => 0,
            BdiLineMode::RepeatU64 => 8,
            BdiLineMode::Base8Delta1 | BdiLineMode::ZeroMask8Delta1 => 16,
            BdiLineMode::Base4Delta1 => 20,
            BdiLineMode::Base8Delta2 => 24,
            BdiLineMode::Raw64 => 64,
            BdiLineMode::FloatExpSplit => ext_submode_payload_len(self.data[keep_offset]),
        };

        for idx in 0..CACHE_LINES_PER_PAGE {
            if idx != keep_line {
                // Out-of-bounds word_offset `0x1FFF` (`offset = 128 + 32764 = 32892 >> 4096`)
                // deterministically panics in `lookup_line` if any other line is ever accessed!
                let canary = ((0x1FFFu16) << 3) | (BdiLineMode::Raw64 as u16);
                let cb = canary.to_le_bytes();
                self.data[idx * 2] = cb[0];
                self.data[idx * 2 + 1] = cb[1];
            }
        }
        for pos in DIR_BYTES..self.data.len() {
            if pos < keep_offset || pos >= keep_offset + keep_len {
                self.data[pos] = 0xAA;
            }
        }
    }
}
