// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Base-Delta-Immediate (BDI) 64-byte cache-line codec with O(1) sub-page random access.
//!
//! Each 4,096-byte page is partitioned into 64 independent 64-byte cache lines.
//! A fixed 128-byte directory (`64 x u16` little-endian entries) precedes the tightly
//! packed cache-line payloads inside a single `Box<[u8]>`, enabling direct O(1) lookup
//! of any single cache line or `u64` word without touching neighboring cache lines.

pub const PAGE_SIZE: usize = 4096;
pub const CACHE_LINE_SIZE: usize = 64;
pub const CACHE_LINES_PER_PAGE: usize = PAGE_SIZE / CACHE_LINE_SIZE;
const DIR_BYTES: usize = CACHE_LINES_PER_PAGE * 2; // 128 bytes

/// Lossless encoding mode chosen for an individual 64-byte cache line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BdiLineMode {
    /// All 64 bytes are zero (0 payload bytes).
    Zero = 0,
    /// 8 identical little-endian `u64` words (8 payload bytes).
    RepeatU64 = 1,
    /// `u64` base + 8 signed `i8` wrapping deltas (16 payload bytes).
    Base8Delta1 = 2,
    /// `u32` base + 16 signed `i8` wrapping deltas (20 payload bytes).
    Base4Delta1 = 3,
    /// `u64` base + 8 signed `i16` wrapping deltas (24 payload bytes).
    Base8Delta2 = 4,
    /// Uncompressed 64-byte cache line (64 payload bytes).
    Raw64 = 5,
}

impl BdiLineMode {
    #[inline]
    fn from_tag(tag: u16) -> Self {
        match tag {
            0 => Self::Zero,
            1 => Self::RepeatU64,
            2 => Self::Base8Delta1,
            3 => Self::Base4Delta1,
            4 => Self::Base8Delta2,
            5 => Self::Raw64,
            _ => unreachable!("corrupt BdiLineMode tag"),
        }
    }
}

/// Compressed 4 KB page supporting O(1) random cache-line and `u64` reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BdiPage {
    /// Bytes `[0..128]`: 64 x `u16` LE directory entries (`bits 0..3 = mode`, `bits 3..16 = payload_offset / 4`).
    /// Bytes `[128..]`: packed 4-byte-aligned cache-line payloads.
    data: Box<[u8]>,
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

impl BdiPage {
    /// Encodes a 4,096-byte page into the smallest lossless BDI form per 64-byte cache line.
    /// Returns `None` if the total compressed representation (directory + payloads) is `>= 4096` bytes.
    pub fn encode(page: &[u8; PAGE_SIZE]) -> Option<Self> {
        let mut buf = [0u8; DIR_BYTES + PAGE_SIZE];
        let mut write_pos = DIR_BYTES;

        for line_idx in 0..CACHE_LINES_PER_PAGE {
            let line = &page[line_idx * CACHE_LINE_SIZE..(line_idx + 1) * CACHE_LINE_SIZE];

            let mut w = [0u64; 8];
            for k in 0..8 {
                let s = k * 8;
                w[k] = u64::from_le_bytes(line[s..s + 8].try_into().unwrap());
            }

            let w0 = w[0];
            let all_eq = (w[1] == w0)
                & (w[2] == w0)
                & (w[3] == w0)
                & (w[4] == w0)
                & (w[5] == w0)
                & (w[6] == w0)
                & (w[7] == w0);

            if all_eq {
                if w0 == 0 {
                    write_dir_entry(&mut buf, line_idx, BdiLineMode::Zero, write_pos - DIR_BYTES);
                    continue;
                } else {
                    if write_pos + 8 >= PAGE_SIZE {
                        return None;
                    }
                    write_dir_entry(
                        &mut buf,
                        line_idx,
                        BdiLineMode::RepeatU64,
                        write_pos - DIR_BYTES,
                    );
                    buf[write_pos..write_pos + 8].copy_from_slice(&w0.to_le_bytes());
                    write_pos += 8;
                    continue;
                }
            }

            // Compute u64 relative differences once for both Base8Delta1 (16 B) and Base8Delta2 (24 B).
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
                if write_pos + 16 >= PAGE_SIZE {
                    return None;
                }
                let shift = if min8 >= -128 && max8 <= 127 {
                    0
                } else {
                    min8 + 128
                };
                let base = w0.wrapping_add(shift as u64);
                write_dir_entry(
                    &mut buf,
                    line_idx,
                    BdiLineMode::Base8Delta1,
                    write_pos - DIR_BYTES,
                );
                buf[write_pos..write_pos + 8].copy_from_slice(&base.to_le_bytes());
                for k in 0..8 {
                    buf[write_pos + 8 + k] = ((rel8[k] - shift) as i8) as u8;
                }
                write_pos += 16;
                continue;
            }

            // Mode 3: Base4Delta1 = 20 B (strictly smaller than Base8Delta2's 24 B!)
            let u0 = w0 as u32;
            let mut rel4 = [0i64; 16];
            let mut min4 = 0i64;
            let mut max4 = 0i64;
            let mut fits_u32_d1 = true;
            for k in 0..8 {
                let lo = w[k] as u32;
                let hi = (w[k] >> 32) as u32;
                let r_lo = (lo.wrapping_sub(u0) as i32) as i64;
                let r_hi = (hi.wrapping_sub(u0) as i32) as i64;
                if !(-255..=255).contains(&r_lo) || !(-255..=255).contains(&r_hi) {
                    fits_u32_d1 = false;
                    break;
                }
                rel4[k * 2] = r_lo;
                rel4[k * 2 + 1] = r_hi;
                if r_lo < min4 {
                    min4 = r_lo;
                }
                if r_lo > max4 {
                    max4 = r_lo;
                }
                if r_hi < min4 {
                    min4 = r_hi;
                }
                if r_hi > max4 {
                    max4 = r_hi;
                }
            }

            if fits_u32_d1 && (max4 - min4) <= 255 {
                if write_pos + 20 >= PAGE_SIZE {
                    return None;
                }
                let shift = if min4 >= -128 && max4 <= 127 {
                    0
                } else {
                    min4 + 128
                };
                let base = u0.wrapping_add(shift as i32 as u32);
                write_dir_entry(
                    &mut buf,
                    line_idx,
                    BdiLineMode::Base4Delta1,
                    write_pos - DIR_BYTES,
                );
                buf[write_pos..write_pos + 4].copy_from_slice(&base.to_le_bytes());
                for k in 0..16 {
                    buf[write_pos + 4 + k] = ((rel4[k] - shift) as i8) as u8;
                }
                write_pos += 20;
                continue;
            }

            // Mode 4: Base8Delta2 = 24 B
            if fits_i16_window && (max8 - min8) <= 65535 {
                if write_pos + 24 >= PAGE_SIZE {
                    return None;
                }
                let shift = if min8 >= -32768 && max8 <= 32767 {
                    0
                } else {
                    min8 + 32768
                };
                let base = w0.wrapping_add(shift as u64);
                write_dir_entry(
                    &mut buf,
                    line_idx,
                    BdiLineMode::Base8Delta2,
                    write_pos - DIR_BYTES,
                );
                buf[write_pos..write_pos + 8].copy_from_slice(&base.to_le_bytes());
                for k in 0..8 {
                    let db = ((rel8[k] - shift) as i16).to_le_bytes();
                    buf[write_pos + 8 + k * 2] = db[0];
                    buf[write_pos + 8 + k * 2 + 1] = db[1];
                }
                write_pos += 24;
                continue;
            }

            // Mode 5: Raw64 = 64 B
            if write_pos + CACHE_LINE_SIZE >= PAGE_SIZE {
                return None;
            }
            write_dir_entry(&mut buf, line_idx, BdiLineMode::Raw64, write_pos - DIR_BYTES);
            buf[write_pos..write_pos + CACHE_LINE_SIZE].copy_from_slice(line);
            write_pos += CACHE_LINE_SIZE;
        }

        if write_pos >= PAGE_SIZE {
            return None;
        }

        Some(Self {
            data: buf[..write_pos].into(),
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
        let mut out = [0u8; CACHE_LINE_SIZE];

        match mode {
            BdiLineMode::Zero => {}
            BdiLineMode::RepeatU64 => {
                let word: [u8; 8] = self.data[offset..offset + 8].try_into().unwrap();
                for k in 0..8 {
                    out[k * 8..(k + 1) * 8].copy_from_slice(&word);
                }
            }
            BdiLineMode::Base8Delta1 => {
                let base = u64::from_le_bytes(self.data[offset..offset + 8].try_into().unwrap());
                let deltas = &self.data[offset + 8..offset + 16];
                for k in 0..8 {
                    let d = (deltas[k] as i8) as i64 as u64;
                    let val = base.wrapping_add(d).to_le_bytes();
                    out[k * 8..(k + 1) * 8].copy_from_slice(&val);
                }
            }
            BdiLineMode::Base4Delta1 => {
                let base = u32::from_le_bytes(self.data[offset..offset + 4].try_into().unwrap());
                let deltas = &self.data[offset + 4..offset + 20];
                for k in 0..16 {
                    let d = (deltas[k] as i8) as i32 as u32;
                    let val = base.wrapping_add(d).to_le_bytes();
                    out[k * 4..(k + 1) * 4].copy_from_slice(&val);
                }
            }
            BdiLineMode::Base8Delta2 => {
                let base = u64::from_le_bytes(self.data[offset..offset + 8].try_into().unwrap());
                let deltas = &self.data[offset + 8..offset + 24];
                for k in 0..8 {
                    let d = i16::from_le_bytes([deltas[k * 2], deltas[k * 2 + 1]]) as i64 as u64;
                    let val = base.wrapping_add(d).to_le_bytes();
                    out[k * 8..(k + 1) * 8].copy_from_slice(&val);
                }
            }
            BdiLineMode::Raw64 => {
                out.copy_from_slice(&self.data[offset..offset + CACHE_LINE_SIZE]);
            }
        }

        out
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
            return match mode {
                BdiLineMode::Zero => 0,
                BdiLineMode::RepeatU64 => {
                    u64::from_le_bytes(self.data[offset..offset + 8].try_into().unwrap())
                }
                BdiLineMode::Base8Delta1 => {
                    let base =
                        u64::from_le_bytes(self.data[offset..offset + 8].try_into().unwrap());
                    let d = (self.data[offset + 8 + word_idx] as i8) as i64 as u64;
                    base.wrapping_add(d)
                }
                BdiLineMode::Base4Delta1 => {
                    let base =
                        u32::from_le_bytes(self.data[offset..offset + 4].try_into().unwrap());
                    let u32_idx = word_idx * 2;
                    let d_lo = (self.data[offset + 4 + u32_idx] as i8) as i32 as u32;
                    let d_hi = (self.data[offset + 4 + u32_idx + 1] as i8) as i32 as u32;
                    let lo = base.wrapping_add(d_lo) as u64;
                    let hi = base.wrapping_add(d_hi) as u64;
                    lo | (hi << 32)
                }
                BdiLineMode::Base8Delta2 => {
                    let base =
                        u64::from_le_bytes(self.data[offset..offset + 8].try_into().unwrap());
                    let d_off = offset + 8 + word_idx * 2;
                    let d = i16::from_le_bytes([self.data[d_off], self.data[d_off + 1]]) as i64
                        as u64;
                    base.wrapping_add(d)
                }
                BdiLineMode::Raw64 => {
                    let s = offset + in_line;
                    u64::from_le_bytes(self.data[s..s + 8].try_into().unwrap())
                }
            };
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

    /// Test-only helper that poisons directory entries (with invalid mode tag `7`) and payload bytes
    /// of all 63 cache lines other than `keep_line`, proving `decode_cache_line` and `read_u64`
    /// never touch any other cache line's metadata or payload.
    #[cfg(test)]
    pub(crate) fn poison_all_lines_except(&mut self, keep_line: usize) {
        let (keep_mode, keep_offset) = self.lookup_line(keep_line);
        let keep_len = match keep_mode {
            BdiLineMode::Zero => 0,
            BdiLineMode::RepeatU64 => 8,
            BdiLineMode::Base8Delta1 => 16,
            BdiLineMode::Base4Delta1 => 20,
            BdiLineMode::Base8Delta2 => 24,
            BdiLineMode::Raw64 => 64,
        };

        for idx in 0..CACHE_LINES_PER_PAGE {
            if idx != keep_line {
                // Mode tag 0b111 (7) panics in `BdiLineMode::from_tag` if ever accessed!
                self.data[idx * 2] = 0xFF;
                self.data[idx * 2 + 1] = 0xFF;
            }
        }
        for pos in DIR_BYTES..self.data.len() {
            if pos < keep_offset || pos >= keep_offset + keep_len {
                self.data[pos] = 0xAA;
            }
        }
    }
}
