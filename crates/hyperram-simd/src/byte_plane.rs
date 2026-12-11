// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Layer 1B: 4096-byte SIMD Byte-Plane Transposition + Zero/Constant-Plane Elision (`BytePlanePage`).
//!
//! Splits a 4 KB page (`1024 x u32` = `&[u8; 4096]`) into four 1024-byte byte-significance planes:
//! - Plane 0: byte 0 (bits `0..8`) of every `u32` word `0..1024`
//! - Plane 1: byte 1 (bits `8..16`) of every `u32` word `0..1024`
//! - Plane 2: byte 2 (bits `16..24`) of every `u32` word `0..1024`
//! - Plane 3: byte 3 (bits `24..32`) of every `u32` word `0..1024`
//!
//! Any plane where all 1024 bytes equal a constant `c` (whether `0x00` or any non-zero byte `c`)
//! is elided to **0 payload bytes** and recorded in the compact 5-byte header (`const_mask: u8` +
//! `const_vals: [u8; 4]`). Supports full-page AVX2 reconstruction and O(1) single-word `read_u32`
//! without full-page decode.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const PAGE_BYTES: usize = 4096;
pub const PAGE_WORDS_U32: usize = 1024;
pub const PLANE_BYTES: usize = 1024;

/// Compressed 4 KB page using SIMD Byte-Plane Transposition and Constant-Plane Elision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BytePlanePage {
    /// Bit `p` (`0..4`) is `1` iff plane `p` is constant across all 1024 bytes.
    const_mask: u8,
    /// Constant value for plane `p` when bit `p` of `const_mask` is `1`.
    const_vals: [u8; 4],
    /// Concatenated 1024-byte payloads ONLY for non-constant planes (`0, 1024, 2048, 3072, or 4096` B).
    payload: Box<[u8]>,
}

impl BytePlanePage {
    /// Compact logical header size (`1` byte `const_mask` + `4` bytes `const_vals`).
    pub const HEADER_BYTES: usize = 5;

    /// Transposes a 4096-byte page into 4 x 1024-byte planes via AVX2 and elides all constant planes.
    pub fn encode(page: &[u8; PAGE_BYTES]) -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime.
                return unsafe { Self::encode_avx2(page) };
            }
        }
        Self::encode_scalar(page)
    }

    /// Alias for [`BytePlanePage::encode`].
    #[inline]
    pub fn from_page(page: &[u8; PAGE_BYTES]) -> Self {
        Self::encode(page)
    }

    /// Reconstructs the original `[u8; 4096]` page via AVX2 byte-plane interleaving.
    #[inline]
    pub fn decode(&self) -> [u8; PAGE_BYTES] {
        let mut out = [0u8; PAGE_BYTES];
        self.decode_into(&mut out);
        out
    }

    /// Alias for [`BytePlanePage::decode`].
    #[inline]
    pub fn to_page(&self) -> [u8; PAGE_BYTES] {
        self.decode()
    }

    /// Reconstructs the original 4096-byte page directly into `out` via AVX2 without intermediate heap allocation.
    pub fn decode_into(&self, out: &mut [u8; PAGE_BYTES]) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified at runtime.
                unsafe {
                    self.decode_into_avx2(out);
                }
                return;
            }
        }
        self.decode_into_scalar(out);
    }

    /// O(1) random read of little-endian `u32` word `word_idx` (`0..1024`) directly from the 4 planes
    /// without decoding the page.
    #[inline]
    pub fn read_u32(&self, word_idx: usize) -> u32 {
        assert!(
            word_idx < PAGE_WORDS_U32,
            "BytePlanePage::read_u32 word_idx {} out of bounds (must be < 1024)",
            word_idx
        );
        let b0 = self.read_plane_byte(0, word_idx);
        let b1 = self.read_plane_byte(1, word_idx);
        let b2 = self.read_plane_byte(2, word_idx);
        let b3 = self.read_plane_byte(3, word_idx);
        u32::from_le_bytes([b0, b1, b2, b3])
    }

    /// Total compressed byte size (`5`-byte header + non-elided plane payload bytes).
    /// Any constant 1024-byte plane contributes **0** plane payload bytes.
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        Self::HEADER_BYTES + self.payload.len()
    }

    /// Raw plane payload bytes stored (`0, 1024, 2048, 3072, or 4096`).
    #[inline]
    pub fn payload_bytes(&self) -> usize {
        self.payload.len()
    }

    /// Number of constant planes elided (`0..=4`).
    #[inline]
    pub fn elided_planes(&self) -> usize {
        (self.const_mask & 0x0F).count_ones() as usize
    }

    /// Returns `true` if plane `plane_idx` (`0..4`) was elided as a constant plane.
    #[inline]
    pub fn is_plane_constant(&self, plane_idx: usize) -> bool {
        assert!(plane_idx < 4, "plane_idx must be < 4");
        (self.const_mask & (1u8 << plane_idx)) != 0
    }

    /// Returns `Some(c)` if plane `plane_idx` (`0..4`) is constant `c`, or `None` if stored raw.
    #[inline]
    pub fn plane_constant(&self, plane_idx: usize) -> Option<u8> {
        if self.is_plane_constant(plane_idx) {
            Some(self.const_vals[plane_idx])
        } else {
            None
        }
    }

    #[inline(always)]
    fn read_plane_byte(&self, p: usize, word_idx: usize) -> u8 {
        let bit = 1u8 << p;
        if (self.const_mask & bit) != 0 {
            self.const_vals[p]
        } else {
            let slot = ((!self.const_mask) & (bit - 1)).count_ones() as usize;
            self.payload[slot * PLANE_BYTES + word_idx]
        }
    }

    // =========================================================================
    // Scalar Fallbacks (bit-identical to AVX2)
    // =========================================================================

    pub(crate) fn encode_scalar(page: &[u8; PAGE_BYTES]) -> Self {
        let mut planes = [[0u8; PLANE_BYTES]; 4];
        let first = [page[0], page[1], page[2], page[3]];
        let mut diff = [0u8; 4];

        for w in 0..PAGE_WORDS_U32 {
            let b0 = page[w * 4];
            let b1 = page[w * 4 + 1];
            let b2 = page[w * 4 + 2];
            let b3 = page[w * 4 + 3];
            planes[0][w] = b0;
            planes[1][w] = b1;
            planes[2][w] = b2;
            planes[3][w] = b3;
            diff[0] |= b0 ^ first[0];
            diff[1] |= b1 ^ first[1];
            diff[2] |= b2 ^ first[2];
            diff[3] |= b3 ^ first[3];
        }

        Self::pack_transposed_planes(&planes, first, [
            diff[0] == 0,
            diff[1] == 0,
            diff[2] == 0,
            diff[3] == 0,
        ])
    }

    pub(crate) fn decode_into_scalar(&self, out: &mut [u8; PAGE_BYTES]) {
        if self.const_mask == 0x0F {
            let pat = self.const_vals;
            for chunk in out.as_chunks_mut::<4>().0 {
                *chunk = pat;
            }
            return;
        }

        let mut p_slices: [Option<&[u8]>; 4] = [None; 4];
        let mut slot = 0usize;
        for (p, p_slice) in p_slices.iter_mut().enumerate() {
            if (self.const_mask & (1u8 << p)) == 0 {
                *p_slice = Some(&self.payload[slot * PLANE_BYTES..(slot + 1) * PLANE_BYTES]);
                slot += 1;
            }
        }

        for w in 0..PAGE_WORDS_U32 {
            out[w * 4] = match p_slices[0] {
                Some(s) => s[w],
                None => self.const_vals[0],
            };
            out[w * 4 + 1] = match p_slices[1] {
                Some(s) => s[w],
                None => self.const_vals[1],
            };
            out[w * 4 + 2] = match p_slices[2] {
                Some(s) => s[w],
                None => self.const_vals[2],
            };
            out[w * 4 + 3] = match p_slices[3] {
                Some(s) => s[w],
                None => self.const_vals[3],
            };
        }
    }

    fn pack_transposed_planes(
        planes: &[[u8; PLANE_BYTES]; 4],
        first: [u8; 4],
        is_const: [bool; 4],
    ) -> Self {
        let mut const_mask = 0u8;
        let mut const_vals = [0u8; 4];
        let mut raw_planes = 0usize;

        for p in 0..4 {
            if is_const[p] {
                const_mask |= 1u8 << p;
                const_vals[p] = first[p];
            } else {
                raw_planes += 1;
            }
        }

        let payload: Box<[u8]> = if raw_planes == 0 {
            Box::new([])
        } else {
            let mut buf = Vec::with_capacity(raw_planes * PLANE_BYTES);
            for p in 0..4 {
                if !is_const[p] {
                    buf.extend_from_slice(&planes[p]);
                }
            }
            buf.into_boxed_slice()
        };

        Self {
            const_mask,
            const_vals,
            payload,
        }
    }

    // =========================================================================
    // AVX2 Single-Pass Byte-Plane Transpose + Constant Detection & Untranspose
    // =========================================================================

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn encode_avx2(page: &[u8; PAGE_BYTES]) -> Self {
        let mut planes = [[0u8; PLANE_BYTES]; 4];
        let first = [page[0], page[1], page[2], page[3]];

        let ref0 = _mm256_set1_epi8(first[0] as i8);
        let ref1 = _mm256_set1_epi8(first[1] as i8);
        let ref2 = _mm256_set1_epi8(first[2] as i8);
        let ref3 = _mm256_set1_epi8(first[3] as i8);

        let mut diff0 = _mm256_setzero_si256();
        let mut diff1 = _mm256_setzero_si256();
        let mut diff2 = _mm256_setzero_si256();
        let mut diff3 = _mm256_setzero_si256();

        // Group bytes by plane within each 128-bit lane
        let shuf = _mm256_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        );
        // Coalesce low/high 128-bit lane dwords so each 64-bit qword holds 8 contiguous plane bytes
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

        let src_ptr = page.as_ptr();
        let p0_ptr = planes[0].as_mut_ptr();
        let p1_ptr = planes[1].as_mut_ptr();
        let p2_ptr = planes[2].as_mut_ptr();
        let p3_ptr = planes[3].as_mut_ptr();

        // 32 iterations * 128 bytes (32 x u32) = 4096 bytes
        for iter in 0..32 {
            let base_in = src_ptr.add(iter * 128) as *const __m256i;
            let v0 = _mm256_loadu_si256(base_in);
            let v1 = _mm256_loadu_si256(base_in.add(1));
            let v2 = _mm256_loadu_si256(base_in.add(2));
            let v3 = _mm256_loadu_si256(base_in.add(3));

            let t0 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v0, shuf), perm);
            let t1 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v1, shuf), perm);
            let t2 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v2, shuf), perm);
            let t3 = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v3, shuf), perm);

            let u01_lo = _mm256_unpacklo_epi64(t0, t1);
            let u01_hi = _mm256_unpackhi_epi64(t0, t1);
            let u23_lo = _mm256_unpacklo_epi64(t2, t3);
            let u23_hi = _mm256_unpackhi_epi64(t2, t3);

            let plane0 = _mm256_permute2x128_si256(u01_lo, u23_lo, 0x20);
            let plane1 = _mm256_permute2x128_si256(u01_hi, u23_hi, 0x20);
            let plane2 = _mm256_permute2x128_si256(u01_lo, u23_lo, 0x31);
            let plane3 = _mm256_permute2x128_si256(u01_hi, u23_hi, 0x31);

            diff0 = _mm256_or_si256(diff0, _mm256_xor_si256(plane0, ref0));
            diff1 = _mm256_or_si256(diff1, _mm256_xor_si256(plane1, ref1));
            diff2 = _mm256_or_si256(diff2, _mm256_xor_si256(plane2, ref2));
            diff3 = _mm256_or_si256(diff3, _mm256_xor_si256(plane3, ref3));

            let out_off = iter * 32;
            _mm256_storeu_si256(p0_ptr.add(out_off) as *mut __m256i, plane0);
            _mm256_storeu_si256(p1_ptr.add(out_off) as *mut __m256i, plane1);
            _mm256_storeu_si256(p2_ptr.add(out_off) as *mut __m256i, plane2);
            _mm256_storeu_si256(p3_ptr.add(out_off) as *mut __m256i, plane3);
        }

        let is_const = [
            _mm256_testz_si256(diff0, diff0) != 0,
            _mm256_testz_si256(diff1, diff1) != 0,
            _mm256_testz_si256(diff2, diff2) != 0,
            _mm256_testz_si256(diff3, diff3) != 0,
        ];

        Self::pack_transposed_planes(&planes, first, is_const)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn decode_into_avx2(&self, out: &mut [u8; PAGE_BYTES]) {
        let dst_ptr = out.as_mut_ptr() as *mut __m256i;

        // Ultra-fast broadcast path if all 4 planes are constant (0 payload DRAM reads!)
        if self.const_mask == 0x0F {
            let word = u32::from_le_bytes(self.const_vals) as i32;
            let vfill = _mm256_set1_epi32(word);
            for iter in 0..32 {
                let d = dst_ptr.add(iter * 4);
                _mm256_storeu_si256(d, vfill);
                _mm256_storeu_si256(d.add(1), vfill);
                _mm256_storeu_si256(d.add(2), vfill);
                _mm256_storeu_si256(d.add(3), vfill);
            }
            return;
        }

        let c0 = _mm256_set1_epi8(self.const_vals[0] as i8);
        let c1 = _mm256_set1_epi8(self.const_vals[1] as i8);
        let c2 = _mm256_set1_epi8(self.const_vals[2] as i8);
        let c3 = _mm256_set1_epi8(self.const_vals[3] as i8);

        let mut p_ptrs: [*const u8; 4] = [std::ptr::null(); 4];
        let mut slot = 0usize;
        for (p, p_ptr) in p_ptrs.iter_mut().enumerate() {
            if (self.const_mask & (1u8 << p)) == 0 {
                *p_ptr = self.payload.as_ptr().add(slot * PLANE_BYTES);
                slot += 1;
            }
        }

        for iter in 0..32 {
            let in_off = iter * 32;
            let plane0 = if p_ptrs[0].is_null() {
                c0
            } else {
                _mm256_loadu_si256(p_ptrs[0].add(in_off) as *const __m256i)
            };
            let plane1 = if p_ptrs[1].is_null() {
                c1
            } else {
                _mm256_loadu_si256(p_ptrs[1].add(in_off) as *const __m256i)
            };
            let plane2 = if p_ptrs[2].is_null() {
                c2
            } else {
                _mm256_loadu_si256(p_ptrs[2].add(in_off) as *const __m256i)
            };
            let plane3 = if p_ptrs[3].is_null() {
                c3
            } else {
                _mm256_loadu_si256(p_ptrs[3].add(in_off) as *const __m256i)
            };

            // 12-instruction mask-free 4-plane byte interleave back into 32 little-endian u32 words!
            let p01_lo = _mm256_unpacklo_epi8(plane0, plane1);
            let p01_hi = _mm256_unpackhi_epi8(plane0, plane1);
            let p23_lo = _mm256_unpacklo_epi8(plane2, plane3);
            let p23_hi = _mm256_unpackhi_epi8(plane2, plane3);

            let w_0_16 = _mm256_unpacklo_epi16(p01_lo, p23_lo);
            let w_4_20 = _mm256_unpackhi_epi16(p01_lo, p23_lo);
            let w_8_24 = _mm256_unpacklo_epi16(p01_hi, p23_hi);
            let w_12_28 = _mm256_unpackhi_epi16(p01_hi, p23_hi);

            let v0 = _mm256_permute2x128_si256(w_0_16, w_4_20, 0x20);
            let v1 = _mm256_permute2x128_si256(w_8_24, w_12_28, 0x20);
            let v2 = _mm256_permute2x128_si256(w_0_16, w_4_20, 0x31);
            let v3 = _mm256_permute2x128_si256(w_8_24, w_12_28, 0x31);

            let d = dst_ptr.add(iter * 4);
            _mm256_storeu_si256(d, v0);
            _mm256_storeu_si256(d.add(1), v1);
            _mm256_storeu_si256(d.add(2), v2);
            _mm256_storeu_si256(d.add(3), v3);
        }
    }
}
