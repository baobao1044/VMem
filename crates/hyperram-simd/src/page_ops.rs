// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Layer 1C: AVX2 4096-Byte Page Primitives (`is_zero_page`, `pages_equal`, `fast_page_hash64`).
//!
//! All three primitives dispatch at runtime via `std::is_x86_feature_detected!("avx2")` and have
//! 100% bit-identical scalar fallbacks (including `fast_page_hash64`).

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const PAGE_BYTES: usize = 4096;

/// 16 distinct odd 64-bit fractional-prime seeds for the 16-lane (4 x `__m256i`) parallel stripe hash.
const HASH_SEEDS: [u64; 16] = [
    0x9E37_79B9_7F4A_7C15,
    0xC2B2_AE3D_27D4_EB4F,
    0x1656_67B1_9E37_79F9,
    0x85EB_CA77_C2B2_AE63,
    0x27D4_EB2F_1656_67C5,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
    0xD6E8_FEB8_6659_FD93,
    0xA076_1D64_78BD_642F,
    0xE703_7ED1_A0B4_28DB,
    0x8EBC_6AF0_9C88_C6E3,
    0x5899_65CC_7537_4CC3,
    0x1D8E_4E27_C47D_124F,
    0xEB44_ACC5_8B51_6157,
    0xF135_7AEA_2E62_A9C5,
    0x4F1B_BCDC_BF5A_3971,
];

const PRIME_HI_XOR: u64 = 0x85EB_CA6B;

/// Checks if a 4096-byte page consists entirely of `0x00` bytes using 256-byte AVX2 early-exit scans.
pub fn is_zero_page(page: &[u8; PAGE_BYTES]) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if crate::simd_avx2_enabled() {
            // SAFETY: AVX2 detected at runtime.
            return unsafe { is_zero_page_avx2(page) };
        }
        if crate::simd_sse2_enabled() {
            // SAFETY: SSE2 baseline on x86_64 / runtime-verified on x86.
            return unsafe { is_zero_page_sse2(page) };
        }
    }
    is_zero_page_scalar(page)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn is_zero_page_sse2(page: &[u8; PAGE_BYTES]) -> bool {
    let ptr = page.as_ptr() as *const __m128i;
    let zero = _mm_setzero_si128();
    // 64 cache lines * 64 bytes (4 x __m128i) = 4096 bytes
    for line in 0..64 {
        let p = ptr.add(line * 4);
        let o0 = _mm_or_si128(_mm_loadu_si128(p), _mm_loadu_si128(p.add(1)));
        let o1 = _mm_or_si128(_mm_loadu_si128(p.add(2)), _mm_loadu_si128(p.add(3)));
        let acc = _mm_or_si128(o0, o1);
        if _mm_movemask_epi8(_mm_cmpeq_epi8(acc, zero)) != 0xFFFF {
            return false;
        }
    }
    true
}

pub(crate) fn is_zero_page_scalar(page: &[u8; PAGE_BYTES]) -> bool {
    for chunk in page.as_chunks::<64>().0 {
        let mut acc = 0u64;
        for &w in chunk.as_chunks::<8>().0 {
            acc |= u64::from_le_bytes(w);
        }
        if acc != 0 {
            return false;
        }
    }
    true
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn is_zero_page_avx2(page: &[u8; PAGE_BYTES]) -> bool {
    let ptr = page.as_ptr() as *const __m256i;
    // 16 chunks * 256 bytes (8 x __m256i) = 4096 bytes, early-exiting on first non-zero 256B block
    for chunk in 0..16 {
        let p = ptr.add(chunk * 8);
        let o0 = _mm256_or_si256(_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)));
        let o1 = _mm256_or_si256(_mm256_loadu_si256(p.add(2)), _mm256_loadu_si256(p.add(3)));
        let o2 = _mm256_or_si256(_mm256_loadu_si256(p.add(4)), _mm256_loadu_si256(p.add(5)));
        let o3 = _mm256_or_si256(_mm256_loadu_si256(p.add(6)), _mm256_loadu_si256(p.add(7)));
        let acc = _mm256_or_si256(_mm256_or_si256(o0, o1), _mm256_or_si256(o2, o3));
        if _mm256_testz_si256(acc, acc) == 0 {
            return false;
        }
    }
    true
}

/// Checks exact byte-for-byte equality of two 4096-byte pages using 128-byte AVX2 early-exit scans.
pub fn pages_equal(a: &[u8; PAGE_BYTES], b: &[u8; PAGE_BYTES]) -> bool {
    if std::ptr::eq(a, b) {
        return true;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if crate::simd_avx2_enabled() {
            // SAFETY: AVX2 detected at runtime.
            return unsafe { pages_equal_avx2(a, b) };
        }
        if crate::simd_sse2_enabled() {
            // SAFETY: SSE2 baseline on x86_64 / runtime-verified on x86.
            return unsafe { pages_equal_sse2(a, b) };
        }
    }
    pages_equal_scalar(a, b)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn pages_equal_sse2(a: &[u8; PAGE_BYTES], b: &[u8; PAGE_BYTES]) -> bool {
    let pa = a.as_ptr() as *const __m128i;
    let pb = b.as_ptr() as *const __m128i;
    let zero = _mm_setzero_si128();
    for line in 0..64 {
        let off = line * 4;
        let x0 = _mm_xor_si128(_mm_loadu_si128(pa.add(off)), _mm_loadu_si128(pb.add(off)));
        let x1 = _mm_xor_si128(
            _mm_loadu_si128(pa.add(off + 1)),
            _mm_loadu_si128(pb.add(off + 1)),
        );
        let x2 = _mm_xor_si128(
            _mm_loadu_si128(pa.add(off + 2)),
            _mm_loadu_si128(pb.add(off + 2)),
        );
        let x3 = _mm_xor_si128(
            _mm_loadu_si128(pa.add(off + 3)),
            _mm_loadu_si128(pb.add(off + 3)),
        );
        let d = _mm_or_si128(_mm_or_si128(x0, x1), _mm_or_si128(x2, x3));
        if _mm_movemask_epi8(_mm_cmpeq_epi8(d, zero)) != 0xFFFF {
            return false;
        }
    }
    true
}

pub(crate) fn pages_equal_scalar(a: &[u8; PAGE_BYTES], b: &[u8; PAGE_BYTES]) -> bool {
    for (ca, cb) in a.as_chunks::<64>().0.iter().zip(b.as_chunks::<64>().0) {
        let mut diff = 0u64;
        for (&wa, &wb) in ca.as_chunks::<8>().0.iter().zip(cb.as_chunks::<8>().0) {
            diff |= u64::from_le_bytes(wa) ^ u64::from_le_bytes(wb);
        }
        if diff != 0 {
            return false;
        }
    }
    true
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pages_equal_avx2(a: &[u8; PAGE_BYTES], b: &[u8; PAGE_BYTES]) -> bool {
    let pa = a.as_ptr() as *const __m256i;
    let pb = b.as_ptr() as *const __m256i;
    // 32 chunks * 128 bytes (4 x __m256i) = 4096 bytes
    for chunk in 0..32 {
        let off = chunk * 4;
        let x0 = _mm256_xor_si256(_mm256_loadu_si256(pa.add(off)), _mm256_loadu_si256(pb.add(off)));
        let x1 = _mm256_xor_si256(
            _mm256_loadu_si256(pa.add(off + 1)),
            _mm256_loadu_si256(pb.add(off + 1)),
        );
        let x2 = _mm256_xor_si256(
            _mm256_loadu_si256(pa.add(off + 2)),
            _mm256_loadu_si256(pb.add(off + 2)),
        );
        let x3 = _mm256_xor_si256(
            _mm256_loadu_si256(pa.add(off + 3)),
            _mm256_loadu_si256(pb.add(off + 3)),
        );
        let d = _mm256_or_si256(_mm256_or_si256(x0, x1), _mm256_or_si256(x2, x3));
        if _mm256_testz_si256(d, d) == 0 {
            return false;
        }
    }
    true
}

/// High-throughput 64-bit SIMD page hash (16-lane parallel 64-bit stripe hash + SplitMix64 avalanche).
/// Produces 100% bit-identical `u64` digests on both AVX2 and scalar execution paths.
pub fn fast_page_hash64(page: &[u8; PAGE_BYTES]) -> u64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if crate::simd_avx2_enabled() {
            // SAFETY: AVX2 detected at runtime.
            return unsafe { fast_page_hash64_avx2(page) };
        }
    }
    fast_page_hash64_scalar(page)
}

pub(crate) fn fast_page_hash64_scalar(page: &[u8; PAGE_BYTES]) -> u64 {
    let mut acc = HASH_SEEDS;

    for chunk in page.as_chunks::<128>().0 {
        for (acc_lane, &w) in acc.iter_mut().zip(chunk.as_chunks::<8>().0) {
            let v = u64::from_le_bytes(w);
            let s = acc_lane.wrapping_add(v);
            let hi_x = (s >> 32) ^ PRIME_HI_XOR;
            let prod = ((s as u32) as u64).wrapping_mul((hi_x as u32) as u64);
            *acc_lane = acc_lane.rotate_left(13).wrapping_add(prod) ^ s;
        }
    }

    finalize_lanes_16(&acc)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn fast_page_hash64_avx2(page: &[u8; PAGE_BYTES]) -> u64 {
    let seed_ptr = HASH_SEEDS.as_ptr() as *const __m256i;
    let mut acc0 = _mm256_loadu_si256(seed_ptr);
    let mut acc1 = _mm256_loadu_si256(seed_ptr.add(1));
    let mut acc2 = _mm256_loadu_si256(seed_ptr.add(2));
    let mut acc3 = _mm256_loadu_si256(seed_ptr.add(3));

    let vprime = _mm256_set1_epi64x(PRIME_HI_XOR as i64);
    let ptr = page.as_ptr() as *const __m256i;

    for chunk in 0..32 {
        let p = ptr.add(chunk * 4);
        let v0 = _mm256_loadu_si256(p);
        let v1 = _mm256_loadu_si256(p.add(1));
        let v2 = _mm256_loadu_si256(p.add(2));
        let v3 = _mm256_loadu_si256(p.add(3));

        let s0 = _mm256_add_epi64(acc0, v0);
        let prod0 = _mm256_mul_epu32(s0, _mm256_xor_si256(_mm256_srli_epi64(s0, 32), vprime));
        let rot0 = _mm256_or_si256(_mm256_slli_epi64(acc0, 13), _mm256_srli_epi64(acc0, 51));
        acc0 = _mm256_xor_si256(_mm256_add_epi64(rot0, prod0), s0);

        let s1 = _mm256_add_epi64(acc1, v1);
        let prod1 = _mm256_mul_epu32(s1, _mm256_xor_si256(_mm256_srli_epi64(s1, 32), vprime));
        let rot1 = _mm256_or_si256(_mm256_slli_epi64(acc1, 13), _mm256_srli_epi64(acc1, 51));
        acc1 = _mm256_xor_si256(_mm256_add_epi64(rot1, prod1), s1);

        let s2 = _mm256_add_epi64(acc2, v2);
        let prod2 = _mm256_mul_epu32(s2, _mm256_xor_si256(_mm256_srli_epi64(s2, 32), vprime));
        let rot2 = _mm256_or_si256(_mm256_slli_epi64(acc2, 13), _mm256_srli_epi64(acc2, 51));
        acc2 = _mm256_xor_si256(_mm256_add_epi64(rot2, prod2), s2);

        let s3 = _mm256_add_epi64(acc3, v3);
        let prod3 = _mm256_mul_epu32(s3, _mm256_xor_si256(_mm256_srli_epi64(s3, 32), vprime));
        let rot3 = _mm256_or_si256(_mm256_slli_epi64(acc3, 13), _mm256_srli_epi64(acc3, 51));
        acc3 = _mm256_xor_si256(_mm256_add_epi64(rot3, prod3), s3);
    }

    let mut lanes = [0u64; 16];
    let dst = lanes.as_mut_ptr() as *mut __m256i;
    _mm256_storeu_si256(dst, acc0);
    _mm256_storeu_si256(dst.add(1), acc1);
    _mm256_storeu_si256(dst.add(2), acc2);
    _mm256_storeu_si256(dst.add(3), acc3);

    finalize_lanes_16(&lanes)
}

#[inline(always)]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn finalize_lanes_16(lanes: &[u64; 16]) -> u64 {
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15 ^ (PAGE_BYTES as u64);
    for i in 0..16 {
        let mixed_lane = mix64(lanes[i] ^ HASH_SEEDS[(i + 7) & 15]);
        h = mix64(h.rotate_left(17).wrapping_add(mixed_lane));
    }
    h
}
