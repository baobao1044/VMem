// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Native Narrow-Type AVX2 Baselines: [`NativeU8Column`], [`NativeU16Column`], [`NativeU32Column`].

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

// ============================================================================
// 1. NativeU8Column (`Vec<u8>` + `base_offset: u32`)
// ============================================================================

/// Narrow `u8` column storing `x_i = base_offset + data[i]` (`1.0 B/elem`).
#[derive(Debug, Clone)]
pub struct NativeU8Column {
    data: Vec<u8>,
    base_offset: u32,
}

impl NativeU8Column {
    /// Returns `Some(Self)` if `src` fits within `base_offset + 0..=255`, or `None` if range > 255.
    pub fn try_from_slice(src: &[u32]) -> Option<Self> {
        if src.is_empty() {
            return Some(Self {
                data: Vec::new(),
                base_offset: 0,
            });
        }
        let mut min_v = u32::MAX;
        let mut max_v = 0u32;
        for &v in src {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        if max_v - min_v > 255 {
            return None;
        }
        let data = src.iter().map(|&v| (v - min_v) as u8).collect();
        Some(Self {
            data,
            base_offset: min_v,
        })
    }

    /// Builds a `NativeU8Column` from `src` (panics if `max - min > 255`).
    pub fn from_slice(src: &[u32]) -> Self {
        Self::try_from_slice(src).expect("NativeU8Column::from_slice requires (max - min) <= 255")
    }

    /// Constructs directly from raw `Vec<u8>` deltas and `base_offset`.
    pub fn from_raw(data: Vec<u8>, base_offset: u32) -> Self {
        Self { data, base_offset }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn base_offset(&self) -> u32 {
        self.base_offset
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.data.len() + std::mem::size_of::<u32>()
    }

    #[inline]
    pub fn get(&self, idx: usize) -> u32 {
        self.base_offset + (self.data[idx] as u32)
    }

    pub fn to_vec(&self) -> Vec<u32> {
        self.data
            .iter()
            .map(|&d| self.base_offset + (d as u32))
            .collect()
    }

    pub fn sum_u64(&self) -> u64 {
        if self.data.is_empty() {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.sum_u64_avx2() };
            }
        }
        self.sum_u64_scalar()
    }

    pub fn sum_u64_scalar(&self) -> u64 {
        let delta_sum: u64 = self.data.iter().map(|&x| x as u64).sum();
        (self.data.len() as u64) * (self.base_offset as u64) + delta_sum
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_u64_avx2(&self) -> u64 {
        let zero = _mm256_setzero_si256();
        let mut acc0 = zero;
        let mut acc1 = zero;
        let mut acc2 = zero;
        let mut acc3 = zero;

        let ptr = self.data.as_ptr();
        let n = self.data.len();
        let mut i = 0usize;
        while i + 128 <= n {
            let v0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i);
            let v2 = _mm256_loadu_si256(ptr.add(i + 64) as *const __m256i);
            let v3 = _mm256_loadu_si256(ptr.add(i + 96) as *const __m256i);
            acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(v0, zero));
            acc1 = _mm256_add_epi64(acc1, _mm256_sad_epu8(v1, zero));
            acc2 = _mm256_add_epi64(acc2, _mm256_sad_epu8(v2, zero));
            acc3 = _mm256_add_epi64(acc3, _mm256_sad_epu8(v3, zero));
            i += 128;
        }
        while i + 32 <= n {
            let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            acc0 = _mm256_add_epi64(acc0, _mm256_sad_epu8(v, zero));
            i += 32;
        }
        let mut delta_sum = hsum_u64_avx2(_mm256_add_epi64(
            _mm256_add_epi64(acc0, acc1),
            _mm256_add_epi64(acc2, acc3),
        ));
        while i < n {
            delta_sum += *ptr.add(i) as u64;
            i += 1;
        }
        (n as u64) * (self.base_offset as u64) + delta_sum
    }

    pub fn count_ge(&self, threshold: u32) -> usize {
        if self.data.is_empty() {
            return 0;
        }
        if threshold <= self.base_offset {
            return self.data.len();
        }
        let delta = threshold - self.base_offset;
        if delta > 255 {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.count_ge_u8_avx2(delta as u8) };
            }
        }
        self.count_ge_scalar(threshold)
    }

    pub fn count_ge_scalar(&self, threshold: u32) -> usize {
        if threshold <= self.base_offset {
            return self.data.len();
        }
        let delta = threshold - self.base_offset;
        if delta > 255 {
            return 0;
        }
        let t = delta as u8;
        self.data.iter().filter(|&&x| x >= t).count()
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn count_ge_u8_avx2(&self, t: u8) -> usize {
        let zero = _mm256_setzero_si256();
        let vt = _mm256_set1_epi8(t as i8);
        let ptr = self.data.as_ptr();
        let n = self.data.len();
        let mut total = _mm256_setzero_si256();
        let mut i = 0usize;

        // Accumulate 8 vectors (256 bytes, max lane count 8 <= 255) per vpsadbw!
        while i + 256 <= n {
            let mut bacc = zero;
            for step in 0..8 {
                let v = _mm256_loadu_si256(ptr.add(i + step * 32) as *const __m256i);
                let ge = _mm256_cmpeq_epi8(_mm256_max_epu8(v, vt), v);
                bacc = _mm256_sub_epi8(bacc, ge);
            }
            total = _mm256_add_epi64(total, _mm256_sad_epu8(bacc, zero));
            i += 256;
        }

        let mut count = hsum_u64_avx2(total) as usize;
        while i + 32 <= n {
            let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let ge = _mm256_cmpeq_epi8(_mm256_max_epu8(v, vt), v);
            count += (_mm256_movemask_epi8(ge) as u32).count_ones() as usize;
            i += 32;
        }
        while i < n {
            if *ptr.add(i) >= t {
                count += 1;
            }
            i += 1;
        }
        count
    }
}

// ============================================================================
// 2. NativeU16Column (`Vec<u16>` + `base_offset: u32`)
// ============================================================================

/// Narrow `u16` column storing `x_i = base_offset + data[i]` (`2.0 B/elem`).
#[derive(Debug, Clone)]
pub struct NativeU16Column {
    data: Vec<u16>,
    base_offset: u32,
}

impl NativeU16Column {
    /// Returns `Some(Self)` if `src` fits within `base_offset + 0..=65535`, or `None` if range > 65535.
    pub fn try_from_slice(src: &[u32]) -> Option<Self> {
        if src.is_empty() {
            return Some(Self {
                data: Vec::new(),
                base_offset: 0,
            });
        }
        let mut min_v = u32::MAX;
        let mut max_v = 0u32;
        for &v in src {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        if max_v - min_v > u16::MAX as u32 {
            return None;
        }
        let data = src.iter().map(|&v| (v - min_v) as u16).collect();
        Some(Self {
            data,
            base_offset: min_v,
        })
    }

    pub fn from_slice(src: &[u32]) -> Self {
        Self::try_from_slice(src)
            .expect("NativeU16Column::from_slice requires (max - min) <= 65535")
    }

    pub fn from_raw(data: Vec<u16>, base_offset: u32) -> Self {
        Self { data, base_offset }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn base_offset(&self) -> u32 {
        self.base_offset
    }

    #[inline]
    pub fn as_slice(&self) -> &[u16] {
        &self.data
    }

    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<u16>() + std::mem::size_of::<u32>()
    }

    #[inline]
    pub fn get(&self, idx: usize) -> u32 {
        self.base_offset + (self.data[idx] as u32)
    }

    pub fn to_vec(&self) -> Vec<u32> {
        self.data
            .iter()
            .map(|&d| self.base_offset + (d as u32))
            .collect()
    }

    pub fn sum_u64(&self) -> u64 {
        if self.data.is_empty() {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.sum_u64_avx2() };
            }
        }
        self.sum_u64_scalar()
    }

    pub fn sum_u64_scalar(&self) -> u64 {
        let delta_sum: u64 = self.data.iter().map(|&x| x as u64).sum();
        (self.data.len() as u64) * (self.base_offset as u64) + delta_sum
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_u64_avx2(&self) -> u64 {
        let mask_u16 = _mm256_set1_epi32(0x0000_FFFF);
        let mask_u32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);
        let mut total_u64 = _mm256_setzero_si256();

        let ptr = self.data.as_ptr();
        let n = self.data.len();
        let mut i = 0usize;

        // Flush `u32` accumulators every 16384 elements (1024 vectors; max lane value 1024*2*65535 = 1.34e8 << u32::MAX).
        while i + 64 <= n {
            let chunk_end = (i + 16384).min(n - ((n - i) % 64));
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            while i < chunk_end {
                let v0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                let v1 = _mm256_loadu_si256(ptr.add(i + 16) as *const __m256i);
                let v2 = _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i);
                let v3 = _mm256_loadu_si256(ptr.add(i + 48) as *const __m256i);

                let s0 = _mm256_add_epi32(_mm256_and_si256(v0, mask_u16), _mm256_srli_epi32(v0, 16));
                let s1 = _mm256_add_epi32(_mm256_and_si256(v1, mask_u16), _mm256_srli_epi32(v1, 16));
                let s2 = _mm256_add_epi32(_mm256_and_si256(v2, mask_u16), _mm256_srli_epi32(v2, 16));
                let s3 = _mm256_add_epi32(_mm256_and_si256(v3, mask_u16), _mm256_srli_epi32(v3, 16));

                acc0 = _mm256_add_epi32(acc0, _mm256_add_epi32(s0, s1));
                acc1 = _mm256_add_epi32(acc1, _mm256_add_epi32(s2, s3));
                i += 64;
            }
            let acc = _mm256_add_epi32(acc0, acc1);
            total_u64 = _mm256_add_epi64(total_u64, _mm256_and_si256(acc, mask_u32));
            total_u64 = _mm256_add_epi64(total_u64, _mm256_srli_epi64(acc, 32));
        }

        let mut delta_sum = hsum_u64_avx2(total_u64);
        while i < n {
            delta_sum += *ptr.add(i) as u64;
            i += 1;
        }
        (n as u64) * (self.base_offset as u64) + delta_sum
    }

    pub fn count_ge(&self, threshold: u32) -> usize {
        if self.data.is_empty() {
            return 0;
        }
        if threshold <= self.base_offset {
            return self.data.len();
        }
        let delta = threshold - self.base_offset;
        if delta > u16::MAX as u32 {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.count_ge_u16_avx2(delta as u16) };
            }
        }
        self.count_ge_scalar(threshold)
    }

    pub fn count_ge_scalar(&self, threshold: u32) -> usize {
        if threshold <= self.base_offset {
            return self.data.len();
        }
        let delta = threshold - self.base_offset;
        if delta > u16::MAX as u32 {
            return 0;
        }
        let t = delta as u16;
        self.data.iter().filter(|&&x| x >= t).count()
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn count_ge_u16_avx2(&self, t: u16) -> usize {
        let vt = _mm256_set1_epi16(t as i16);
        let mask_u16 = _mm256_set1_epi32(0x0000_FFFF);
        let mask_u32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);
        let ptr = self.data.as_ptr();
        let n = self.data.len();
        let mut total_u64 = _mm256_setzero_si256();
        let mut i = 0usize;

        // Accumulate up to 1024 vectors (`16384` elements, max lane count 1024 <= 65535) in u16!
        while i + 64 <= n {
            let chunk_end = (i + 16384).min(n - ((n - i) % 64));
            let mut c0 = _mm256_setzero_si256();
            let mut c1 = _mm256_setzero_si256();
            while i < chunk_end {
                let v0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                let v1 = _mm256_loadu_si256(ptr.add(i + 16) as *const __m256i);
                let v2 = _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i);
                let v3 = _mm256_loadu_si256(ptr.add(i + 48) as *const __m256i);

                c0 = _mm256_sub_epi16(c0, _mm256_cmpeq_epi16(_mm256_max_epu16(v0, vt), v0));
                c1 = _mm256_sub_epi16(c1, _mm256_cmpeq_epi16(_mm256_max_epu16(v1, vt), v1));
                c0 = _mm256_sub_epi16(c0, _mm256_cmpeq_epi16(_mm256_max_epu16(v2, vt), v2));
                c1 = _mm256_sub_epi16(c1, _mm256_cmpeq_epi16(_mm256_max_epu16(v3, vt), v3));
                i += 64;
            }
            let c_all = _mm256_add_epi16(c0, c1);
            let s32 = _mm256_add_epi32(
                _mm256_and_si256(c_all, mask_u16),
                _mm256_srli_epi32(c_all, 16),
            );
            total_u64 = _mm256_add_epi64(total_u64, _mm256_and_si256(s32, mask_u32));
            total_u64 = _mm256_add_epi64(total_u64, _mm256_srli_epi64(s32, 32));
        }

        let mut count = hsum_u64_avx2(total_u64) as usize;
        while i < n {
            if *ptr.add(i) >= t {
                count += 1;
            }
            i += 1;
        }
        count
    }
}

// ============================================================================
// 3. NativeU32Column (`Vec<u32>`)
// ============================================================================

/// Full-width `u32` column (`4.0 B/elem`) with 4x-unrolled AVX2 `sum_u64` and `count_ge`.
#[derive(Debug, Clone)]
pub struct NativeU32Column {
    data: Vec<u32>,
}

impl NativeU32Column {
    pub fn from_slice(src: &[u32]) -> Self {
        Self {
            data: src.to_vec(),
        }
    }

    pub fn from_vec(data: Vec<u32>) -> Self {
        Self { data }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        &self.data
    }

    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<u32>()
    }

    #[inline]
    pub fn get(&self, idx: usize) -> u32 {
        self.data[idx]
    }

    pub fn to_vec(&self) -> Vec<u32> {
        self.data.clone()
    }

    pub fn sum_u64(&self) -> u64 {
        if self.data.is_empty() {
            return 0;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.sum_u64_avx2() };
            }
        }
        self.sum_u64_scalar()
    }

    pub fn sum_u64_scalar(&self) -> u64 {
        self.data.iter().map(|&x| x as u64).sum()
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_u64_avx2(&self) -> u64 {
        let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        let ptr = self.data.as_ptr();
        let n = self.data.len();
        let mut i = 0usize;

        while i + 32 <= n {
            let v0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add(i + 8) as *const __m256i);
            let v2 = _mm256_loadu_si256(ptr.add(i + 16) as *const __m256i);
            let v3 = _mm256_loadu_si256(ptr.add(i + 24) as *const __m256i);

            acc0 = _mm256_add_epi64(
                acc0,
                _mm256_add_epi64(_mm256_and_si256(v0, mask_lo32), _mm256_srli_epi64(v0, 32)),
            );
            acc1 = _mm256_add_epi64(
                acc1,
                _mm256_add_epi64(_mm256_and_si256(v1, mask_lo32), _mm256_srli_epi64(v1, 32)),
            );
            acc2 = _mm256_add_epi64(
                acc2,
                _mm256_add_epi64(_mm256_and_si256(v2, mask_lo32), _mm256_srli_epi64(v2, 32)),
            );
            acc3 = _mm256_add_epi64(
                acc3,
                _mm256_add_epi64(_mm256_and_si256(v3, mask_lo32), _mm256_srli_epi64(v3, 32)),
            );
            i += 32;
        }

        let mut total = hsum_u64_avx2(_mm256_add_epi64(
            _mm256_add_epi64(acc0, acc1),
            _mm256_add_epi64(acc2, acc3),
        ));
        while i < n {
            total += *ptr.add(i) as u64;
            i += 1;
        }
        total
    }

    pub fn count_ge(&self, threshold: u32) -> usize {
        if self.data.is_empty() {
            return 0;
        }
        if threshold == 0 {
            return self.data.len();
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { self.count_ge_avx2(threshold) };
            }
        }
        self.count_ge_scalar(threshold)
    }

    pub fn count_ge_scalar(&self, threshold: u32) -> usize {
        self.data.iter().filter(|&&x| x >= threshold).count()
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn count_ge_avx2(&self, threshold: u32) -> usize {
        let vt = _mm256_set1_epi32(threshold as i32);
        let mask_lo32 = _mm256_set1_epi64x(0x0000_0000_FFFF_FFFF);
        let ptr = self.data.as_ptr();
        let n = self.data.len();
        let mut total_u64 = _mm256_setzero_si256();
        let mut i = 0usize;

        while i + 32 <= n {
            let chunk_end = (i + (1 << 20)).min(n - ((n - i) % 32));
            let mut c0 = _mm256_setzero_si256();
            let mut c1 = _mm256_setzero_si256();
            while i < chunk_end {
                let v0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                let v1 = _mm256_loadu_si256(ptr.add(i + 8) as *const __m256i);
                let v2 = _mm256_loadu_si256(ptr.add(i + 16) as *const __m256i);
                let v3 = _mm256_loadu_si256(ptr.add(i + 24) as *const __m256i);

                c0 = _mm256_sub_epi32(c0, _mm256_cmpeq_epi32(_mm256_max_epu32(v0, vt), v0));
                c1 = _mm256_sub_epi32(c1, _mm256_cmpeq_epi32(_mm256_max_epu32(v1, vt), v1));
                c0 = _mm256_sub_epi32(c0, _mm256_cmpeq_epi32(_mm256_max_epu32(v2, vt), v2));
                c1 = _mm256_sub_epi32(c1, _mm256_cmpeq_epi32(_mm256_max_epu32(v3, vt), v3));
                i += 32;
            }
            let c_all = _mm256_add_epi32(c0, c1);
            total_u64 = _mm256_add_epi64(total_u64, _mm256_and_si256(c_all, mask_lo32));
            total_u64 = _mm256_add_epi64(total_u64, _mm256_srli_epi64(c_all, 32));
        }

        let mut count = hsum_u64_avx2(total_u64) as usize;
        while i < n {
            if *ptr.add(i) >= threshold {
                count += 1;
            }
            i += 1;
        }
        count
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn hsum_u64_avx2(v: __m256i) -> u64 {
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi64(lo, hi);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi64(sum128, hi64);
    _mm_cvtsi128_si64(sum64) as u64
}
