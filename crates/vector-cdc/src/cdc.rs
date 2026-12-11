// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

/// Configuration for VectorCDC content-defined chunking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkConfig {
    pub min_size: usize,
    pub avg_size: usize,
    pub max_size: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            min_size: 4096,
            avg_size: 16384,
            max_size: 65536,
        }
    }
}

const PAT0: u8 = 0x5A;
const XOR_MASK: u16 = 0xA55A;

#[inline]
fn compute_threshold(cfg: &ChunkConfig) -> Option<u16> {
    let expected_scan = cfg.avg_size.saturating_sub(cfg.min_size).max(1);
    if expected_scan < 256 {
        None
    } else {
        let t = (65536usize * 256) / expected_scan;
        Some(t.clamp(1, 65535) as u16)
    }
}

#[inline]
fn find_cut_scalar_small(data: &[u8], scan_start: usize, scan_end: usize, expected_scan: usize) -> Option<usize> {
    let threshold = (65536usize / expected_scan).clamp(1, 65535) as u16;
    let mut i = scan_start;
    while i < scan_end {
        let val = u16::from_le_bytes([data[i], data[i + 1]]) ^ XOR_MASK;
        if val < threshold {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn find_cut_scalar(data: &[u8], scan_start: usize, scan_end: usize, threshold: u16) -> Option<usize> {
    let mut i = scan_start;
    while i < scan_end {
        if data[i] == PAT0 {
            let val = u16::from_le_bytes([data[i + 1], data[i + 2]]) ^ XOR_MASK;
            if val < threshold {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_cut_avx2(
    data: &[u8],
    scan_start: usize,
    scan_end: usize,
    threshold: u16,
) -> Option<usize> {
    use std::arch::x86_64::*;

    let pat = _mm256_set1_epi8(PAT0 as i8);
    let ptr = data.as_ptr();
    let mut i = scan_start;

    while i + 32 <= scan_end {
        let chunk = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let eq = _mm256_cmpeq_epi8(chunk, pat);
        let mut mask = _mm256_movemask_epi8(eq) as u32;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            let pos = i + bit;
            let b1 = *ptr.add(pos + 1);
            let b2 = *ptr.add(pos + 2);
            let val = u16::from_le_bytes([b1, b2]) ^ XOR_MASK;
            if val < threshold {
                return Some(pos);
            }
            mask &= mask - 1;
        }
        i += 32;
    }

    while i < scan_end {
        if *ptr.add(i) == PAT0 {
            let b1 = *ptr.add(i + 1);
            let b2 = *ptr.add(i + 2);
            let val = u16::from_le_bytes([b1, b2]) ^ XOR_MASK;
            if val < threshold {
                return Some(i);
            }
        }
        i += 1;
    }

    None
}

/// Computes chunk cut offsets (end index of each chunk) using the scalar implementation.
pub fn chunk_boundaries_scalar(data: &[u8], cfg: &ChunkConfig) -> Vec<usize> {
    if data.is_empty() {
        return Vec::new();
    }
    let min_size = cfg.min_size;
    let max_size = cfg.max_size.max(min_size).max(1);
    let threshold = compute_threshold(cfg);
    let expected_scan = cfg.avg_size.saturating_sub(min_size).max(1);

    let mut cuts = Vec::with_capacity(data.len() / cfg.avg_size.max(1) + 1);
    let mut start = 0usize;

    while start < data.len() {
        let limit = (start + max_size).min(data.len());
        let scan_start = start + min_size;
        let scan_end = limit.min(data.len().saturating_sub(2));

        let cut = if scan_start < scan_end {
            match threshold {
                Some(t) => find_cut_scalar(data, scan_start, scan_end, t).unwrap_or(limit),
                None => find_cut_scalar_small(data, scan_start, scan_end, expected_scan)
                    .unwrap_or(limit),
            }
        } else {
            limit
        };

        cuts.push(cut);
        start = cut;
    }

    cuts
}

/// Computes chunk cut offsets (end index of each chunk) using AVX2 when available,
/// falling back to the bit-identical scalar implementation.
pub fn chunk_boundaries_avx2_or_scalar(data: &[u8], cfg: &ChunkConfig) -> Vec<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { chunk_boundaries_avx2_impl(data, cfg) };
        }
    }
    chunk_boundaries_scalar(data, cfg)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn chunk_boundaries_avx2_impl(data: &[u8], cfg: &ChunkConfig) -> Vec<usize> {
    if data.is_empty() {
        return Vec::new();
    }
    let min_size = cfg.min_size;
    let max_size = cfg.max_size.max(min_size).max(1);
    let threshold = compute_threshold(cfg);
    let expected_scan = cfg.avg_size.saturating_sub(min_size).max(1);

    let mut cuts = Vec::with_capacity(data.len() / cfg.avg_size.max(1) + 1);
    let mut start = 0usize;

    while start < data.len() {
        let limit = (start + max_size).min(data.len());
        let scan_start = start + min_size;
        let scan_end = limit.min(data.len().saturating_sub(2));

        let cut = if scan_start < scan_end {
            match threshold {
                Some(t) => find_cut_avx2(data, scan_start, scan_end, t).unwrap_or(limit),
                None => find_cut_scalar_small(data, scan_start, scan_end, expected_scan)
                    .unwrap_or(limit),
            }
        } else {
            limit
        };

        cuts.push(cut);
        start = cut;
    }

    cuts
}
