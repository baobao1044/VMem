// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Fast (`<= 15 ms`) empirical micro-architectural calibration for the host CPU & DRAM subsystem.

use std::hint::black_box;
use std::time::Instant;

/// Empirically calibrated (or deterministic test) micro-architectural cost parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardwareCostParams {
    /// Main-memory (DRAM, > L3 working set) streaming transfer time in nanoseconds per byte.
    pub dram_ns_per_byte: f64,
    /// L2/L3 cache-resident streaming transfer time in nanoseconds per byte.
    pub l3_ns_per_byte: f64,
    /// SIMD bit-unpacking CPU compute cost in nanoseconds per `u32` element.
    pub simd_unpack_ns_per_elem: f64,
    /// Homomorphic compressed-domain byte-plane algebra (`vpsadbw` / `vpmaddubsw`) ns per element.
    pub algebra_ns_per_elem: f64,
    /// Dependent random O(1) BDI 64-byte cache-line lookup + delta decode latency in nanoseconds.
    pub bdi_random_read_ns: f64,
    /// 4 KB page compression + checksum + cold-tier FlashStream spill cost in nanoseconds per page.
    pub flashstream_spill_ns_per_page: f64,
    /// Total wall-clock time spent running [`Self::calibrate`] in milliseconds (`0.0` for deterministic).
    pub calibration_elapsed_ms: f64,
}

impl Default for HardwareCostParams {
    fn default() -> Self {
        Self::deterministic_i5_8250u()
    }
}

impl HardwareCostParams {
    /// Deterministic reference profile modeled on Intel Core i5-8250U (AVX2, 6 MiB L3, Dual-Channel DDR4)
    /// for 100% reproducible unit tests.
    pub const fn deterministic_i5_8250u() -> Self {
        Self {
            dram_ns_per_byte: 0.056,          // ~17.8 GB/s sustained DRAM bandwidth
            l3_ns_per_byte: 0.017,            // ~58.8 GB/s L2/L3 cache bandwidth
            simd_unpack_ns_per_elem: 0.110,   // AVX2 32-bit lane bit-unpacking + FoR add
            algebra_ns_per_elem: 0.036,       // AVX2 vpsadbw 32-byte/instruction byte-plane algebra
            bdi_random_read_ns: 82.0,         // Dependent DRAM cache miss + BDI 64B line decode
            flashstream_spill_ns_per_page: 3400.0, // 4 KB fast LZ + checksum + superblock staging
            calibration_elapsed_ms: 0.0,
        }
    }

    /// Explicit custom constructor for controlled sensitivity experiments.
    pub const fn new_deterministic(
        dram_ns_per_byte: f64,
        l3_ns_per_byte: f64,
        simd_unpack_ns_per_elem: f64,
        algebra_ns_per_elem: f64,
        bdi_random_read_ns: f64,
        flashstream_spill_ns_per_page: f64,
    ) -> Self {
        Self {
            dram_ns_per_byte,
            l3_ns_per_byte,
            simd_unpack_ns_per_elem,
            algebra_ns_per_elem,
            bdi_random_read_ns,
            flashstream_spill_ns_per_page,
            calibration_elapsed_ms: 0.0,
        }
    }

    /// Runs a fast (`<= 15 ms`, typically `~2-5 ms`, peak RAM `7 MiB`) live empirical hardware
    /// micro-calibration on the host machine.
    pub fn calibrate() -> Self {
        let total_start = Instant::now();

        // Single 7 MiB u64 arena (> 6 MiB L3 cache on Intel Core i5-8250U) reused across all probes
        // so OS page allocation happens once in ~0.8 ms and peak RAM stays <= 7.5 MiB.
        const DRAM_U64S: usize = (7 * 1024 * 1024) / 8; // 917,504 u64s = 7,340,032 bytes
        let mut buf = vec![0u64; DRAM_U64S];
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for slot in buf.iter_mut() {
            s = s.wrapping_add(0xBF58_476D_1CE4_E5B9).rotate_left(17);
            *slot = s;
        }

        // 1. DRAM streaming probe (> 6 MiB L3 working set)
        let t_dram = Instant::now();
        let dram_acc = stream_sum_bytes(u64_slice_as_bytes(&buf));
        black_box(dram_acc);
        let raw_dram_ns_per_byte =
            (t_dram.elapsed().as_secs_f64() * 1e9) / ((DRAM_U64S * 8) as f64);

        // 2. L2/L3 cache-resident streaming probe (256 KiB slice swept 8 times = 2 MiB)
        const L3_SLICE_BYTES: usize = 256 * 1024;
        let l3_slice = &u64_slice_as_bytes(&buf)[..L3_SLICE_BYTES];
        black_box(stream_sum_bytes(l3_slice)); // warm slice in L2/L3
        let t_l3 = Instant::now();
        let mut l3_acc = 0u64;
        for _ in 0..8 {
            l3_acc = l3_acc.wrapping_add(stream_sum_bytes(black_box(l3_slice)));
        }
        black_box(l3_acc);
        let raw_l3_ns_per_byte =
            (t_l3.elapsed().as_secs_f64() * 1e9) / ((L3_SLICE_BYTES * 8) as f64);

        // 3. SIMD bit-unpack probe (65,536 packed u32 lanes x 4 reps = 262,144 elements in L2)
        const UNPACK_WORDS: usize = 16_384; // 64 KiB
        let packed_u32: &[u32] = unsafe {
            std::slice::from_raw_parts(buf.as_ptr() as *const u32, UNPACK_WORDS)
        };
        let t_unpack = Instant::now();
        let mut unpack_acc = 0u64;
        for rep in 0..4u32 {
            unpack_acc = unpack_acc.wrapping_add(probe_simd_bitunpack(black_box(packed_u32), 100 + rep));
        }
        black_box(unpack_acc);
        // Each packed 32-bit word yields two 12-bit unpacked elements in the probe kernel
        let unpack_elems = (UNPACK_WORDS * 2 * 4) as f64;
        let raw_unpack_ns = (t_unpack.elapsed().as_secs_f64() * 1e9) / unpack_elems;

        // 4. Homomorphic compressed-domain byte-plane algebra probe (65,536 bytes x 8 reps = 524,288 elems)
        const ALGEBRA_BYTES: usize = 65_536;
        let plane_bytes = &u64_slice_as_bytes(&buf)[..ALGEBRA_BYTES];
        let t_alg = Instant::now();
        let mut alg_acc = 0u64;
        for _ in 0..8 {
            alg_acc = alg_acc.wrapping_add(probe_byte_plane_sad(black_box(plane_bytes)));
        }
        black_box(alg_acc);
        let raw_alg_ns = (t_alg.elapsed().as_secs_f64() * 1e9) / ((ALGEBRA_BYTES * 8) as f64);

        // 5. Dependent BDI random pointer-chase probe across the full 7 MiB DRAM buffer (2,048 hops)
        const RANDOM_HOPS: usize = 2_048;
        let t_rand = Instant::now();
        let mut idx = 17usize;
        let mut rand_acc = 0x1234_5678_9ABC_DEF0u64;
        for step in 0..RANDOM_HOPS {
            let base = buf[idx];
            let delta_word = buf[(idx ^ 1) % DRAM_U64S];
            let delta = ((delta_word & 0xFF) as i8) as i64 as u64;
            let decoded = base.wrapping_add(delta);
            rand_acc = rand_acc.rotate_left(11).wrapping_add(decoded) ^ (step as u64);
            idx = ((decoded ^ rand_acc.wrapping_mul(0x9E37_79B9_7F4A_7C15)) as usize) % DRAM_U64S;
        }
        black_box(rand_acc);
        let raw_bdi_rand_ns = (t_rand.elapsed().as_secs_f64() * 1e9) / (RANDOM_HOPS as f64);

        // 6. FlashStream 4 KB cold-page spill probe (24 pages = 96 KiB: fast LZ hash-probe + checksum + stage copy)
        const SPILL_PAGES: usize = 24;
        let mut stage_out = [0u8; 4096];
        let mut hash_tab = [0u16; 256];
        let src_bytes = u64_slice_as_bytes(&buf);
        let t_spill = Instant::now();
        let mut spill_chk = 0u64;
        for p in 0..SPILL_PAGES {
            let page = &src_bytes[p * 4096..(p + 1) * 4096];
            spill_chk = spill_chk.wrapping_add(probe_spill_page_4k(
                black_box(page),
                &mut stage_out,
                &mut hash_tab,
            ));
        }
        black_box(spill_chk);
        let raw_spill_ns = (t_spill.elapsed().as_secs_f64() * 1e9) / (SPILL_PAGES as f64);

        // Sanitize into physically sound positive intervals while preserving empirical ordering
        let dram_ns_per_byte = raw_dram_ns_per_byte.clamp(0.010, 0.500);
        let l3_ns_per_byte = raw_l3_ns_per_byte
            .clamp(0.003, 0.250)
            .min(dram_ns_per_byte * 0.85);
        let algebra_ns_per_elem = raw_alg_ns.clamp(0.005, 1.500);
        let simd_unpack_ns_per_elem = raw_unpack_ns
            .clamp(0.010, 3.000)
            .max(algebra_ns_per_elem * 1.25);
        let bdi_random_read_ns = raw_bdi_rand_ns.clamp(15.0, 450.0);
        let flashstream_spill_ns_per_page = raw_spill_ns.clamp(400.0, 50_000.0);

        let calibration_elapsed_ms = total_start.elapsed().as_secs_f64() * 1e3;

        Self {
            dram_ns_per_byte,
            l3_ns_per_byte,
            simd_unpack_ns_per_elem,
            algebra_ns_per_elem,
            bdi_random_read_ns,
            flashstream_spill_ns_per_page,
            calibration_elapsed_ms,
        }
    }
}

#[inline]
fn u64_slice_as_bytes(buf: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * 8) }
}

fn stream_sum_bytes(bytes: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified at runtime.
            return unsafe { stream_sum_avx2(bytes) };
        }
    }
    let mut sum = 0u64;
    let mut off = 0;
    while off + 32 <= bytes.len() {
        let w0 = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        let w1 = u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap());
        let w2 = u64::from_le_bytes(bytes[off + 16..off + 24].try_into().unwrap());
        let w3 = u64::from_le_bytes(bytes[off + 24..off + 32].try_into().unwrap());
        sum = sum.wrapping_add(w0).wrapping_add(w1).wrapping_add(w2).wrapping_add(w3);
        off += 32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stream_sum_avx2(bytes: &[u8]) -> u64 {
    use core::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let ptr = bytes.as_ptr();
    let mut off = 0usize;
    while off + 64 <= bytes.len() {
        let v0 = _mm256_loadu_si256(ptr.add(off) as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(off + 32) as *const __m256i);
        acc0 = _mm256_add_epi64(acc0, v0);
        acc1 = _mm256_add_epi64(acc1, v1);
        off += 64;
    }
    let sumv = _mm256_add_epi64(acc0, acc1);
    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, sumv);
    lanes[0]
        .wrapping_add(lanes[1])
        .wrapping_add(lanes[2])
        .wrapping_add(lanes[3])
}

fn probe_simd_bitunpack(words: &[u32], base: u32) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { probe_simd_bitunpack_avx2(words, base) };
        }
    }
    let mut sum = 0u64;
    for &w in words {
        let a = (w & 0x0FFF).wrapping_add(base);
        let b = ((w >> 12) & 0x0FFF).wrapping_add(base);
        sum = sum.wrapping_add(a as u64).wrapping_add(b as u64);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn probe_simd_bitunpack_avx2(words: &[u32], base: u32) -> u64 {
    use core::arch::x86_64::*;
    let mask = _mm256_set1_epi32(0x0FFF);
    let base_v = _mm256_set1_epi32(base as i32);
    let mut acc = _mm256_setzero_si256();
    let ptr = words.as_ptr();
    let mut i = 0usize;
    while i + 8 <= words.len() {
        let raw = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let lo = _mm256_add_epi32(_mm256_and_si256(raw, mask), base_v);
        let hi = _mm256_add_epi32(_mm256_and_si256(_mm256_srli_epi32(raw, 12), mask), base_v);
        let pair = _mm256_add_epi32(lo, hi);
        let lo64 = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(pair));
        let hi64 = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(pair, 1));
        acc = _mm256_add_epi64(acc, _mm256_add_epi64(lo64, hi64));
        i += 8;
    }
    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    lanes[0] + lanes[1] + lanes[2] + lanes[3]
}

fn probe_byte_plane_sad(bytes: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { probe_byte_plane_sad_avx2(bytes) };
        }
    }
    bytes.iter().map(|&b| b as u64).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn probe_byte_plane_sad_avx2(bytes: &[u8]) -> u64 {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let mut acc = _mm256_setzero_si256();
    let ptr = bytes.as_ptr();
    let mut off = 0usize;
    while off + 32 <= bytes.len() {
        let v = _mm256_loadu_si256(ptr.add(off) as *const __m256i);
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(v, zero));
        off += 32;
    }
    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    lanes[0] + lanes[1] + lanes[2] + lanes[3]
}

#[inline]
fn probe_spill_page_4k(src: &[u8], dst: &mut [u8; 4096], hash_tab: &mut [u16; 256]) -> u64 {
    let mut matches = 0u64;
    let mut chk = 0xCBF2_9CE4_8422_2325u64;
    let mut pos = 0usize;
    while pos + 16 <= 4096 {
        let w = u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap());
        let h = ((w.wrapping_mul(0x9E37_79B1)) >> 24) as usize;
        let prev = hash_tab[h] as usize;
        hash_tab[h] = pos as u16;
        if prev < pos && src[prev..prev + 4] == src[pos..pos + 4] {
            matches += 1;
        }
        let q0 = u64::from_le_bytes(src[pos..pos + 8].try_into().unwrap());
        let q1 = u64::from_le_bytes(src[pos + 8..pos + 16].try_into().unwrap());
        chk = (chk ^ q0).wrapping_mul(0x1000_0000_01B3) ^ q1;
        dst[pos..pos + 16].copy_from_slice(&src[pos..pos + 16]);
        pos += 16;
    }
    chk.wrapping_add(matches)
}
