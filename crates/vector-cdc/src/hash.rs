// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

const SECRET0: u64 = 0xa076_1d64_78bd_642f;
const SECRET1: u64 = 0xe703_7ed1_a0b4_28db;
const SECRET2: u64 = 0x8ebc_6af0_9c88_c6e3;
const SECRET3: u64 = 0x5899_65cc_7537_4cc3;

#[inline(always)]
fn mum(a: u64, b: u64) -> u64 {
    let r = (a as u128).wrapping_mul(b as u128);
    (r as u64) ^ ((r >> 64) as u64)
}

#[inline(always)]
fn read_u64_le(p: &[u8]) -> u64 {
    u64::from_le_bytes(p[..8].try_into().unwrap())
}

#[inline(always)]
fn read_u32_le(p: &[u8]) -> u64 {
    u32::from_le_bytes(p[..4].try_into().unwrap()) as u64
}

/// Fast 64-bit non-cryptographic fingerprint (wyhash-style 128-bit multiply-xor-fold).
pub fn fast_hash64(data: &[u8]) -> u64 {
    let len = data.len();
    let mut seed = SECRET0 ^ mum(SECRET0 ^ SECRET1, len as u64);

    if len <= 16 {
        let (a, b) = if len >= 4 {
            let a = (read_u32_le(data) << 32) | read_u32_le(&data[(len >> 3) << 2..]);
            let b = (read_u32_le(&data[len - 4..]) << 32)
                | read_u32_le(&data[len - 4 - ((len >> 3) << 2)..]);
            (a, b)
        } else if len > 0 {
            let a = ((data[0] as u64) << 16)
                | ((data[len >> 1] as u64) << 8)
                | (data[len - 1] as u64);
            (a, 0)
        } else {
            (0, 0)
        };
        return mum(
            SECRET1 ^ (len as u64),
            mum(a ^ SECRET1, b ^ seed),
        );
    }

    let mut i = 0usize;
    if len > 48 {
        let mut see1 = seed;
        let mut see2 = seed;
        while i + 48 <= len {
            seed = mum(
                read_u64_le(&data[i..]) ^ SECRET1,
                read_u64_le(&data[i + 8..]) ^ seed,
            );
            see1 = mum(
                read_u64_le(&data[i + 16..]) ^ SECRET2,
                read_u64_le(&data[i + 24..]) ^ see1,
            );
            see2 = mum(
                read_u64_le(&data[i + 32..]) ^ SECRET3,
                read_u64_le(&data[i + 40..]) ^ see2,
            );
            i += 48;
        }
        seed ^= see1 ^ see2;
    }

    while i + 16 < len {
        seed = mum(
            read_u64_le(&data[i..]) ^ SECRET1,
            read_u64_le(&data[i + 8..]) ^ seed,
        );
        i += 16;
    }

    let a = read_u64_le(&data[len - 16..]);
    let b = read_u64_le(&data[len - 8..]);
    mum(
        SECRET1 ^ (len as u64),
        mum(a ^ SECRET1, b ^ seed),
    )
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[inline(always)]
fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let j = i * 4;
        w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

const H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

#[inline(always)]
fn sha256_finish_tail(mut state: [u32; 8], tail: &[u8], total_len: usize) -> [u8; 32] {
    let mut offset = 0usize;
    while offset + 64 <= tail.len() {
        let block: &[u8; 64] = tail[offset..offset + 64].try_into().unwrap();
        sha256_compress(&mut state, block);
        offset += 64;
    }

    let rem = tail.len() - offset;
    let mut pad = [0u8; 128];
    pad[..rem].copy_from_slice(&tail[offset..]);
    pad[rem] = 0x80;

    let total_bits = (total_len as u64).wrapping_mul(8);
    let block_count = if rem < 56 { 1 } else { 2 };
    let len_offset = block_count * 64 - 8;
    pad[len_offset..len_offset + 8].copy_from_slice(&total_bits.to_be_bytes());

    let first_block: &[u8; 64] = pad[..64].try_into().unwrap();
    sha256_compress(&mut state, first_block);
    if block_count == 2 {
        let second_block: &[u8; 64] = pad[64..128].try_into().unwrap();
        sha256_compress(&mut state, second_block);
    }

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Portable pure-Rust scalar FIPS 180-4 SHA-256 reference.
pub fn sha256_scalar(data: &[u8]) -> [u8; 32] {
    sha256_finish_tail(H0, data, data.len())
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn sha256_shani(data: &[u8]) -> [u8; 32] {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut state = H0;
    let bswap = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    let mut abef = _mm_set_epi32(state[0] as i32, state[1] as i32, state[4] as i32, state[5] as i32);
    let mut cdgh = _mm_set_epi32(state[2] as i32, state[3] as i32, state[6] as i32, state[7] as i32);

    let mut offset = 0usize;
    while offset + 64 <= data.len() {
        let ptr = data.as_ptr().add(offset);
        let abef_save = abef;
        let cdgh_save = cdgh;

        let mut m0 = _mm_shuffle_epi8(_mm_loadu_si128(ptr as *const __m128i), bswap);
        let mut m1 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(16) as *const __m128i), bswap);
        let mut m2 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(32) as *const __m128i), bswap);
        let mut m3 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(48) as *const __m128i), bswap);

        macro_rules! rnd4 {
            ($msg:ident, $k_base:expr) => {{
                let kvec = _mm_set_epi32(
                    K[$k_base + 3] as i32,
                    K[$k_base + 2] as i32,
                    K[$k_base + 1] as i32,
                    K[$k_base] as i32,
                );
                let wk = _mm_add_epi32($msg, kvec);
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
                abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(wk, 0x0E));
            }};
        }
        macro_rules! sched {
            ($a:ident, $b:ident, $c:ident, $d:ident) => {{
                $a = _mm_sha256msg1_epu32($a, $b);
                $a = _mm_add_epi32($a, _mm_alignr_epi8($d, $c, 4));
                $a = _mm_sha256msg2_epu32($a, $d);
            }};
        }

        rnd4!(m0, 0);
        rnd4!(m1, 4);
        sched!(m0, m1, m2, m3);
        rnd4!(m2, 8);
        sched!(m1, m2, m3, m0);
        rnd4!(m3, 12);
        sched!(m2, m3, m0, m1);

        rnd4!(m0, 16);
        sched!(m3, m0, m1, m2);
        rnd4!(m1, 20);
        sched!(m0, m1, m2, m3);
        rnd4!(m2, 24);
        sched!(m1, m2, m3, m0);
        rnd4!(m3, 28);
        sched!(m2, m3, m0, m1);

        rnd4!(m0, 32);
        sched!(m3, m0, m1, m2);
        rnd4!(m1, 36);
        sched!(m0, m1, m2, m3);
        rnd4!(m2, 40);
        sched!(m1, m2, m3, m0);
        rnd4!(m3, 44);
        sched!(m2, m3, m0, m1);

        rnd4!(m0, 48);
        sched!(m3, m0, m1, m2);
        rnd4!(m1, 52);
        rnd4!(m2, 56);
        rnd4!(m3, 60);

        abef = _mm_add_epi32(abef, abef_save);
        cdgh = _mm_add_epi32(cdgh, cdgh_save);
        offset += 64;
    }

    state[0] = _mm_extract_epi32(abef, 3) as u32;
    state[1] = _mm_extract_epi32(abef, 2) as u32;
    state[2] = _mm_extract_epi32(cdgh, 3) as u32;
    state[3] = _mm_extract_epi32(cdgh, 2) as u32;
    state[4] = _mm_extract_epi32(abef, 1) as u32;
    state[5] = _mm_extract_epi32(abef, 0) as u32;
    state[6] = _mm_extract_epi32(cdgh, 1) as u32;
    state[7] = _mm_extract_epi32(cdgh, 0) as u32;

    sha256_finish_tail(state, &data[offset..], data.len())
}

/// 8-Way Multi-Buffer AVX2 Vectorized FIPS 180-4 SHA-256: hashes 8 independent chunks in parallel
/// across the 8 `u32` lanes of 256-bit `YMM` registers (`~4.5x-6x` faster per core on AVX2 CPUs
/// lacking hardware `SHA-NI`, such as Intel Skylake / Kaby Lake).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn sha256_8way_avx2(slices: [&[u8]; 8]) -> [[u8; 32]; 8] {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    macro_rules! rotr32 {
        ($v:expr, $n:expr) => {
            _mm256_or_si256(_mm256_srli_epi32($v, $n), _mm256_slli_epi32($v, 32 - ($n)))
        };
    }

    let min_blocks = slices.iter().map(|s| s.len() >> 6).min().unwrap_or(0);
    if min_blocks == 0 {
        let mut out = [[0u8; 32]; 8];
        for lane in 0..8 {
            out[lane] = sha256_scalar(slices[lane]);
        }
        return out;
    }

    let mut s0 = _mm256_set1_epi32(H0[0] as i32);
    let mut s1 = _mm256_set1_epi32(H0[1] as i32);
    let mut s2 = _mm256_set1_epi32(H0[2] as i32);
    let mut s3 = _mm256_set1_epi32(H0[3] as i32);
    let mut s4 = _mm256_set1_epi32(H0[4] as i32);
    let mut s5 = _mm256_set1_epi32(H0[5] as i32);
    let mut s6 = _mm256_set1_epi32(H0[6] as i32);
    let mut s7 = _mm256_set1_epi32(H0[7] as i32);

    let mut w = [_mm256_setzero_si256(); 64];

    for blk in 0..min_blocks {
        let base = blk * 64;
        for word_i in 0..16 {
            let off = base + word_i * 4;
            let mut lanes = [0i32; 8];
            for l in 0..8 {
                let p = slices[l];
                lanes[l] = u32::from_be_bytes([p[off], p[off + 1], p[off + 2], p[off + 3]]) as i32;
            }
            w[word_i] = _mm256_loadu_si256(lanes.as_ptr() as *const __m256i);
        }

        for i in 16..64 {
            let w15 = w[i - 15];
            let w2 = w[i - 2];
            let sig0 = _mm256_xor_si256(
                _mm256_xor_si256(rotr32!(w15, 7), rotr32!(w15, 18)),
                _mm256_srli_epi32(w15, 3),
            );
            let sig1 = _mm256_xor_si256(
                _mm256_xor_si256(rotr32!(w2, 17), rotr32!(w2, 19)),
                _mm256_srli_epi32(w2, 10),
            );
            w[i] = _mm256_add_epi32(
                _mm256_add_epi32(w[i - 16], sig0),
                _mm256_add_epi32(w[i - 7], sig1),
            );
        }

        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) =
            (s0, s1, s2, s3, s4, s5, s6, s7);

        for i in 0..64 {
            let sum1 = _mm256_xor_si256(_mm256_xor_si256(rotr32!(e, 6), rotr32!(e, 11)), rotr32!(e, 25));
            let ch = _mm256_xor_si256(_mm256_and_si256(e, f), _mm256_andnot_si256(e, g));
            let temp1 = _mm256_add_epi32(
                _mm256_add_epi32(h, sum1),
                _mm256_add_epi32(ch, _mm256_add_epi32(_mm256_set1_epi32(K[i] as i32), w[i])),
            );
            let sum0 = _mm256_xor_si256(_mm256_xor_si256(rotr32!(a, 2), rotr32!(a, 13)), rotr32!(a, 22));
            let maj = _mm256_xor_si256(
                _mm256_xor_si256(_mm256_and_si256(a, b), _mm256_and_si256(a, c)),
                _mm256_and_si256(b, c),
            );
            let temp2 = _mm256_add_epi32(sum0, maj);

            h = g;
            g = f;
            f = e;
            e = _mm256_add_epi32(d, temp1);
            d = c;
            c = b;
            b = a;
            a = _mm256_add_epi32(temp1, temp2);
        }

        s0 = _mm256_add_epi32(s0, a);
        s1 = _mm256_add_epi32(s1, b);
        s2 = _mm256_add_epi32(s2, c);
        s3 = _mm256_add_epi32(s3, d);
        s4 = _mm256_add_epi32(s4, e);
        s5 = _mm256_add_epi32(s5, f);
        s6 = _mm256_add_epi32(s6, g);
        s7 = _mm256_add_epi32(s7, h);
    }

    let mut st = [[0u32; 8]; 8];
    let regs = [s0, s1, s2, s3, s4, s5, s6, s7];
    for (ri, &reg) in regs.iter().enumerate() {
        let mut tmp = [0u32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, reg);
        for lane in 0..8 {
            st[lane][ri] = tmp[lane];
        }
    }

    let consumed = min_blocks * 64;
    let mut out = [[0u8; 32]; 8];
    for lane in 0..8 {
        out[lane] = sha256_finish_tail(st[lane], &slices[lane][consumed..], slices[lane].len());
    }
    out
}

/// Hardware-dispatched FIPS 180-4 SHA-256 digest (`SHA-NI` when available, scalar fallback otherwise).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            return unsafe { sha256_shani(data) };
        }
    }
    sha256_scalar(data)
}

/// Computes FIPS 180-4 SHA-256 for a batch of slices using `SHA-NI` (if present) or length-grouped
/// `AVX2 8-Way` multi-buffer vectorization (`~5x` faster per core on AVX2 CPUs without `SHA-NI`).
pub fn sha256_batch(slices: &[&[u8]]) -> Vec<[u8; 32]> {
    let n = slices.len();
    let mut out = vec![[0u8; 32]; n];
    if n == 0 {
        return out;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            for (i, s) in slices.iter().enumerate() {
                out[i] = unsafe { sha256_shani(s) };
            }
            return out;
        }
        if n >= 8 && std::is_x86_feature_detected!("avx2") {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_unstable_by_key(|&i| slices[i].len());
            let mut k = 0usize;
            while k + 8 <= n {
                let grp = [
                    slices[order[k]],
                    slices[order[k + 1]],
                    slices[order[k + 2]],
                    slices[order[k + 3]],
                    slices[order[k + 4]],
                    slices[order[k + 5]],
                    slices[order[k + 6]],
                    slices[order[k + 7]],
                ];
                let digests = unsafe { sha256_8way_avx2(grp) };
                for lane in 0..8 {
                    out[order[k + lane]] = digests[lane];
                }
                k += 8;
            }
            while k < n {
                let idx = order[k];
                out[idx] = sha256_scalar(slices[idx]);
                k += 1;
            }
            return out;
        }
    }
    for (i, s) in slices.iter().enumerate() {
        out[i] = sha256(s);
    }
    out
}
