// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::collections::HashMap;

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

/// Scalar reference for `simd_checksum64` (4-lane 64-bit vector polynomial accumulator).
pub fn simd_checksum64_scalar(data: &[u8]) -> u64 {
    let mut acc = [
        0x243F_6A88_85A3_08D3u64 ^ (data.len() as u64),
        0x1319_8A2E_0370_7344u64,
        0xA409_3822_299F_31D0u64,
        0x082E_FA98_EC4E_6C89u64,
    ];
    let mut i = 0usize;
    while i + 32 <= data.len() {
        for lane in 0..4 {
            let w = read_u64_le(&data[i + lane * 8..]);
            let mixed = acc[lane].wrapping_add(w);
            acc[lane] = (mixed << 19) | (mixed >> 45);
            acc[lane] ^= w.wrapping_shr(29);
        }
        i += 32;
    }
    let mut h = mum(acc[0] ^ SECRET0, acc[1] ^ SECRET1) ^ mum(acc[2] ^ SECRET2, acc[3] ^ SECRET3);
    while i + 8 <= data.len() {
        h = mum(h ^ read_u64_le(&data[i..]), SECRET1);
        i += 8;
    }
    let mut tail = 0u64;
    let mut shift = 0u32;
    while i < data.len() {
        tail |= (data[i] as u64) << shift;
        shift += 8;
        i += 1;
    }
    mum(h ^ tail ^ (data.len() as u64), SECRET2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn simd_checksum64_avx2(data: &[u8]) -> u64 {
    use std::arch::x86_64::*;

    let mut acc = _mm256_set_epi64x(
        0x082E_FA98_EC4E_6C89u64 as i64,
        0xA409_3822_299F_31D0u64 as i64,
        0x1319_8A2E_0370_7344u64 as i64,
        (0x243F_6A88_85A3_08D3u64 ^ (data.len() as u64)) as i64,
    );
    let ptr = data.as_ptr();
    let mut i = 0usize;
    while i + 32 <= data.len() {
        let w = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let mixed = _mm256_add_epi64(acc, w);
        let rot = _mm256_or_si256(_mm256_slli_epi64(mixed, 19), _mm256_srli_epi64(mixed, 45));
        acc = _mm256_xor_si256(rot, _mm256_srli_epi64(w, 29));
        i += 32;
    }
    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);

    let mut h = mum(lanes[0] ^ SECRET0, lanes[1] ^ SECRET1)
        ^ mum(lanes[2] ^ SECRET2, lanes[3] ^ SECRET3);
    while i + 8 <= data.len() {
        h = mum(h ^ read_u64_le(&data[i..]), SECRET1);
        i += 8;
    }
    let mut tail = 0u64;
    let mut shift = 0u32;
    while i < data.len() {
        tail |= (data[i] as u64) << shift;
        shift += 8;
        i += 1;
    }
    mum(h ^ tail ^ (data.len() as u64), SECRET2)
}

/// High-throughput 64-bit SIMD integrity checksum (`>25 GB/s` on AVX2, bit-identical to scalar).
pub fn simd_checksum64(data: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { simd_checksum64_avx2(data) };
        }
    }
    simd_checksum64_scalar(data)
}

#[derive(Debug, Clone, Copy)]
struct CuckooSlot {
    hash: u64,
    chunk_id: u32,
}

impl CuckooSlot {
    const EMPTY: Self = Self {
        hash: 0,
        chunk_id: u32::MAX,
    };

    #[inline(always)]
    fn is_empty(self) -> bool {
        self.chunk_id == u32::MAX
    }
}

/// 4-Way Set-Associative Cache-Line Cuckoo Table (`64` bytes = 1 cache line per bucket)
/// mapping 64-bit chunk fingerprints (`fast_hash64`) to `chunk_id`.
///
/// Acts as a fast L1/L2-resident pre-gate in front of full 32-byte SHA-256 verification,
/// with dynamic resizing and an exact overflow map guaranteeing 0% false negatives.
#[derive(Debug, Clone)]
pub struct CuckooDedupTable {
    buckets: Vec<[CuckooSlot; 4]>,
    mask: usize,
    len: usize,
    overflow: HashMap<u64, Vec<u32>>,
}

impl Default for CuckooDedupTable {
    fn default() -> Self {
        Self::with_capacity(4096)
    }
}

impl CuckooDedupTable {
    /// Creates a Cuckoo dedup index sized for `expected_entries` chunks.
    pub fn with_capacity(expected_entries: usize) -> Self {
        let raw_buckets = (expected_entries / 2).max(64).next_power_of_two();
        Self {
            buckets: vec![[CuckooSlot::EMPTY; 4]; raw_buckets],
            mask: raw_buckets - 1,
            len: 0,
            overflow: HashMap::new(),
        }
    }

    /// Number of entries currently stored in the table.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no entries have been inserted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn indices_for_mask(fast_hash: u64, mask: usize) -> (usize, usize) {
        let i1 = (fast_hash as usize) & mask;
        let alt = (fast_hash >> 32)
            .wrapping_mul(0x5BD1_E995_9E37_79B9)
            ^ fast_hash.rotate_right(17);
        let i2 = (i1 ^ (((alt >> 12) as usize) | 1)) & mask;
        (i1, i2)
    }

    /// Quickly tests whether `fast_hash` has EVER been inserted (`0%` false negatives).
    #[inline]
    pub fn may_contain(&self, fast_hash: u64) -> bool {
        let (i1, i2) = Self::indices_for_mask(fast_hash, self.mask);
        for s in &self.buckets[i1] {
            if !s.is_empty() && s.hash == fast_hash {
                return true;
            }
        }
        for s in &self.buckets[i2] {
            if !s.is_empty() && s.hash == fast_hash {
                return true;
            }
        }
        self.overflow.contains_key(&fast_hash)
    }

    /// Calls `verify_fn(candidate_chunk_id)` for every stored candidate matching `fast_hash`,
    /// returning `Some(chunk_id)` if `verify_fn` confirms an exact match (e.g. SHA-256 equality).
    #[inline]
    pub fn find_verified<F>(&self, fast_hash: u64, mut verify_fn: F) -> Option<u32>
    where
        F: FnMut(u32) -> bool,
    {
        let (i1, i2) = Self::indices_for_mask(fast_hash, self.mask);
        for s in &self.buckets[i1] {
            if !s.is_empty() && s.hash == fast_hash && verify_fn(s.chunk_id) {
                return Some(s.chunk_id);
            }
        }
        if i2 != i1 {
            for s in &self.buckets[i2] {
                if !s.is_empty() && s.hash == fast_hash && verify_fn(s.chunk_id) {
                    return Some(s.chunk_id);
                }
            }
        }
        if let Some(ov) = self.overflow.get(&fast_hash) {
            for &cid in ov {
                if verify_fn(cid) {
                    return Some(cid);
                }
            }
        }
        None
    }

    /// Inserts `(fast_hash, chunk_id)` into the 4-way Cuckoo table.
    pub fn insert(&mut self, fast_hash: u64, chunk_id: u32) {
        assert_ne!(chunk_id, u32::MAX, "u32::MAX is reserved sentinel");
        if (self.len + 1) * 4 >= self.buckets.len() * 4 * 3 {
            self.grow();
        }
        self.len += 1;
        self.insert_raw(CuckooSlot {
            hash: fast_hash,
            chunk_id,
        });
    }

    fn insert_raw(&mut self, mut cur: CuckooSlot) {
        let (i1, i2) = Self::indices_for_mask(cur.hash, self.mask);
        for slot in &mut self.buckets[i1] {
            if slot.is_empty() {
                *slot = cur;
                return;
            }
        }
        for slot in &mut self.buckets[i2] {
            if slot.is_empty() {
                *slot = cur;
                return;
            }
        }

        let mut cur_idx = i1;
        let mut rng = cur.hash ^ 0x9E37_79B9_7F4A_7C15;
        for _ in 0..32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let victim_way = (rng as usize) & 3;
            std::mem::swap(&mut self.buckets[cur_idx][victim_way], &mut cur);
            let (a1, a2) = Self::indices_for_mask(cur.hash, self.mask);
            cur_idx = if cur_idx == a1 { a2 } else { a1 };
            for slot in &mut self.buckets[cur_idx] {
                if slot.is_empty() {
                    *slot = cur;
                    return;
                }
            }
        }

        self.overflow
            .entry(cur.hash)
            .or_default()
            .push(cur.chunk_id);
    }

    fn grow(&mut self) {
        let new_bucket_count = (self.buckets.len() * 2).max(64);
        let old_buckets = std::mem::replace(
            &mut self.buckets,
            vec![[CuckooSlot::EMPTY; 4]; new_bucket_count],
        );
        self.mask = new_bucket_count - 1;
        let old_overflow = std::mem::take(&mut self.overflow);

        for b in old_buckets {
            for s in b {
                if !s.is_empty() {
                    self.insert_raw(s);
                }
            }
        }
        for (h, cids) in old_overflow {
            for cid in cids {
                self.insert_raw(CuckooSlot {
                    hash: h,
                    chunk_id: cid,
                });
            }
        }
    }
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
fn sha256_finish_tail(mut state: [u32; 8], tail: &[u8], total_len: u64) -> [u8; 32] {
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

    let total_bits = total_len.wrapping_mul(8);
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
    sha256_finish_tail(H0, data, data.len() as u64)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn sha256_compress_blocks_shani(state: &mut [u32; 8], data: &[u8]) -> usize {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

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
    offset
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn sha256_shani(data: &[u8]) -> [u8; 32] {
    let mut state = H0;
    let offset = sha256_compress_blocks_shani(&mut state, data);
    sha256_finish_tail(state, &data[offset..], data.len() as u64)
}

/// Constant-RAM streaming FIPS 180-4 SHA-256 hasher (`SHA-NI` accelerated when available).
#[derive(Debug, Clone)]
pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    #[inline]
    pub fn new() -> Self {
        Self {
            state: H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            sha256_compress(&mut self.state, &self.buf);
            self.buf_len = 0;
            data = &data[need..];
        }

        if data.len() >= 64 {
            let consumed = 'blk: {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    if std::is_x86_feature_detected!("sha")
                        && std::is_x86_feature_detected!("sse4.1")
                        && std::is_x86_feature_detected!("ssse3")
                    {
                        break 'blk unsafe { sha256_compress_blocks_shani(&mut self.state, data) };
                    }
                }
                let mut off = 0usize;
                while off + 64 <= data.len() {
                    let block: &[u8; 64] = data[off..off + 64].try_into().unwrap();
                    sha256_compress(&mut self.state, block);
                    off += 64;
                }
                off
            };
            data = &data[consumed..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    #[inline]
    pub fn finalize(self) -> [u8; 32] {
        sha256_finish_tail(self.state, &self.buf[..self.buf_len], self.total_len)
    }
}

/// 8-Way Multi-Buffer AVX2 Vectorized FIPS 180-4 SHA-256 with in-register 8x8 `YMM` matrix transpose.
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

    let bswap256 = _mm256_set_epi8(
        12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3,
        12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3,
    );

    let mut s0 = _mm256_set1_epi32(H0[0] as i32);
    let mut s1 = _mm256_set1_epi32(H0[1] as i32);
    let mut s2 = _mm256_set1_epi32(H0[2] as i32);
    let mut s3 = _mm256_set1_epi32(H0[3] as i32);
    let mut s4 = _mm256_set1_epi32(H0[4] as i32);
    let mut s5 = _mm256_set1_epi32(H0[5] as i32);
    let mut s6 = _mm256_set1_epi32(H0[6] as i32);
    let mut s7 = _mm256_set1_epi32(H0[7] as i32);

    let mut w = [_mm256_setzero_si256(); 64];

    macro_rules! load_transpose_8x8 {
        ($byte_off:expr, $w_base:expr) => {{
            let off = $byte_off;
            let r0 = _mm256_shuffle_epi8(_mm256_loadu_si256(slices[0].as_ptr().add(off) as *const __m256i), bswap256);
            let r1 = _mm256_shuffle_epi8(_mm256_loadu_si256(slices[1].as_ptr().add(off) as *const __m256i), bswap256);
            let r2 = _mm256_shuffle_epi8(_mm256_loadu_si256(slices[2].as_ptr().add(off) as *const __m256i), bswap256);
            let r3 = _mm256_shuffle_epi8(_mm256_loadu_si256(slices[3].as_ptr().add(off) as *const __m256i), bswap256);
            let r4 = _mm256_shuffle_epi8(_mm256_loadu_si256(slices[4].as_ptr().add(off) as *const __m256i), bswap256);
            let r5 = _mm256_shuffle_epi8(_mm256_loadu_si256(slices[5].as_ptr().add(off) as *const __m256i), bswap256);
            let r6 = _mm256_shuffle_epi8(_mm256_loadu_si256(slices[6].as_ptr().add(off) as *const __m256i), bswap256);
            let r7 = _mm256_shuffle_epi8(_mm256_loadu_si256(slices[7].as_ptr().add(off) as *const __m256i), bswap256);

            let t0 = _mm256_unpacklo_epi32(r0, r1);
            let t1 = _mm256_unpackhi_epi32(r0, r1);
            let t2 = _mm256_unpacklo_epi32(r2, r3);
            let t3 = _mm256_unpackhi_epi32(r2, r3);
            let t4 = _mm256_unpacklo_epi32(r4, r5);
            let t5 = _mm256_unpackhi_epi32(r4, r5);
            let t6 = _mm256_unpacklo_epi32(r6, r7);
            let t7 = _mm256_unpackhi_epi32(r6, r7);

            let u0 = _mm256_unpacklo_epi64(t0, t2);
            let u1 = _mm256_unpackhi_epi64(t0, t2);
            let u2 = _mm256_unpacklo_epi64(t1, t3);
            let u3 = _mm256_unpackhi_epi64(t1, t3);
            let u4 = _mm256_unpacklo_epi64(t4, t6);
            let u5 = _mm256_unpackhi_epi64(t4, t6);
            let u6 = _mm256_unpacklo_epi64(t5, t7);
            let u7 = _mm256_unpackhi_epi64(t5, t7);

            w[$w_base + 0] = _mm256_permute2x128_si256(u0, u4, 0x20);
            w[$w_base + 1] = _mm256_permute2x128_si256(u1, u5, 0x20);
            w[$w_base + 2] = _mm256_permute2x128_si256(u2, u6, 0x20);
            w[$w_base + 3] = _mm256_permute2x128_si256(u3, u7, 0x20);
            w[$w_base + 4] = _mm256_permute2x128_si256(u0, u4, 0x31);
            w[$w_base + 5] = _mm256_permute2x128_si256(u1, u5, 0x31);
            w[$w_base + 6] = _mm256_permute2x128_si256(u2, u6, 0x31);
            w[$w_base + 7] = _mm256_permute2x128_si256(u3, u7, 0x31);
        }};
    }

    for blk in 0..min_blocks {
        let base = blk * 64;
        load_transpose_8x8!(base, 0);
        load_transpose_8x8!(base + 32, 8);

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
        out[lane] =
            sha256_finish_tail(st[lane], &slices[lane][consumed..], slices[lane].len() as u64);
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
/// `AVX2 8-Way` multi-buffer vectorization (`~5x-7x` faster per core on AVX2 CPUs without `SHA-NI`).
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
