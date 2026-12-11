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

/// Pure-Rust FIPS 180-4 SHA-256 digest.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let mut offset = 0usize;
    while offset + 64 <= data.len() {
        let block: &[u8; 64] = data[offset..offset + 64].try_into().unwrap();
        sha256_compress(&mut state, block);
        offset += 64;
    }

    let rem = data.len() - offset;
    let mut pad = [0u8; 128];
    pad[..rem].copy_from_slice(&data[offset..]);
    pad[rem] = 0x80;

    let total_bits = (data.len() as u64).wrapping_mul(8);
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
