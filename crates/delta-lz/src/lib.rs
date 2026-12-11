// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! FlashStream Layer 2: Sampled Shannon Entropy Gate, Odess Similarity Sketch,
//! Fine-Grained Byte/Block Delta Codec, and Fast Pure-Rust LZ4-style Block Codec.

use std::collections::HashMap;

/// Representation chosen for a reduced chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PayloadKind {
    Raw,
    LzCompressed,
    DeltaCompressed { base_id: u32 },
    DeltaThenLz { base_id: u32 },
}

/// Output of the Layer 2 reduction pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct ReducedChunk {
    pub kind: PayloadKind,
    pub payload: Vec<u8>,
    pub original_len: usize,
    pub entropy: f32,
    pub sketch: [u64; 3],
}

// ---------------------------------------------------------------------------
// 1. Sampled Shannon Entropy Gate
// ---------------------------------------------------------------------------

const ENTROPY_SAMPLE_LIMIT: usize = 4096;

/// Compute Shannon entropy H in [0.0, 8.0] bits/byte over up to 4096 sampled bytes.
pub fn estimate_entropy(data: &[u8]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }

    let mut counts = [0u32; 256];
    let sample_count: usize;

    if data.len() <= ENTROPY_SAMPLE_LIMIT {
        sample_count = data.len();
        for &b in data {
            counts[b as usize] += 1;
        }
    } else {
        sample_count = ENTROPY_SAMPLE_LIMIT;
        let len = data.len();
        for i in 0..ENTROPY_SAMPLE_LIMIT {
            let idx = (i * len) / ENTROPY_SAMPLE_LIMIT;
            counts[data[idx] as usize] += 1;
        }
    }

    let inv_n = 1.0_f64 / (sample_count as f64);
    let mut h = 0.0_f64;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) * inv_n;
            h -= p * p.log2();
        }
    }

    if h <= 0.0 {
        0.0
    } else if h >= 8.0 {
        8.0
    } else {
        h as f32
    }
}

// ---------------------------------------------------------------------------
// 2. Odess-style Super-Feature Similarity Sketch
// ---------------------------------------------------------------------------

const GEAR_TABLE: [u64; 256] = generate_gear_table();

const fn generate_gear_table() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut i = 0;
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    while i < 256 {
        // SplitMix64 step for deterministic, well-distributed Gear constants
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        table[i] = z;
        i += 1;
    }
    table
}

const TRANSFORM_A: [u64; 12] = [
    0xD6E8_FEB8_6659_FD93,
    0xA5A3_564E_27F8_862D,
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
    0xC6A4_A793_5BD1_E995,
    0xE703_7ED1_A0B4_28DB,
    0x8EBC_6AF0_9C88_C6E3,
    0x5899_65CC_7537_4CC3,
    0x1D8E_4E27_C47D_124F,
    0xEB44_ACC5_A57F_9A31,
    0xF398_B43D_2B71_C917,
];

const TRANSFORM_B: [u64; 12] = [
    0x243F_6A88_85A3_08D3,
    0x1319_8A2E_0370_7344,
    0xA409_3822_299F_31D0,
    0x082E_FA98_EC4E_6C89,
    0x4528_21E6_38D0_1377,
    0xBE54_66CF_34E9_0C6C,
    0xC0AC_29B7_C97C_50DD,
    0x3F84_D5B5_B547_0917,
    0x9216_D5D9_8979_FB1B,
    0xD131_0BA6_98DF_B5AC,
    0x2FFD_72DB_D01A_DFB7,
    0xB8E1_AFED_6A26_7E96,
];

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Compute an Odess-style 3-super-feature similarity sketch over `data`.
pub fn compute_sketch(data: &[u8]) -> [u64; 3] {
    if data.is_empty() {
        return [0, 0, 0];
    }

    let mut mins = [u64::MAX; 12];
    let mut fp: u64 = 0;
    let mut sampled = false;

    // Sample rolling hashes at 1/32 rate for chunks >= 128 bytes; every byte for tiny chunks.
    let mask: u64 = if data.len() >= 128 { 0x1F } else { 0 };

    for &b in data {
        fp = (fp << 1).wrapping_add(GEAR_TABLE[b as usize]);
        if (fp & mask) == 0 {
            sampled = true;
            for j in 0..12 {
                let val = fp.wrapping_mul(TRANSFORM_A[j]).wrapping_add(TRANSFORM_B[j]);
                if val < mins[j] {
                    mins[j] = val;
                }
            }
        }
    }

    if !sampled {
        for j in 0..12 {
            mins[j] = fp.wrapping_mul(TRANSFORM_A[j]).wrapping_add(TRANSFORM_B[j]);
        }
    }

    let mut sketch = [0u64; 3];
    for s in 0..3 {
        let base = s * 4;
        let mut h = 0x517C_C1B7_2722_0A95_u64;
        for k in 0..4 {
            h = mix64(h ^ mins[base + k]);
        }
        sketch[s] = h;
    }
    sketch
}

/// Index mapping Odess super-features to base chunk IDs.
#[derive(Debug, Clone, Default)]
pub struct SimilarityIndex {
    tables: [HashMap<u64, u32>; 3],
}

impl SimilarityIndex {
    pub fn new() -> Self {
        Self {
            tables: [HashMap::new(), HashMap::new(), HashMap::new()],
        }
    }

    /// Insert a base chunk's 3 super-features into the index.
    pub fn insert(&mut self, base_id: u32, sketch: [u64; 3]) {
        for i in 0..3 {
            self.tables[i].insert(sketch[i], base_id);
        }
    }

    /// Find a similar base chunk ID sharing at least one super-feature.
    pub fn find_similar(&self, sketch: &[u64; 3]) -> Option<u32> {
        let mut hits = [None; 3];
        for i in 0..3 {
            hits[i] = self.tables[i].get(&sketch[i]).copied();
        }
        // Prefer a base_id that matches >= 2 super-features if available.
        if let Some(a) = hits[0] {
            if hits[1] == Some(a) || hits[2] == Some(a) {
                return Some(a);
            }
        }
        if let Some(b) = hits[1] {
            if hits[2] == Some(b) {
                return Some(b);
            }
        }
        hits[0].or(hits[1]).or(hits[2])
    }
}

// ---------------------------------------------------------------------------
// 3. Varint Helpers (for Delta & DeltaThenLz headers)
// ---------------------------------------------------------------------------

#[inline]
fn write_varint(out: &mut Vec<u8>, mut val: usize) {
    while val >= 0x80 {
        out.push(((val as u8) & 0x7F) | 0x80);
        val >>= 7;
    }
    out.push(val as u8);
}

#[inline]
fn read_varint(input: &[u8], pos: &mut usize) -> Result<usize, String> {
    let mut result: usize = 0;
    let mut shift: u32 = 0;
    loop {
        if *pos >= input.len() {
            return Err("unexpected EOF while reading varint".to_string());
        }
        let byte = input[*pos];
        *pos += 1;
        let low = (byte & 0x7F) as usize;
        if shift >= usize::BITS || (low.checked_shl(shift).is_none()) {
            return Err("varint overflow".to_string());
        }
        result |= low << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

// ---------------------------------------------------------------------------
// 4. Fine-Grained Byte/Block Delta Codec
// ---------------------------------------------------------------------------

const DELTA_MIN_MATCH: usize = 8;

#[inline(always)]
fn hash8(v: u64, shift: u32) -> usize {
    (v.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize
}

#[inline]
fn emit_delta_insert(out: &mut Vec<u8>, lit: &[u8]) {
    if lit.is_empty() {
        return;
    }
    if lit.len() <= 127 {
        out.push((lit.len() - 1) as u8);
    } else {
        out.push(0x7F);
        write_varint(out, lit.len());
    }
    out.extend_from_slice(lit);
}

#[inline]
fn emit_delta_copy(out: &mut Vec<u8>, offset: usize, len: usize) {
    debug_assert!(len >= DELTA_MIN_MATCH);
    let adj = len - DELTA_MIN_MATCH;
    if adj < 127 {
        out.push(0x80 | (adj as u8));
    } else {
        out.push(0xFF);
        write_varint(out, len);
    }
    write_varint(out, offset);
}

/// Encode `target` as copy/insert opcodes relative to `base`.
pub fn encode_delta(base: &[u8], target: &[u8]) -> Vec<u8> {
    if target.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(target.len() / 8 + 32);
    if base.len() < DELTA_MIN_MATCH || target.len() < DELTA_MIN_MATCH {
        emit_delta_insert(&mut out, target);
        return out;
    }

    // Build hash index over 8-byte windows of `base`.
    let step = if base.len() <= 65536 {
        1
    } else {
        (base.len() / 65536).max(1)
    };
    let entries = (base.len() / step).max(1);
    let table_len = (entries * 2).next_power_of_two().clamp(256, 1 << 18);
    let shift = 64 - table_len.trailing_zeros();
    let mut table = vec![u32::MAX; table_len];

    let mut b_pos = 0;
    let b_limit = base.len() - DELTA_MIN_MATCH;
    while b_pos <= b_limit {
        let v = u64::from_le_bytes(base[b_pos..b_pos + 8].try_into().unwrap());
        let h = hash8(v, shift);
        table[h] = b_pos as u32;
        b_pos += step;
    }

    let mut t_pos = 0;
    let mut lit_start = 0;
    let t_limit = target.len() - DELTA_MIN_MATCH;

    while t_pos <= t_limit {
        let v = u64::from_le_bytes(target[t_pos..t_pos + 8].try_into().unwrap());
        let h = hash8(v, shift);
        let cand = table[h];
        if cand != u32::MAX {
            let mut base_off = cand as usize;
            let cand_v = u64::from_le_bytes(base[base_off..base_off + 8].try_into().unwrap());
            if cand_v == v {
                // Extend backward into pending literals if possible.
                let mut cur_t = t_pos;
                while base_off > 0 && cur_t > lit_start && base[base_off - 1] == target[cur_t - 1] {
                    base_off -= 1;
                    cur_t -= 1;
                }

                // Extend forward using 8-byte comparisons.
                let mut match_len = t_pos - cur_t + DELTA_MIN_MATCH;
                while cur_t + match_len + 8 <= target.len()
                    && base_off + match_len + 8 <= base.len()
                {
                    let a = u64::from_le_bytes(
                        base[base_off + match_len..base_off + match_len + 8]
                            .try_into()
                            .unwrap(),
                    );
                    let b = u64::from_le_bytes(
                        target[cur_t + match_len..cur_t + match_len + 8]
                            .try_into()
                            .unwrap(),
                    );
                    if a == b {
                        match_len += 8;
                    } else {
                        match_len += ((a ^ b).trailing_zeros() / 8) as usize;
                        break;
                    }
                }
                while cur_t + match_len < target.len()
                    && base_off + match_len < base.len()
                    && base[base_off + match_len] == target[cur_t + match_len]
                {
                    match_len += 1;
                }

                emit_delta_insert(&mut out, &target[lit_start..cur_t]);
                emit_delta_copy(&mut out, base_off, match_len);

                t_pos = cur_t + match_len;
                lit_start = t_pos;
                continue;
            }
        }
        t_pos += 1;
    }

    if lit_start < target.len() {
        emit_delta_insert(&mut out, &target[lit_start..]);
    }

    out
}

/// Decode a delta stream produced by `encode_delta` against `base`.
pub fn decode_delta(base: &[u8], delta: &[u8]) -> Result<Vec<u8>, String> {
    if delta.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::with_capacity(delta.len() * 2);
    let mut pos = 0;

    while pos < delta.len() {
        let tag = delta[pos];
        pos += 1;
        if (tag & 0x80) == 0 {
            // INSERT
            let len = if tag < 0x7F {
                (tag as usize) + 1
            } else {
                read_varint(delta, &mut pos)?
            };
            let end = pos
                .checked_add(len)
                .ok_or_else(|| "delta insert length overflow".to_string())?;
            if end > delta.len() {
                return Err("delta insert extends past end of delta buffer".to_string());
            }
            out.extend_from_slice(&delta[pos..end]);
            pos = end;
        } else {
            // COPY
            let small = tag & 0x7F;
            let len = if small < 0x7F {
                (small as usize) + DELTA_MIN_MATCH
            } else {
                read_varint(delta, &mut pos)?
            };
            let offset = read_varint(delta, &mut pos)?;
            let base_end = offset
                .checked_add(len)
                .ok_or_else(|| "delta copy offset+len overflow".to_string())?;
            if base_end > base.len() {
                return Err("delta copy extends past end of base buffer".to_string());
            }
            out.extend_from_slice(&base[offset..base_end]);
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// 5. Fast Pure-Rust LZ4-style Block Codec
// ---------------------------------------------------------------------------

const LZ_HASH_LOG: usize = 12;
const LZ_HASH_SIZE: usize = 1 << LZ_HASH_LOG;
const LZ_MIN_MATCH: usize = 4;
const LZ_LAST_LITERALS: usize = 5;
const LZ_MF_LIMIT: usize = 12;
const LZ_MAX_DISTANCE: usize = 65535;
const LZ_SKIP_TRIGGER: usize = 6;

#[inline(always)]
fn lz_hash4(v: u32) -> usize {
    (v.wrapping_mul(2654435761_u32) >> (32 - LZ_HASH_LOG)) as usize
}

#[inline]
fn write_lz_ext_len(out: &mut Vec<u8>, mut len: usize) {
    while len >= 255 {
        out.push(255);
        len -= 255;
    }
    out.push(len as u8);
}

#[inline]
fn read_lz_ext_len(input: &[u8], pos: &mut usize) -> Result<usize, String> {
    let mut total: usize = 0;
    loop {
        if *pos >= input.len() {
            return Err("unexpected EOF in LZ extended length".to_string());
        }
        let b = input[*pos];
        *pos += 1;
        total = total
            .checked_add(b as usize)
            .ok_or_else(|| "LZ length overflow".to_string())?;
        if b != 255 {
            return Ok(total);
        }
    }
}

/// Compress `data` using a fast LZ4-style block format.
pub fn compress_lz(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(data.len() + (data.len() / 255) + 16);

    if data.len() < LZ_MF_LIMIT {
        let lit_len = data.len();
        if lit_len >= 15 {
            out.push(0xF0);
            write_lz_ext_len(&mut out, lit_len - 15);
        } else {
            out.push((lit_len as u8) << 4);
        }
        out.extend_from_slice(data);
        return out;
    }

    let mut table = [0u32; LZ_HASH_SIZE];
    let mut anchor: usize = 0;
    let mut ip: usize = 1;
    let mf_limit = data.len() - LZ_MF_LIMIT;
    let match_limit = data.len() - LZ_LAST_LITERALS;

    // Seed position 0.
    let v0 = u32::from_le_bytes(data[0..4].try_into().unwrap());
    table[lz_hash4(v0)] = 0;

    'outer: while ip <= mf_limit {
        let mut step: usize = 1;
        let mut search_match_nb: usize = 1 << LZ_SKIP_TRIGGER;
        let mut cand: usize;

        loop {
            let v = u32::from_le_bytes(data[ip..ip + 4].try_into().unwrap());
            let h = lz_hash4(v);
            cand = table[h] as usize;
            table[h] = ip as u32;

            if cand < ip && (ip - cand) <= LZ_MAX_DISTANCE {
                let cv = u32::from_le_bytes(data[cand..cand + 4].try_into().unwrap());
                if cv == v {
                    break;
                }
            }

            ip += step;
            step = search_match_nb >> LZ_SKIP_TRIGGER;
            search_match_nb += 1;
            if ip > mf_limit {
                break 'outer;
            }
        }

        // Extend match backward into literals when possible.
        while ip > anchor && cand > 0 && data[ip - 1] == data[cand - 1] {
            ip -= 1;
            cand -= 1;
        }

        let mut offset = ip - cand;

        // Emit token + literal length + literals.
        let lit_len = ip - anchor;
        let mut token_idx = out.len();
        out.push(0);
        if lit_len >= 15 {
            out[token_idx] = 0xF0;
            write_lz_ext_len(&mut out, lit_len - 15);
        } else {
            out[token_idx] = (lit_len as u8) << 4;
        }
        out.extend_from_slice(&data[anchor..ip]);

        // Encode matches (including consecutive matches if any).
        loop {
            out.extend_from_slice(&(offset as u16).to_le_bytes());

            // Extend match forward.
            let mut match_end = ip + LZ_MIN_MATCH;
            let mut cand_end = cand + LZ_MIN_MATCH;

            while match_end + 8 <= match_limit {
                let a = u64::from_le_bytes(data[match_end..match_end + 8].try_into().unwrap());
                let b = u64::from_le_bytes(data[cand_end..cand_end + 8].try_into().unwrap());
                if a == b {
                    match_end += 8;
                    cand_end += 8;
                } else {
                    let common = ((a ^ b).trailing_zeros() / 8) as usize;
                    match_end += common;
                    break;
                }
            }
            while match_end < match_limit && data[match_end] == data[cand_end] {
                match_end += 1;
                cand_end += 1;
            }

            let match_len_adj = (match_end - ip) - LZ_MIN_MATCH;
            if match_len_adj >= 15 {
                out[token_idx] |= 0x0F;
                write_lz_ext_len(&mut out, match_len_adj - 15);
            } else {
                out[token_idx] |= match_len_adj as u8;
            }

            ip = match_end;
            anchor = ip;
            if ip > mf_limit {
                break 'outer;
            }

            // Fill table at ip - 2 for better future matches.
            let v_prev = u32::from_le_bytes(data[ip - 2..ip + 2].try_into().unwrap());
            table[lz_hash4(v_prev)] = (ip - 2) as u32;

            // Check immediate next match at ip.
            let v_next = u32::from_le_bytes(data[ip..ip + 4].try_into().unwrap());
            let h_next = lz_hash4(v_next);
            let next_cand = table[h_next] as usize;
            table[h_next] = ip as u32;
            if next_cand < ip && (ip - next_cand) <= LZ_MAX_DISTANCE {
                let cv_next = u32::from_le_bytes(data[next_cand..next_cand + 4].try_into().unwrap());
                if cv_next == v_next {
                    token_idx = out.len();
                    out.push(0);
                    cand = next_cand;
                    offset = ip - cand;
                    continue;
                }
            }
            break;
        }

        ip += 1;
    }

    // Emit trailing literals.
    let last_lits = data.len() - anchor;
    if last_lits >= 15 {
        out.push(0xF0);
        write_lz_ext_len(&mut out, last_lits - 15);
    } else {
        out.push((last_lits as u8) << 4);
    }
    out.extend_from_slice(&data[anchor..]);

    out
}

/// Decompress an LZ4-style block produced by `compress_lz`.
pub fn decompress_lz(compressed: &[u8], original_len: usize) -> Result<Vec<u8>, String> {
    if original_len == 0 {
        if compressed.is_empty() {
            return Ok(Vec::new());
        }
        return Err("non-empty compressed payload for zero-length output".to_string());
    }

    let mut out = Vec::with_capacity(original_len);
    let mut src = 0;

    while src < compressed.len() {
        let token = compressed[src];
        src += 1;

        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            lit_len = lit_len
                .checked_add(read_lz_ext_len(compressed, &mut src)?)
                .ok_or_else(|| "LZ literal length overflow".to_string())?;
        }

        let lit_end = src
            .checked_add(lit_len)
            .ok_or_else(|| "LZ literal end overflow".to_string())?;
        if lit_end > compressed.len() {
            return Err("LZ literal extends past compressed buffer".to_string());
        }
        if out.len() + lit_len > original_len {
            return Err("LZ literal exceeds original_len".to_string());
        }
        out.extend_from_slice(&compressed[src..lit_end]);
        src = lit_end;

        if src == compressed.len() {
            break;
        }

        if src + 2 > compressed.len() {
            return Err("LZ truncated match offset".to_string());
        }
        let offset = u16::from_le_bytes([compressed[src], compressed[src + 1]]) as usize;
        src += 2;

        if offset == 0 || offset > out.len() {
            return Err("LZ invalid match offset".to_string());
        }

        let mut match_len = (token & 0x0F) as usize + LZ_MIN_MATCH;
        if (token & 0x0F) == 15 {
            match_len = match_len
                .checked_add(read_lz_ext_len(compressed, &mut src)?)
                .ok_or_else(|| "LZ match length overflow".to_string())?;
        }

        if out.len() + match_len > original_len {
            return Err("LZ match exceeds original_len".to_string());
        }

        let start = out.len() - offset;
        if offset >= match_len {
            out.extend_from_within(start..start + match_len);
        } else {
            // Overlapping copy: double the copied region until match_len is satisfied.
            let mut copied = offset;
            out.extend_from_within(start..start + offset);
            while copied < match_len {
                let step = copied.min(match_len - copied);
                let cur_start = out.len() - copied;
                out.extend_from_within(cur_start..cur_start + step);
                copied += step;
            }
        }
    }

    if out.len() != original_len {
        return Err(format!(
            "LZ decompressed length mismatch: got {}, expected {}",
            out.len(),
            original_len
        ));
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// 6. Unified Pipeline
// ---------------------------------------------------------------------------

/// Reduce a chunk by selecting the smallest representation among
/// Raw, LzCompressed, DeltaCompressed, and DeltaThenLz, never expanding past `data.len()`.
pub fn reduce_chunk(
    data: &[u8],
    base_lookup: Option<(u32, &[u8])>,
    entropy_threshold: f32,
) -> ReducedChunk {
    let entropy = estimate_entropy(data);
    let sketch = compute_sketch(data);
    let original_len = data.len();

    if data.is_empty() {
        return ReducedChunk {
            kind: PayloadKind::Raw,
            payload: Vec::new(),
            original_len: 0,
            entropy,
            sketch,
        };
    }

    // Entropy gate: if high entropy and no delta base applies, bypass compression immediately.
    if base_lookup.is_none() && entropy > entropy_threshold {
        return ReducedChunk {
            kind: PayloadKind::Raw,
            payload: data.to_vec(),
            original_len,
            entropy,
            sketch,
        };
    }

    let mut best_kind = PayloadKind::Raw;
    let mut best_payload: Option<Vec<u8>> = None;
    let mut best_len = data.len();

    if entropy <= entropy_threshold {
        let lz = compress_lz(data);
        if lz.len() < best_len {
            best_len = lz.len();
            best_kind = PayloadKind::LzCompressed;
            best_payload = Some(lz);
        }
    }

    if let Some((base_id, base)) = base_lookup {
        let delta = encode_delta(base, data);
        if delta.len() < best_len {
            best_len = delta.len();
            best_kind = PayloadKind::DeltaCompressed { base_id };
            best_payload = Some(delta.clone());
        }

        if !delta.is_empty() {
            let delta_lz = compress_lz(&delta);
            let mut framed = Vec::with_capacity(5 + delta_lz.len());
            write_varint(&mut framed, delta.len());
            framed.extend_from_slice(&delta_lz);
            if framed.len() < best_len {
                best_kind = PayloadKind::DeltaThenLz { base_id };
                best_payload = Some(framed);
            }
        }
    }

    let payload = best_payload.unwrap_or_else(|| data.to_vec());
    ReducedChunk {
        kind: best_kind,
        payload,
        original_len,
        entropy,
        sketch,
    }
}

/// Restore a chunk from its `PayloadKind` and payload bytes.
pub fn restore_chunk(
    kind: PayloadKind,
    payload: &[u8],
    original_len: usize,
    base_data: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    match kind {
        PayloadKind::Raw => {
            if payload.len() != original_len {
                return Err(format!(
                    "Raw payload length mismatch: got {}, expected {}",
                    payload.len(),
                    original_len
                ));
            }
            Ok(payload.to_vec())
        }
        PayloadKind::LzCompressed => decompress_lz(payload, original_len),
        PayloadKind::DeltaCompressed { .. } => {
            let base = base_data
                .ok_or_else(|| "missing base_data for DeltaCompressed".to_string())?;
            let out = decode_delta(base, payload)?;
            if out.len() != original_len {
                return Err(format!(
                    "DeltaCompressed restored length mismatch: got {}, expected {}",
                    out.len(),
                    original_len
                ));
            }
            Ok(out)
        }
        PayloadKind::DeltaThenLz { .. } => {
            let base =
                base_data.ok_or_else(|| "missing base_data for DeltaThenLz".to_string())?;
            let mut pos = 0;
            let delta_len = read_varint(payload, &mut pos)?;
            let delta = decompress_lz(&payload[pos..], delta_len)?;
            let out = decode_delta(base, &delta)?;
            if out.len() != original_len {
                return Err(format!(
                    "DeltaThenLz restored length mismatch: got {}, expected {}",
                    out.len(),
                    original_len
                ));
            }
            Ok(out)
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn make_pseudo_random(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let v = xorshift64(&mut state).to_le_bytes();
            let take = (len - out.len()).min(8);
            out.extend_from_slice(&v[..take]);
        }
        out
    }

    fn make_source_code_buffer(len: usize) -> Vec<u8> {
        let sample = b"pub fn process_chunk(input: &[u8], threshold: f32) -> Result<Vec<u8>, String> {\n\
            let mut buffer = Vec::with_capacity(input.len());\n\
            if input.is_empty() { return Ok(buffer); }\n\
            for (idx, chunk) in input.chunks(64).enumerate() {\n\
                let hash = idx.wrapping_mul(0x9E37_79B9);\n\
                buffer.extend_from_slice(chunk);\n\
                if hash & 1 == 0 { buffer.push(b'\\n'); }\n\
            }\n\
            Ok(buffer)\n\
        }\n";
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let take = (len - out.len()).min(sample.len());
            out.extend_from_slice(&sample[..take]);
        }
        out
    }

    #[test]
    fn test_empty_one_byte_and_edge_buffers() {
        for buf in [
            vec![],
            vec![0x42],
            vec![0x00; 17],
            vec![0xAA; 4096],
            b"short".to_vec(),
            b"abcabcabcabc".to_vec(),
        ] {
            let reduced = reduce_chunk(&buf, None, 7.65);
            assert!(reduced.payload.len() <= buf.len());
            let restored = restore_chunk(reduced.kind, &reduced.payload, reduced.original_len, None)
                .expect("restore failed");
            assert_eq!(restored, buf);

            let lz = compress_lz(&buf);
            let lz_dec = decompress_lz(&lz, buf.len()).expect("lz decompress failed");
            assert_eq!(lz_dec, buf);

            let delta = encode_delta(&buf, &buf);
            let delta_dec = decode_delta(&buf, &delta).expect("delta decode failed");
            assert_eq!(delta_dec, buf);
        }

        assert_eq!(estimate_entropy(&[]), 0.0);
        assert_eq!(estimate_entropy(&[0x7F; 1024]), 0.0);
        assert_eq!(compute_sketch(&[]), [0, 0, 0]);
    }

    #[test]
    fn test_high_entropy_raw_bypass_zero_expansion() {
        let rand_buf = make_pseudo_random(64 * 1024, 0xDEAD_BEEF_CAFE_BABE);
        let h = estimate_entropy(&rand_buf);
        assert!(h > 7.65, "expected high entropy > 7.65, got {}", h);

        let reduced = reduce_chunk(&rand_buf, None, 7.65);
        assert_eq!(reduced.kind, PayloadKind::Raw);
        assert_eq!(reduced.payload.len(), rand_buf.len());
        assert_eq!(reduced.payload, rand_buf);

        let restored = restore_chunk(reduced.kind, &reduced.payload, reduced.original_len, None)
            .expect("raw restore failed");
        assert_eq!(restored, rand_buf);
    }

    #[test]
    fn test_similar_16kb_chunk_sketch_and_tiny_delta() {
        let base = make_pseudo_random(16 * 1024, 0x1234_5678_9ABC_DEF0);
        let mut target = base.clone();

        // Mutate ~3% (490 bytes) across 3 regions + insert 13 bytes.
        for i in 500..700 {
            target[i] ^= 0x5A;
        }
        for i in 5000..5150 {
            target[i] = target[i].wrapping_add(17);
        }
        for i in 12000..12140 {
            target[i] = 0xFF;
        }
        target.splice(8192..8192, [0x11; 13]);

        let base_sketch = compute_sketch(&base);
        let target_sketch = compute_sketch(&target);

        let mut index = SimilarityIndex::new();
        index.insert(42, base_sketch);
        assert_eq!(index.find_similar(&target_sketch), Some(42));

        let delta = encode_delta(&base, &target);
        assert!(
            delta.len() < 1024,
            "expected tiny delta < 1024 bytes for 97%-similar 16KB chunk, got {}",
            delta.len()
        );

        let decoded = decode_delta(&base, &delta).expect("decode_delta failed");
        assert_eq!(decoded, target);

        let reduced = reduce_chunk(&target, Some((42, &base)), 7.65);
        assert!(
            matches!(
                reduced.kind,
                PayloadKind::DeltaCompressed { base_id: 42 }
                    | PayloadKind::DeltaThenLz { base_id: 42 }
            ),
            "expected delta kind, got {:?}",
            reduced.kind
        );
        assert!(reduced.payload.len() < 1024);

        let restored = restore_chunk(
            reduced.kind,
            &reduced.payload,
            reduced.original_len,
            Some(&base),
        )
        .expect("restore_chunk failed");
        assert_eq!(restored, target);
    }

    #[test]
    fn test_source_code_compression_ratio_and_throughput() {
        let buf = make_source_code_buffer(4 * 1024 * 1024);
        let h = estimate_entropy(&buf);
        assert!(h < 6.0, "source code entropy should be < 6.0, got {}", h);

        // Warmup
        let _ = compress_lz(&buf[..65536]);

        let t0 = Instant::now();
        let compressed = compress_lz(&buf);
        let comp_elapsed = t0.elapsed().as_secs_f64();

        let ratio = (buf.len() as f64) / (compressed.len() as f64);
        let comp_gb_s = (buf.len() as f64) / (1024.0 * 1024.0 * 1024.0) / comp_elapsed;

        let t1 = Instant::now();
        let decompressed = decompress_lz(&compressed, buf.len()).expect("lz decompress failed");
        let decomp_elapsed = t1.elapsed().as_secs_f64();
        let decomp_gb_s = (buf.len() as f64) / (1024.0 * 1024.0 * 1024.0) / decomp_elapsed;

        assert_eq!(decompressed, buf);
        assert!(
            ratio > 3.0,
            "expected source-code compression ratio > 3.0, got {:.2}",
            ratio
        );

        println!(
            "[delta-lz bench] source 4MB: ratio={:.2}x ({} -> {} bytes), comp={:.3} GB/s, decomp={:.3} GB/s",
            ratio,
            buf.len(),
            compressed.len(),
            comp_gb_s,
            decomp_gb_s
        );
    }

    #[test]
    fn test_corrupt_inputs_return_err_without_panic() {
        assert!(decompress_lz(&[0xFF], 100).is_err());
        assert!(decompress_lz(&[0x10, 0xAA, 0x00, 0x00], 10).is_err());
        assert!(decode_delta(b"abc", &[0x80, 0x00]).is_err());
        assert!(decode_delta(b"abc", &[0x05, 0x01, 0x02]).is_err());
        assert!(restore_chunk(
            PayloadKind::DeltaCompressed { base_id: 1 },
            b"x",
            1,
            None
        )
        .is_err());
        assert!(restore_chunk(
            PayloadKind::DeltaThenLz { base_id: 1 },
            b"x",
            1,
            None
        )
        .is_err());
    }
}
