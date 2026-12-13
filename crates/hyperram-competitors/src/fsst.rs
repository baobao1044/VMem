// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `FsstSymbolColumn`: Fast Static Symbol Table String Compression (PVLDB '20, Boncz, Neumann & Viktorov),
//! as deployed in DuckDB, BtrBlocks, Vortex, and Lance.
//!
//! ### Faithful PVLDB '20 Architecture
//! 1. **Bottom-Up Symbol Table Construction (`<= 255` 1..8-Byte Symbols + Escape `0xFF`)**:
//!    Trains a static symbol table (`codes 0..255`, reserving `0xFF` = `FSST_ESCAPE_CODE` + 1 raw byte)
//!    via multi-round bottom-up symbol-pair coalescing scored by byte-saving gain `freq * (len - 1)`.
//! 2. **Branchless 8-Byte Word-Store Decompression (`Algorithm 1`, PVLDB '20)**:
//!    Packs each symbol (`1..=8` bytes) into a little-endian `u64` word (`symbols_u64[256]`) +
//!    `symbol_lens[256]`. Decompression blasts unaligned 8-byte `u64` stores directly into an
//!    8-byte-padded L1d scratch arena (`ptr::write_unaligned` + `pos += symbol_lens[code]`),
//!    decoding `1..8` bytes per single instruction without per-byte branching.
//! 3. **DuckDB Vector-Batch Scan Operators (`1024` Strings/Vector)**:
//!    Executes `count_eq`, `count_prefix` (`LIKE 'prefix%'`), and filter-pushed-down
//!    `groupby_filtered_sum_u32` with an open-addressed zero-per-row-alloc FNV-1a byte-arena hash table.

use std::ptr;

pub const FSST_ESCAPE_CODE: u8 = 0xFF;
pub const FSST_MAX_SYMBOLS: usize = 255;
pub const FSST_VECTOR_BATCH: usize = 1024;
const FSST_SAMPLE_MAX_BYTES: usize = 32 * 1024;
const FSST_TRAIN_ROUNDS: usize = 4;

#[derive(Clone, Copy, Default)]
struct CandidateSym {
    bytes: u64,
    len: u8,
}

/// Static 255-entry (`1..=8` byte) symbol table + `0xFF` escape code (PVLDB '20).
#[derive(Clone, Debug)]
pub struct FsstSymbolTable {
    pub symbols_u64: [u64; 256],
    pub symbol_lens: [u8; 256],
    pub num_symbols: usize,
    /// Per-first-byte range `(start, end)` into `enc_order` (sorted longest-first for greedy $O(1)$ match).
    first_byte_span: [(u16, u16); 256],
    /// `(symbol_u64, mask_u64, len_u8, code_u8)` ordered by `(first_byte, descending len)`.
    enc_entries: Vec<(u64, u64, u8, u8)>,
    /// Fast direct lookup for single-byte symbols (`0xFF` if unmapped -> requires `0xFF` escape).
    single_byte_code: [u8; 256],
}

#[inline]
fn pack_sym_u64(slice: &[u8]) -> u64 {
    debug_assert!(!slice.is_empty() && slice.len() <= 8);
    let mut buf = [0u8; 8];
    buf[..slice.len()].copy_from_slice(slice);
    u64::from_le_bytes(buf)
}

#[inline]
fn len_mask_u64(len: u8) -> u64 {
    if len >= 8 {
        u64::MAX
    } else {
        (1u64 << (len as u32 * 8)) - 1
    }
}

impl FsstSymbolTable {
    /// Trains a PVLDB '20 255-symbol table over sampled byte slices in `4` bottom-up coalescing rounds.
    pub fn train(samples: &[&[u8]]) -> Self {
        // Collect active single-byte alphabet present in `samples`
        let mut byte_freq = [0u32; 256];
        for s in samples {
            for &b in *s {
                byte_freq[b as usize] = byte_freq[b as usize].saturating_add(1);
            }
        }

        // Seed round-0 table with up to 255 most frequent single-byte symbols
        let mut active: Vec<CandidateSym> = Vec::with_capacity(FSST_MAX_SYMBOLS);
        let mut byte_order: Vec<(u32, u8)> = (0..=255u8)
            .filter(|&b| byte_freq[b as usize] > 0)
            .map(|b| (byte_freq[b as usize], b))
            .collect();
        byte_order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, b) in byte_order.iter().take(FSST_MAX_SYMBOLS) {
            active.push(CandidateSym {
                bytes: b as u64,
                len: 1,
            });
        }

        if samples.is_empty() || active.is_empty() {
            return Self::from_candidates(&active);
        }

        // Bottom-up symbol-pair coalescing rounds (PVLDB '20 Section 4.1)
        let mut pair_counts = Vec::<((u16, u16), u32)>::new();
        for round in 0..FSST_TRAIN_ROUNDS {
            let tbl = Self::from_candidates(&active);
            let n_sym = tbl.num_symbols;
            let mut cnt1 = vec![0u32; n_sym];
            // Compact flat `256 x 256` pair frequency matrix (`256 KiB` -> L2 cache resident!)
            let mut cnt2 = vec![0u32; 256 * 256];

            for s in samples {
                let bytes = *s;
                let mut pos = 0usize;
                let mut prev_sym: Option<usize> = None;
                while pos < bytes.len() {
                    if let Some((code, slen)) = tbl.find_longest_symbol(&bytes[pos..]) {
                        let c = code as usize;
                        cnt1[c] = cnt1[c].saturating_add(1);
                        if let Some(p) = prev_sym {
                            cnt2[p * 256 + c] = cnt2[p * 256 + c].saturating_add(1);
                        }
                        prev_sym = Some(c);
                        pos += slen;
                    } else {
                        // Unmapped byte (escape): promote single byte for next round
                        prev_sym = None;
                        pos += 1;
                    }
                }
            }

            // Score existing symbols + concatenated pairs (`len(a) + len(b) <= 8`)
            // Dedup by `(len, masked_u64)` keeping max gain.
            let mut scored: Vec<(u64, u8, u64)> = Vec::with_capacity(1024);

            // Always allow single bytes with gain = `freq * 1` (since unmapped single bytes cost 2B escape!)
            for &(freq, b) in byte_order.iter().take(128) {
                scored.push((freq as u64, 1, b as u64));
            }
            for c in 0..n_sym {
                let f = cnt1[c] as u64;
                if f > 0 {
                    let l = tbl.symbol_lens[c];
                    let w = tbl.symbols_u64[c] & len_mask_u64(l);
                    // Multi-byte symbol of len `L` saves `(L - 1)` bytes over single-byte codes (or `2L - 1` over escapes)
                    let gain = f * (l as u64);
                    scored.push((gain, l, w));
                }
            }

            pair_counts.clear();
            let min_pair_freq = if round == 0 { 2 } else { 3 };
            for p in 0..n_sym {
                let lp = tbl.symbol_lens[p];
                if lp >= 8 {
                    continue;
                }
                let row = &cnt2[p * 256..p * 256 + n_sym];
                for (c, &f) in row.iter().enumerate() {
                    if f >= min_pair_freq {
                        let lc = tbl.symbol_lens[c];
                        let merged_len = (lp + lc).min(8);
                        if merged_len > lp {
                            pair_counts.push(((p as u16, c as u16), f));
                        }
                    }
                }
            }

            for &((p, c), f) in &pair_counts {
                let p = p as usize;
                let c = c as usize;
                let lp = tbl.symbol_lens[p];
                let lc = tbl.symbol_lens[c];
                let merged_len = (lp + lc).min(8);
                let take_c = merged_len - lp;
                let wp = tbl.symbols_u64[p] & len_mask_u64(lp);
                let wc = tbl.symbols_u64[c] & len_mask_u64(take_c);
                let merged_w = wp | (wc << (lp as u32 * 8));
                let gain = (f as u64) * (merged_len as u64);
                scored.push((gain, merged_len, merged_w));
            }

            // Deduplicate `(len, word)` keeping maximum gain
            scored.sort_unstable_by(|a, b| {
                a.1.cmp(&b.1)
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| b.0.cmp(&a.0))
            });
            let mut unique: Vec<(u64, u8, u64)> = Vec::with_capacity(scored.len());
            for item in scored {
                if let Some(last) = unique.last() {
                    if last.1 == item.1 && last.2 == item.2 {
                        continue;
                    }
                }
                unique.push(item);
            }
            unique.sort_unstable_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| a.2.cmp(&b.2))
            });

            active.clear();
            for &(_, l, w) in unique.iter().take(FSST_MAX_SYMBOLS) {
                active.push(CandidateSym { bytes: w, len: l });
            }
        }

        Self::from_candidates(&active)
    }

    fn from_candidates(cands: &[CandidateSym]) -> Self {
        let count = cands.len().min(FSST_MAX_SYMBOLS);
        let mut symbols_u64 = [0u64; 256];
        let mut symbol_lens = [0u8; 256];
        let mut single_byte_code = [FSST_ESCAPE_CODE; 256];

        let mut bucketed: Vec<(u8, u8, u64, u8)> = Vec::with_capacity(count);
        for (code, sym) in cands.iter().take(count).enumerate() {
            let l = sym.len.clamp(1, 8);
            let w = sym.bytes & len_mask_u64(l);
            symbols_u64[code] = w;
            symbol_lens[code] = l;
            let first = (w & 0xFF) as u8;
            if l == 1 && single_byte_code[first as usize] == FSST_ESCAPE_CODE {
                single_byte_code[first as usize] = code as u8;
            }
            bucketed.push((first, l, w, code as u8));
        }

        // Sort by `(first_byte ASC, len DESC, code ASC)` for greedy longest-match encoding
        bucketed.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.3.cmp(&b.3))
        });

        let mut first_byte_span = [(0u16, 0u16); 256];
        let mut enc_entries = Vec::with_capacity(bucketed.len());
        let mut i = 0usize;
        while i < bucketed.len() {
            let fb = bucketed[i].0;
            let start = enc_entries.len() as u16;
            while i < bucketed.len() && bucketed[i].0 == fb {
                let (_, l, w, code) = bucketed[i];
                if l >= 2 {
                    enc_entries.push((w, len_mask_u64(l), l, code));
                }
                i += 1;
            }
            let end = enc_entries.len() as u16;
            first_byte_span[fb as usize] = (start, end);
        }

        Self {
            symbols_u64,
            symbol_lens,
            num_symbols: count,
            first_byte_span,
            enc_entries,
            single_byte_code,
        }
    }

    /// Finds the longest matching symbol (`1..=8` bytes) at the start of `src`.
    #[inline]
    pub fn find_longest_symbol(&self, src: &[u8]) -> Option<(u8, usize)> {
        if src.is_empty() {
            return None;
        }
        let b0 = src[0];
        let rem = src.len();
        if rem >= 2 {
            let (s, e) = self.first_byte_span[b0 as usize];
            if s < e {
                let word = if rem >= 8 {
                    unsafe { ptr::read_unaligned(src.as_ptr() as *const u64) }.to_le()
                } else {
                    pack_sym_u64(src)
                };
                for &(sym_w, mask, slen, code) in &self.enc_entries[s as usize..e as usize] {
                    if (slen as usize) <= rem && (word & mask) == sym_w {
                        return Some((code, slen as usize));
                    }
                }
            }
        }
        let sb = self.single_byte_code[b0 as usize];
        if sb != FSST_ESCAPE_CODE {
            Some((sb, 1))
        } else {
            None
        }
    }

    /// Compresses `src` by appending FSST symbol/escape codes into `out`.
    #[inline]
    pub fn compress_append(&self, src: &[u8], out: &mut Vec<u8>) {
        let mut pos = 0usize;
        while pos < src.len() {
            if let Some((code, slen)) = self.find_longest_symbol(&src[pos..]) {
                out.push(code);
                pos += slen;
            } else {
                out.push(FSST_ESCAPE_CODE);
                out.push(src[pos]);
                pos += 1;
            }
        }
    }

    /// PVLDB '20 Algorithm 1: Branchless 8-byte unaligned `u64` word-store decompression!
    ///
    /// Caller guarantees `dst_slack.len() >= decoded_len + 8`. Returns exact `decoded_len`.
    #[inline(always)]
    pub fn decompress_row_unchecked_slack(&self, codes: &[u8], dst_slack: &mut [u8]) -> usize {
        let mut out_pos = 0usize;
        let mut i = 0usize;
        let n = codes.len();
        let dst_ptr = dst_slack.as_mut_ptr();

        while i < n {
            let c = unsafe { *codes.get_unchecked(i) };
            if c != FSST_ESCAPE_CODE {
                let sym = unsafe { *self.symbols_u64.get_unchecked(c as usize) }.to_le();
                let slen = unsafe { *self.symbol_lens.get_unchecked(c as usize) } as usize;
                debug_assert!(out_pos + 8 <= dst_slack.len());
                unsafe {
                    ptr::write_unaligned(dst_ptr.add(out_pos) as *mut u64, sym);
                }
                out_pos += slen;
                i += 1;
            } else {
                i += 1;
                if i < n {
                    unsafe {
                        *dst_ptr.add(out_pos) = *codes.get_unchecked(i);
                    }
                    out_pos += 1;
                    i += 1;
                }
            }
        }
        out_pos
    }

    /// Physical byte size of the static symbol table (`256 * 8 + 256 = 2,304` bytes).
    #[inline]
    pub const fn metadata_bytes(&self) -> usize {
        256 * 8 + 256
    }
}

#[inline]
fn fnv1a_hash64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = unsafe { ptr::read_unaligned(bytes.as_ptr().add(i) as *const u64) };
        h ^= w;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        i += 8;
    }
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        i += 1;
    }
    // Final avalanche mix
    h ^= h >> 33;
    h
}

#[derive(Clone, Copy, Default)]
struct ArenaHashSlot {
    hash: u64,
    group_id_plus1: u32,
}

/// Zero-per-row-allocation open-addressed byte-arena GroupBy accumulator for `FsstSymbolColumn`.
pub struct FsstGroupByMap {
    slots: Vec<ArenaHashSlot>,
    mask: usize,
    arena: Vec<u8>,
    key_spans: Vec<(u32, u32)>,
    counts: Vec<u64>,
    sums: Vec<u64>,
}

impl FsstGroupByMap {
    pub fn with_capacity(est_groups: usize) -> Self {
        let cap = (est_groups.max(32) * 2).next_power_of_two();
        Self {
            slots: vec![ArenaHashSlot::default(); cap],
            mask: cap - 1,
            arena: Vec::with_capacity(est_groups * 32),
            key_spans: Vec::with_capacity(est_groups),
            counts: Vec::with_capacity(est_groups),
            sums: Vec::with_capacity(est_groups),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.key_spans.is_empty()
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(64);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![ArenaHashSlot::default(); new_cap];
        for old in &self.slots {
            if old.group_id_plus1 != 0 {
                let mut idx = (old.hash as usize) & new_mask;
                while new_slots[idx].group_id_plus1 != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = *old;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    pub fn insert_add(&mut self, key: &[u8], add_count: u64, add_sum: u64) {
        if self.key_spans.len() * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        let h = fnv1a_hash64(key);
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.group_id_plus1 == 0 {
                let gid = self.key_spans.len() as u32;
                let off = self.arena.len() as u32;
                self.arena.extend_from_slice(key);
                self.key_spans.push((off, key.len() as u32));
                self.counts.push(add_count);
                self.sums.push(add_sum);
                self.slots[idx] = ArenaHashSlot {
                    hash: h,
                    group_id_plus1: gid + 1,
                };
                return;
            }
            if slot.hash == h {
                let gid = (slot.group_id_plus1 - 1) as usize;
                let (off, klen) = self.key_spans[gid];
                if klen as usize == key.len()
                    && &self.arena[off as usize..off as usize + klen as usize] == key
                {
                    self.counts[gid] += add_count;
                    self.sums[gid] += add_sum;
                    return;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    pub fn merge_from(&mut self, other: &Self) {
        for (gid, &(off, klen)) in other.key_spans.iter().enumerate() {
            let key = &other.arena[off as usize..off as usize + klen as usize];
            self.insert_add(key, other.counts[gid], other.sums[gid]);
        }
    }

    pub fn into_sorted_vec(self) -> Vec<(String, u64, u64)> {
        let mut out = Vec::with_capacity(self.key_spans.len());
        for (gid, &(off, klen)) in self.key_spans.iter().enumerate() {
            let bytes = &self.arena[off as usize..off as usize + klen as usize];
            let s = String::from_utf8_lossy(bytes).into_owned();
            out.push((s, self.counts[gid], self.sums[gid]));
        }
        out.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        out
    }
}

/// Fast Static Symbol Table (`FSST`, PVLDB '20) Compressed Columnar String Store.
#[derive(Clone, Debug)]
pub struct FsstSymbolColumn {
    len: usize,
    raw_utf8_bytes: usize,
    max_str_len: usize,
    table: FsstSymbolTable,
    offsets: Vec<u32>,
    codes: Vec<u8>,
}

impl FsstSymbolColumn {
    /// Builds an [`FsstSymbolColumn`] from a slice of `&str`.
    pub fn from_strs(strings: &[&str]) -> Self {
        Self::from_generator(strings.len(), |i| strings[i])
    }

    /// Builds an [`FsstSymbolColumn`] from any `AsRef<str>` slice (`Vec<String>`, `&[&str]`, etc.).
    pub fn from_strings<S: AsRef<str>>(strings: &[S]) -> Self {
        Self::from_generator(strings.len(), |i| strings[i].as_ref())
    }

    /// Streaming zero-`Vec<String>` builder over `num_rows` strings yielded by `get_str(row_idx)`.
    pub fn from_generator<'a, F>(num_rows: usize, get_str: F) -> Self
    where
        F: Fn(usize) -> &'a str,
    {
        if num_rows == 0 {
            return Self {
                len: 0,
                raw_utf8_bytes: 0,
                max_str_len: 0,
                table: FsstSymbolTable::train(&[]),
                offsets: vec![0],
                codes: Vec::new(),
            };
        }

        // Sample up to `FSST_SAMPLE_MAX_BYTES` evenly across `0..num_rows` for fast (< 1 ms) PVLDB '20 training.
        let step = (num_rows / 512).max(1);
        let mut sample_slices: Vec<&'a [u8]> = Vec::with_capacity(512);
        let mut sampled_bytes = 0usize;
        let mut s_idx = 0usize;
        while s_idx < num_rows && sampled_bytes < FSST_SAMPLE_MAX_BYTES {
            let b = get_str(s_idx).as_bytes();
            sampled_bytes += b.len();
            sample_slices.push(b);
            s_idx += step;
        }

        let table = FsstSymbolTable::train(&sample_slices);

        let mut offsets = Vec::with_capacity(num_rows + 1);
        offsets.push(0u32);
        let est_code_cap = if !sample_slices.is_empty() {
            let avg = sampled_bytes / sample_slices.len().max(1);
            num_rows.saturating_mul((avg / 2).max(4))
        } else {
            num_rows * 4
        };
        let mut codes = Vec::with_capacity(est_code_cap);
        let mut raw_utf8_bytes = 0usize;
        let mut max_str_len = 0usize;

        for i in 0..num_rows {
            let b = get_str(i).as_bytes();
            raw_utf8_bytes += b.len();
            if b.len() > max_str_len {
                max_str_len = b.len();
            }
            table.compress_append(b, &mut codes);
            assert!(
                codes.len() <= u32::MAX as usize,
                "FsstSymbolColumn compressed code stream exceeded 4 GiB u32 offset limit"
            );
            offsets.push(codes.len() as u32);
        }

        codes.shrink_to_fit();

        Self {
            len: num_rows,
            raw_utf8_bytes,
            max_str_len,
            table,
            offsets,
            codes,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn max_str_len(&self) -> usize {
        self.max_str_len
    }

    #[inline]
    pub fn symbol_table(&self) -> &FsstSymbolTable {
        &self.table
    }

    /// Raw UTF-8 character byte count across all strings (excluding per-row offset headers).
    #[inline]
    pub fn raw_utf8_bytes(&self) -> usize {
        self.raw_utf8_bytes
    }

    /// Standard Arrow / DuckDB `Utf8` logical footprint (`raw_utf8_bytes + (len + 1) * 4` `u32` offsets).
    #[inline]
    pub fn logical_bytes(&self) -> usize {
        if self.len == 0 {
            0
        } else {
            self.raw_utf8_bytes + (self.len + 1) * std::mem::size_of::<u32>()
        }
    }

    /// Total physical RAM bytes (`symbol_table` + `offsets` + compressed `codes`).
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.table.metadata_bytes()
            + self.offsets.len() * std::mem::size_of::<u32>()
            + self.codes.len()
    }

    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        if self.len == 0 {
            return 1.0;
        }
        self.logical_bytes() as f64 / self.compressed_bytes().max(1) as f64
    }

    /// Losslessly decodes row `idx` into `out` (`0` UTF-8 overhead).
    pub fn get_bytes_into(&self, idx: usize, out: &mut Vec<u8>) {
        assert!(
            idx < self.len,
            "FsstSymbolColumn::get index {} out of bounds for len {}",
            idx,
            self.len
        );
        let c0 = self.offsets[idx] as usize;
        let c1 = self.offsets[idx + 1] as usize;
        let needed = self.max_str_len + 16;
        out.clear();
        out.resize(needed, 0);
        let dlen = self
            .table
            .decompress_row_unchecked_slack(&self.codes[c0..c1], out);
        out.truncate(dlen);
    }

    /// Losslessly decodes row `idx` as a `String`.
    pub fn get_string(&self, idx: usize) -> String {
        let mut buf = Vec::new();
        self.get_bytes_into(idx, &mut buf);
        String::from_utf8(buf).expect("FsstSymbolColumn decoded invalid UTF-8")
    }

    pub fn to_strings(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.len);
        let mut buf = vec![0u8; self.max_str_len + 16];
        for i in 0..self.len {
            let c0 = self.offsets[i] as usize;
            let c1 = self.offsets[i + 1] as usize;
            let dlen = self
                .table
                .decompress_row_unchecked_slack(&self.codes[c0..c1], &mut buf);
            out.push(
                std::str::from_utf8(&buf[..dlen])
                    .expect("FsstSymbolColumn decoded invalid UTF-8")
                    .to_owned(),
            );
        }
        out
    }

    /// Vectorized `SELECT COUNT(*) WHERE col = needle` using PVLDB '20 8-byte word-store
    /// decompression into an L1d scratch buffer + compressed-length bound pruning.
    pub fn count_eq(&self, needle: &str) -> u64 {
        self.count_eq_range(0, self.len, needle)
    }

    pub fn count_eq_range(&self, start: usize, end: usize, needle: &str) -> u64 {
        let end = end.min(self.len);
        if start >= end {
            return 0;
        }
        let nb = needle.as_bytes();
        let nlen = nb.len();
        if nlen > self.max_str_len {
            return 0;
        }
        // Every non-escape FSST code expands to `1..=8` bytes, and every escape (`2` bytes) expands to `1` byte:
        // therefore `compressed_len * 8 >= nlen` -> `min_c_len = nlen.div_ceil(8)`,
        // and `compressed_len <= 2 * nlen`! (Fair SOTA length-bound filter before 8-byte word blast!)
        let min_c_len = nlen.div_ceil(8);
        let max_c_len = nlen.saturating_mul(2);

        let mut scratch = vec![0u8; self.max_str_len + 16];
        let mut matches = 0u64;

        let mut batch_start = start;
        while batch_start < end {
            let batch_end = (batch_start + FSST_VECTOR_BATCH).min(end);
            for i in batch_start..batch_end {
                let c0 = unsafe { *self.offsets.get_unchecked(i) } as usize;
                let c1 = unsafe { *self.offsets.get_unchecked(i + 1) } as usize;
                let clen = c1 - c0;
                if clen < min_c_len || clen > max_c_len {
                    continue;
                }
                let dlen = self
                    .table
                    .decompress_row_unchecked_slack(&self.codes[c0..c1], &mut scratch);
                if dlen == nlen && &scratch[..dlen] == nb {
                    matches += 1;
                }
            }
            batch_start = batch_end;
        }
        matches
    }

    /// Vectorized `SELECT COUNT(*) WHERE col LIKE 'prefix%'` decoding only up to `prefix.len()`
    /// bytes via 8-byte `u64` word writes (early-stopping mid-string once `out_pos >= prefix.len()`!).
    pub fn count_prefix(&self, prefix: &str) -> u64 {
        self.count_prefix_range(0, self.len, prefix)
    }

    pub fn count_prefix_range(&self, start: usize, end: usize, prefix: &str) -> u64 {
        let end = end.min(self.len);
        if start >= end {
            return 0;
        }
        let pb = prefix.as_bytes();
        let plen = pb.len();
        if plen == 0 {
            return (end - start) as u64;
        }
        if plen > self.max_str_len {
            return 0;
        }
        let min_c_len = plen.div_ceil(8);

        let mut scratch = vec![0u8; plen + 16];
        let dst_ptr = scratch.as_mut_ptr();
        let mut matches = 0u64;

        for i in start..end {
            let c0 = unsafe { *self.offsets.get_unchecked(i) } as usize;
            let c1 = unsafe { *self.offsets.get_unchecked(i + 1) } as usize;
            if c1 - c0 < min_c_len {
                continue;
            }
            // Early-stop PVLDB '20 8-byte word decoder as soon as `out_pos >= plen`!
            let codes = &self.codes[c0..c1];
            let mut out_pos = 0usize;
            let mut k = 0usize;
            let cn = codes.len();
            while k < cn && out_pos < plen {
                let c = unsafe { *codes.get_unchecked(k) };
                if c != FSST_ESCAPE_CODE {
                    let sym = unsafe { *self.table.symbols_u64.get_unchecked(c as usize) }.to_le();
                    let slen = unsafe { *self.table.symbol_lens.get_unchecked(c as usize) } as usize;
                    unsafe {
                        ptr::write_unaligned(dst_ptr.add(out_pos) as *mut u64, sym);
                    }
                    out_pos += slen;
                    k += 1;
                } else {
                    k += 1;
                    if k < cn {
                        unsafe {
                            *dst_ptr.add(out_pos) = *codes.get_unchecked(k);
                        }
                        out_pos += 1;
                        k += 1;
                    }
                }
            }
            if out_pos >= plen && &scratch[..plen] == pb {
                matches += 1;
            }
        }
        matches
    }

    /// Vectorized `SELECT col, COUNT(*), SUM(val) WHERE val >= min_val GROUP BY col`
    /// with full filter pushdown (`val >= min_val` checked BEFORE decompressing `col`) and
    /// zero-per-row-allocation byte-arena hashing.
    pub fn groupby_filtered_sum_u32(
        &self,
        vals: &[u32],
        min_val: u32,
    ) -> Vec<(String, u64, u64)> {
        assert_eq!(vals.len(), self.len, "vals.len() != FsstSymbolColumn::len()");
        let mut map = FsstGroupByMap::with_capacity(64);
        self.groupby_filtered_sum_u32_range_into(0, self.len, vals, min_val, &mut map);
        map.into_sorted_vec()
    }

    pub fn groupby_filtered_sum_u32_range_into(
        &self,
        start: usize,
        end: usize,
        vals: &[u32],
        min_val: u32,
        map: &mut FsstGroupByMap,
    ) {
        assert_eq!(vals.len(), self.len, "vals.len() != FsstSymbolColumn::len()");
        let end = end.min(self.len);
        if start >= end {
            return;
        }
        let mut scratch = vec![0u8; self.max_str_len + 16];
        for i in start..end {
            let v = unsafe { *vals.get_unchecked(i) };
            if v >= min_val {
                let c0 = unsafe { *self.offsets.get_unchecked(i) } as usize;
                let c1 = unsafe { *self.offsets.get_unchecked(i + 1) } as usize;
                let dlen = self
                    .table
                    .decompress_row_unchecked_slack(&self.codes[c0..c1], &mut scratch);
                map.insert_add(&scratch[..dlen], 1, v as u64);
            }
        }
    }
}
