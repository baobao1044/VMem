// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Unified 4-Tier Cold Spill Engine (`VirtualRamPool <-> delta_lz + midas_store + nand_womv`).
//!
//! Bridges Tier 3 (`hyperram_pool::VirtualRamPool`) cold page eviction (`evict_coldest_pages`)
//! into Tier 4 sequential 2 MiB aligned `SuperblockStore` containers (`.fls`) with:
//! - Sampled Shannon `EntropyGate` (`7.65` bits/byte)
//! - Bounded depth-1 `Odess` similarity + per-PageId delta compression + verified LZ4-style codec
//! - `MidasClassifier` 4-stream Markov hot/cold FDP stream isolation
//! - `LearnedIndex` (LeaFTL) piecewise-linear chunk lookup
//! - Cryptographic FIPS 180-4 SHA-256 per-page verification upon page-fault restoration

use std::collections::HashMap;
use std::io;
use std::path::Path;

use delta_lz::{
    decode_delta, encode_delta, reduce_chunk, restore_chunk, PayloadKind, ReducedChunk,
    SimilarityIndex,
};
use hyperram_pool::{PageId, VirtualRamPool};
use midas_store::{
    FileManifestEntry, LearnedIndex, MidasClassifier, StoreStats, StoredChunkMeta, StreamTemp,
    SuperblockStore,
};

/// Default sampled Shannon entropy threshold (bits/byte) for skipping LZ on high-entropy pages.
pub const SPILL_ENTROPY_THRESHOLD: f32 = 7.65;

const PAGE_BYTES: usize = 4096;
const SWAP_ENTRY_PREFIX: &str = "swap_page_";
const SWAP_ENTRY_SUFFIX: &str = ".4k";

/// Telemetry returned for a single batch eviction wave into [`HyperRamSpillStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpillBatchStats {
    pub pages_evicted: usize,
    pub logical_bytes: u64,
    pub compressed_payload_bytes: u64,
    pub lz_pages: usize,
    pub delta_pages: usize,
    pub raw_entropy_bypass_pages: usize,
    pub stream_page_counts: [usize; 4],
}

/// Container and index statistics after finalizing [`HyperRamSpillStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinalizedSpillStats {
    pub total_chunk_records: usize,
    pub active_spilled_pages: usize,
    pub superblocks_written: usize,
    pub stream_superblocks: [usize; 4],
    pub payload_bytes: u64,
    pub container_bytes: u64,
    pub learned_index_bytes: usize,
    pub raw_index_bytes: usize,
}

/// Pure-Rust FIPS 180-4 SHA-256 digest for 100% bit-exact swap page verification.
pub fn sha256_page(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64) * 8;
    let full_blocks = data.len() / 64;

    let process_block = |blk: &[u8; 64], state: &mut [u32; 8]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                blk[i * 4],
                blk[i * 4 + 1],
                blk[i * 4 + 2],
                blk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];
        let mut f = state[5];
        let mut g = state[6];
        let mut hh = state[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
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
        state[7] = state[7].wrapping_add(hh);
    };

    for b_idx in 0..full_blocks {
        let slice = &data[b_idx * 64..(b_idx + 1) * 64];
        process_block(slice.try_into().unwrap(), &mut h);
    }

    let rem = &data[full_blocks * 64..];
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() < 56 {
        tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
        process_block(tail[..64].try_into().unwrap(), &mut h);
    } else {
        tail[120..128].copy_from_slice(&bit_len.to_be_bytes());
        process_block(tail[..64].try_into().unwrap(), &mut h);
        process_block(tail[64..128].try_into().unwrap(), &mut h);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[inline]
fn kind_to_tag_and_base(kind: PayloadKind) -> (u8, u32) {
    match kind {
        PayloadKind::Raw => (0, 0),
        PayloadKind::LzCompressed => (1, 0),
        PayloadKind::DeltaCompressed { base_id } => (2, base_id),
        PayloadKind::DeltaThenLz { base_id } => (3, base_id),
    }
}

#[inline]
fn tag_to_kind(tag: u8, base_id: u32) -> Result<PayloadKind, String> {
    match tag {
        0 => Ok(PayloadKind::Raw),
        1 => Ok(PayloadKind::LzCompressed),
        2 => Ok(PayloadKind::DeltaCompressed { base_id }),
        3 => Ok(PayloadKind::DeltaThenLz { base_id }),
        other => Err(format!("unknown StoredChunkMeta kind_tag: {other}")),
    }
}

/// Verified delta/LZ chunk reduction guaranteeing 100% roundtrip bit-exactness.
pub fn reduce_page_verified(
    data: &[u8; PAGE_BYTES],
    base_lookup: Option<(u32, &[u8])>,
    entropy_threshold: f32,
) -> ReducedChunk {
    let red = reduce_chunk(data, base_lookup, entropy_threshold);
    if red.kind == PayloadKind::Raw {
        return red;
    }
    let base_slice = base_lookup.map(|(_, b)| b);
    if let Ok(restored) = restore_chunk(red.kind, &red.payload, PAGE_BYTES, base_slice) {
        if restored.as_slice() == data {
            return red;
        }
    }
    if let Some((base_id, base)) = base_lookup {
        let delta = encode_delta(base, data);
        if delta.len() < PAGE_BYTES {
            if let Ok(restored) = decode_delta(base, &delta) {
                if restored.as_slice() == data {
                    return ReducedChunk {
                        kind: PayloadKind::DeltaCompressed { base_id },
                        payload: delta,
                        original_len: PAGE_BYTES,
                        entropy: red.entropy,
                        sketch: red.sketch,
                    };
                }
            }
        }
    }
    ReducedChunk {
        kind: PayloadKind::Raw,
        payload: data.to_vec(),
        original_len: PAGE_BYTES,
        entropy: red.entropy,
        sketch: red.sketch,
    }
}

/// Tier-4 Cold Spill Writer packing evicted 4 KB pages from [`VirtualRamPool`] into
/// 2 MiB aligned sequential Superblocks with MiDAS 4-stream isolation and Odess Delta + LZ.
pub struct HyperRamSpillStore {
    store: SuperblockStore,
    classifier: MidasClassifier,
    sim_index: SimilarityIndex,
    /// Depth-0 base cache (`chunk_id -> raw 4 KB page`), capped to `max_cached_bases` (<= 16 MiB).
    base_pages: HashMap<u32, Box<[u8; PAGE_BYTES]>>,
    /// Direct depth-0 anchor per `PageId` for ultra-compact dirty re-eviction deltas.
    page_base_anchor: HashMap<PageId, u32>,
    /// Latest committed `chunk_id` per logical `PageId`.
    latest_chunk_for_page: HashMap<PageId, u32>,
    chunk_offsets: Vec<(u32, u64)>,
    next_chunk_id: u32,
    tick: u64,
    max_cached_bases: usize,
}

impl Default for HyperRamSpillStore {
    fn default() -> Self {
        Self::new()
    }
}

impl HyperRamSpillStore {
    /// Creates a new Tier-4 [`HyperRamSpillStore`] with a bounded 4,096-page (`16 MiB`) base cache.
    pub fn new() -> Self {
        Self {
            store: SuperblockStore::new(),
            classifier: MidasClassifier::new(),
            sim_index: SimilarityIndex::new(),
            base_pages: HashMap::new(),
            page_base_anchor: HashMap::new(),
            latest_chunk_for_page: HashMap::new(),
            chunk_offsets: Vec::new(),
            next_chunk_id: 0,
            tick: 1,
            max_cached_bases: 4096,
        }
    }

    /// Evicts up to `count` coldest resident 4 KB pages from `pool` and spills them into
    /// 2 MiB aligned sequential Superblocks.
    pub fn evict_from_pool_and_spill(
        &mut self,
        pool: &mut VirtualRamPool,
        count: usize,
    ) -> SpillBatchStats {
        let evicted = pool.evict_coldest_pages(count);
        self.spill_evicted_batch(&evicted)
    }

    /// Spills an already-evicted batch of `(PageId, [u8; 4096])` pages into Tier-4 Superblocks.
    pub fn spill_evicted_batch(&mut self, batch: &[(PageId, [u8; PAGE_BYTES])]) -> SpillBatchStats {
        let mut compressed_payload_bytes = 0u64;
        let mut lz_pages = 0usize;
        let mut delta_pages = 0usize;
        let mut raw_entropy_bypass_pages = 0usize;
        let mut stream_page_counts = [0usize; 4];

        for (pid, page_bytes) in batch {
            self.tick += 1;
            let stream = self
                .classifier
                .record_and_classify(pid.0 as u64, self.tick, false);
            stream_page_counts[stream as usize] += 1;

            let sketch = delta_lz::compute_sketch(page_bytes);
            let anchor_cid = self
                .page_base_anchor
                .get(pid)
                .copied()
                .or_else(|| self.sim_index.find_similar(&sketch));

            let reduced = if let Some(bid) = anchor_cid {
                if let Some(base_box) = self.base_pages.get(&bid) {
                    reduce_page_verified(
                        page_bytes,
                        Some((bid, base_box.as_slice())),
                        SPILL_ENTROPY_THRESHOLD,
                    )
                } else {
                    reduce_page_verified(page_bytes, None, SPILL_ENTROPY_THRESHOLD)
                }
            } else {
                reduce_page_verified(page_bytes, None, SPILL_ENTROPY_THRESHOLD)
            };

            let chunk_id = self.next_chunk_id;
            self.next_chunk_id += 1;

            match reduced.kind {
                PayloadKind::Raw => {
                    raw_entropy_bypass_pages += 1;
                    if self.base_pages.len() < self.max_cached_bases {
                        self.base_pages.insert(chunk_id, Box::new(*page_bytes));
                        self.sim_index.insert(chunk_id, reduced.sketch);
                        self.page_base_anchor.insert(*pid, chunk_id);
                    }
                }
                PayloadKind::LzCompressed => {
                    lz_pages += 1;
                    if self.base_pages.len() < self.max_cached_bases {
                        self.base_pages.insert(chunk_id, Box::new(*page_bytes));
                        self.sim_index.insert(chunk_id, reduced.sketch);
                        self.page_base_anchor.insert(*pid, chunk_id);
                    }
                }
                PayloadKind::DeltaCompressed { .. } | PayloadKind::DeltaThenLz { .. } => {
                    delta_pages += 1;
                }
            }

            let (kind_tag, base_id) = kind_to_tag_and_base(reduced.kind);
            let meta = StoredChunkMeta {
                chunk_id,
                sha256: sha256_page(page_bytes),
                kind_tag,
                base_id,
                original_len: PAGE_BYTES as u32,
                payload_len: reduced.payload.len() as u32,
                stream,
            };
            compressed_payload_bytes += reduced.payload.len() as u64;
            let container_off = self.store.put_chunk(meta, &reduced.payload);
            self.chunk_offsets.push((chunk_id, container_off));
            self.latest_chunk_for_page.insert(*pid, chunk_id);
        }

        SpillBatchStats {
            pages_evicted: batch.len(),
            logical_bytes: (batch.len() * PAGE_BYTES) as u64,
            compressed_payload_bytes,
            lz_pages,
            delta_pages,
            raw_entropy_bypass_pages,
            stream_page_counts,
        }
    }

    fn sync_manifest_and_release_scratch(&mut self) {
        let mut entries: Vec<(u32, u32)> = self
            .latest_chunk_for_page
            .iter()
            .map(|(pid, &cid)| (pid.0, cid))
            .collect();
        entries.sort_unstable_by_key(|&(pid_raw, _)| pid_raw);
        let manifest = entries
            .into_iter()
            .map(|(pid_raw, cid)| FileManifestEntry {
                relative_path: format!("{SWAP_ENTRY_PREFIX}{pid_raw:06}{SWAP_ENTRY_SUFFIX}"),
                size: PAGE_BYTES as u64,
                chunk_ids: vec![cid],
            })
            .collect();
        self.store.set_file_entries(manifest);

        // Drop temporary base cache prior to allocating finalized superblock bytes to keep peak RAM low,
        // and reset anchor indices so subsequent spill epochs on this store re-anchor cleanly.
        self.base_pages.clear();
        self.base_pages.shrink_to_fit();
        self.page_base_anchor.clear();
        self.sim_index = SimilarityIndex::new();
    }

    /// Finalizes the 2 MiB-aligned `.fls` swap container in memory and returns `(bytes, stats)`.
    pub fn finalize_to_bytes(&mut self) -> (Vec<u8>, FinalizedSpillStats) {
        self.sync_manifest_and_release_scratch();

        let bytes = self.store.finalize_to_bytes();
        let st = self.store.stats();
        let stats = self.build_finalized_stats(&st);
        (bytes, stats)
    }

    /// Saves the finalized 2 MiB-aligned `.fls` swap container to `path`.
    pub fn save_to_file(&mut self, path: &Path) -> io::Result<FinalizedSpillStats> {
        self.sync_manifest_and_release_scratch();

        let _written = self.store.save_to_file(path)?;
        let st = self.store.stats();
        Ok(self.build_finalized_stats(&st))
    }

    fn build_finalized_stats(&self, st: &StoreStats) -> FinalizedSpillStats {
        FinalizedSpillStats {
            total_chunk_records: self.next_chunk_id as usize,
            active_spilled_pages: self.latest_chunk_for_page.len(),
            superblocks_written: st.superblocks_written,
            stream_superblocks: st.stream_superblocks,
            payload_bytes: st.payload_bytes,
            container_bytes: st.container_bytes,
            learned_index_bytes: st.learned_index_bytes,
            raw_index_bytes: st.raw_index_bytes,
        }
    }

    /// Returns the MiDAS 4-stream classification counts `[Hot, Warm, Cool, Cold]`.
    pub fn midas_stream_counts(&self) -> [u64; 4] {
        self.classifier.stream_counts()
    }

    /// Builds and verifies a LeaFTL [`LearnedIndex`] over all written chunk offsets (`0` Flash Double-Reads).
    pub fn verify_learned_index(&self) -> (usize, usize, usize) {
        let mut sorted = self.chunk_offsets.clone();
        sorted.sort_unstable_by_key(|&(cid, _)| cid);
        let idx = LearnedIndex::build(&sorted, 64);
        for &(cid, expected_off) in &sorted {
            assert_eq!(
                idx.lookup(cid),
                Some(expected_off),
                "LeaFTL LearnedIndex offset mismatch for chunk_id={cid}"
            );
        }
        (idx.segment_count(), idx.memory_bytes(), idx.raw_table_bytes())
    }
}

/// Tier-4 Cold Spill Reader restoring spilled 4 KB pages from a `.fls` container back into [`VirtualRamPool`].
pub struct HyperRamSpillReader {
    store: SuperblockStore,
    page_to_chunk: HashMap<PageId, u32>,
}

impl HyperRamSpillReader {
    /// Loads and verifies a `.fls` swap container (`FLSHSTRM` magic + 64-bit atomic footer checksum) from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let store = SuperblockStore::load_from_file(path).map_err(|e| e.to_string())?;
        Self::from_store(store)
    }

    /// Loads and verifies a `.fls` swap container from an in-memory byte slice.
    pub fn load_from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let store = SuperblockStore::load_from_bytes(bytes)?;
        Self::from_store(store)
    }

    fn from_store(store: SuperblockStore) -> Result<Self, String> {
        let mut page_to_chunk = HashMap::with_capacity(store.files().len());
        for entry in store.files() {
            if let Some(mid) = entry
                .relative_path
                .strip_prefix(SWAP_ENTRY_PREFIX)
                .and_then(|s| s.strip_suffix(SWAP_ENTRY_SUFFIX))
            {
                let pid_raw: u32 = mid
                    .parse()
                    .map_err(|e| format!("invalid swap manifest page id '{mid}': {e}"))?;
                let &cid = entry
                    .chunk_ids
                    .first()
                    .ok_or_else(|| format!("empty chunk_ids for swap page {pid_raw}"))?;
                page_to_chunk.insert(PageId(pid_raw), cid);
            }
        }
        Ok(Self {
            store,
            page_to_chunk,
        })
    }

    /// Number of active spilled pages indexed in the loaded `.fls` container.
    pub fn spilled_page_count(&self) -> usize {
        self.page_to_chunk.len()
    }

    /// Returns container and `LearnedIndex` statistics.
    pub fn stats(&self) -> StoreStats {
        self.store.stats()
    }

    /// Decodes a single 4 KB page by `PageId` and verifies its cryptographic SHA-256 digest.
    pub fn decode_spilled_page(&self, pid: PageId) -> Result<[u8; PAGE_BYTES], String> {
        let &cid = self
            .page_to_chunk
            .get(&pid)
            .ok_or_else(|| format!("PageId({}) not found in spill container", pid.0))?;
        self.decode_chunk_4k(cid)
    }

    fn decode_chunk_4k(&self, chunk_id: u32) -> Result<[u8; PAGE_BYTES], String> {
        let (meta, payload) = self
            .store
            .get_chunk(chunk_id)
            .ok_or_else(|| format!("missing chunk_id={chunk_id} in SuperblockStore"))?;

        let kind = tag_to_kind(meta.kind_tag, meta.base_id)?;
        let decoded_vec = match kind {
            PayloadKind::Raw | PayloadKind::LzCompressed => {
                restore_chunk(kind, payload, meta.original_len as usize, None)?
            }
            PayloadKind::DeltaCompressed { base_id } | PayloadKind::DeltaThenLz { base_id } => {
                let (base_meta, base_payload) = self
                    .store
                    .get_chunk(base_id)
                    .ok_or_else(|| format!("missing delta base_id={base_id} for chunk {chunk_id}"))?;
                let base_kind = tag_to_kind(base_meta.kind_tag, base_meta.base_id)?;
                if matches!(
                    base_kind,
                    PayloadKind::DeltaCompressed { .. } | PayloadKind::DeltaThenLz { .. }
                ) {
                    return Err(format!(
                        "corrupt delta chain: base_id={base_id} must be depth-0 Raw/Lz"
                    ));
                }
                let base_vec =
                    restore_chunk(base_kind, base_payload, base_meta.original_len as usize, None)?;
                restore_chunk(kind, payload, meta.original_len as usize, Some(&base_vec))?
            }
        };

        if decoded_vec.len() != PAGE_BYTES {
            return Err(format!(
                "restored page size mismatch for chunk {chunk_id}: got {}, expected {PAGE_BYTES}",
                decoded_vec.len()
            ));
        }

        let actual_sha = sha256_page(&decoded_vec);
        if actual_sha != meta.sha256 {
            return Err(format!("SHA-256 integrity mismatch on spilled chunk {chunk_id}"));
        }

        let mut page = [0u8; PAGE_BYTES];
        page.copy_from_slice(&decoded_vec);
        Ok(page)
    }

    /// Faults a single `Spilled` page back into `pool` (`VirtualRamPool::restore_spilled_page`).
    pub fn fault_in_page(&self, pool: &mut VirtualRamPool, pid: PageId) -> Result<(), String> {
        let page = self.decode_spilled_page(pid)?;
        if !pool.restore_spilled_page(pid, &page) {
            return Err(format!(
                "VirtualRamPool::restore_spilled_page rejected PageId({})",
                pid.0
            ));
        }
        Ok(())
    }

    /// Restores all active spilled pages in the container back into `pool`.
    pub fn restore_all_into_pool(&self, pool: &mut VirtualRamPool) -> Result<usize, String> {
        let mut pids: Vec<PageId> = self.page_to_chunk.keys().copied().collect();
        pids.sort_unstable_by_key(|p| p.0);
        for pid in &pids {
            self.fault_in_page(pool, *pid)?;
        }
        Ok(pids.len())
    }
}

/// Returns the stream index (`0..4`) tag as a concise human-readable name.
pub fn stream_name(stream: StreamTemp) -> &'static str {
    match stream {
        StreamTemp::HotMetadata => "HotMetadata(0)",
        StreamTemp::WarmMutable => "WarmMutable(1)",
        StreamTemp::CoolData => "CoolData(2)",
        StreamTemp::ColdArchive => "ColdArchive(3)",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multi_spill_and_resave_restores_latest_page_version() {
        let dir = std::env::temp_dir();
        let pid_sys = std::process::id();
        let path_v1 = dir.join(format!("vmem_spill_v1_{pid_sys}.fls"));
        let path_v2 = dir.join(format!("vmem_spill_v2_{pid_sys}.fls"));

        let mut pool = VirtualRamPool::new();
        let mut spill = HyperRamSpillStore::new();

        // Version 1: create page containing value 1, evict, spill, save to disk, and restore
        let mut page_v1 = [0u8; PAGE_BYTES];
        page_v1.fill(1);
        let pid = pool.alloc_page(&page_v1);

        spill.evict_from_pool_and_spill(&mut pool, 1);
        assert!(pool.read_page(pid).is_none());
        spill.save_to_file(&path_v1).unwrap();

        let reader_v1 = HyperRamSpillReader::load_from_file(&path_v1).unwrap();
        reader_v1.fault_in_page(&mut pool, pid).unwrap();
        assert_eq!(pool.read_page(pid).unwrap(), page_v1);

        // Version 2: update THAT SAME page to value 2, evict & save again using the SAME spill store!
        let mut page_v2 = [0u8; PAGE_BYTES];
        page_v2.fill(2);
        assert!(pool.write_page(pid, &page_v2));

        spill.evict_from_pool_and_spill(&mut pool, 1);
        assert!(pool.read_page(pid).is_none());
        spill.save_to_file(&path_v2).unwrap();

        let reader_v2 = HyperRamSpillReader::load_from_file(&path_v2).unwrap();
        assert_eq!(reader_v2.spilled_page_count(), 1);
        assert_eq!(reader_v2.decode_spilled_page(pid).unwrap(), page_v2);
        reader_v2.fault_in_page(&mut pool, pid).unwrap();
        assert_eq!(pool.read_page(pid).unwrap(), page_v2);

        // Version 3: update to value 3 and verify `finalize_to_bytes()` path as well!
        let mut page_v3 = [0u8; PAGE_BYTES];
        page_v3.fill(3);
        assert!(pool.write_page(pid, &page_v3));
        spill.evict_from_pool_and_spill(&mut pool, 1);
        let (bytes_v3, _) = spill.finalize_to_bytes();
        let reader_v3 = HyperRamSpillReader::load_from_bytes(&bytes_v3).unwrap();
        assert_eq!(reader_v3.spilled_page_count(), 1);
        assert_eq!(reader_v3.decode_spilled_page(pid).unwrap(), page_v3);

        let _ = std::fs::remove_file(&path_v1);
        let _ = std::fs::remove_file(&path_v2);
    }
}
