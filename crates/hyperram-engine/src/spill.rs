// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Unified 4-Tier Cold Spill Engine v5 (`VirtualRamPool <-> delta_lz + midas_store + vector_cdc + nand_womv`).
//!
//! Bridges Tier 3 (`hyperram_pool::VirtualRamPool`) cold page eviction (`evict_coldest_pages`)
//! into Tier 4 sequential 2 MiB aligned `SuperblockStore` / `SuperblockStreamWriter` containers (`.fls`) with:
//! - Sampled Shannon `EntropyGate` (`7.65` bits/byte)
//! - Zero-duplicate `Odess` sketching (`delta_lz::reduce_chunk_with_sketch`) + depth-1 per-PageId delta + LZ4
//! - `MidasClassifier` 4-stream Markov hot/cold FDP stream isolation
//! - On-disk serialized `LearnedIndex` (`LeaFTL`) + `SuperblockFileReader` `O(1)` positioned `4 KiB` swap restore
//!   (never calling `std::fs::read` on the `.fls` container!)
//! - Compact binary `(PageId, ChunkId)` manifest (`"vmem.swap.map.v2"`) with full backwards compatibility
//!   for legacy `"swap_page_XXXXXX.4k"` entries
//! - Hardware SIMD cryptographic FIPS 180-4 SHA-256 (`vector_cdc::sha256` / `sha256_batch`: `SHA-NI` / `AVX2 8-Way`)

use std::collections::HashMap;
use std::io;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use delta_lz::{
    compute_sketch, decode_delta, encode_delta, reduce_chunk_with_sketch, restore_chunk,
    OdessSketch, PayloadKind, ReducedChunk, SimilarityIndex,
};
use hyperram_pool::{PageId, VirtualRamPool};
use midas_store::{
    FileManifestEntry, LearnedIndex, MidasClassifier, StoreStats, StoredChunkMeta, StreamTemp,
    SuperblockFileReader, SuperblockStore, SuperblockStreamWriter,
};
use vector_cdc::{sha256, sha256_batch};

/// Default sampled Shannon entropy threshold (bits/byte) for skipping LZ on high-entropy pages.
pub const SPILL_ENTROPY_THRESHOLD: f32 = 7.65;

const PAGE_BYTES: usize = 4096;
const SWAP_COMPACT_MANIFEST_V2: &str = "vmem.swap.map.v2";
const SWAP_ENTRY_PREFIX: &str = "swap_page_";
const SWAP_ENTRY_SUFFIX: &str = ".4k";
const RESTORE_SHA_BATCH: usize = 64;
const MAX_RESTORE_BASE_CACHE: usize = 1024; // <= 4 MiB temporary base cache during bulk restore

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

/// Hardware-accelerated (`SHA-NI` / `AVX2` with bit-identical scalar fallback) FIPS 180-4 SHA-256 digest
/// for 100% bit-exact swap page verification.
#[inline]
pub fn sha256_page(data: &[u8]) -> [u8; 32] {
    sha256(data)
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

/// Verified delta/LZ chunk reduction using a precomputed [`OdessSketch`] (eliminating duplicate
/// `compute_sketch` calls) while guaranteeing 100% roundtrip bit-exactness.
pub fn reduce_page_with_sketch_verified(
    data: &[u8; PAGE_BYTES],
    sketch: OdessSketch,
    base_lookup: Option<(u32, &[u8])>,
    entropy_threshold: f32,
) -> ReducedChunk {
    let red = reduce_chunk_with_sketch(data, sketch, base_lookup, entropy_threshold);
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

/// Verified delta/LZ chunk reduction guaranteeing 100% roundtrip bit-exactness.
pub fn reduce_page_verified(
    data: &[u8; PAGE_BYTES],
    base_lookup: Option<(u32, &[u8])>,
    entropy_threshold: f32,
) -> ReducedChunk {
    let sketch = compute_sketch(data);
    reduce_page_with_sketch_verified(data, sketch, base_lookup, entropy_threshold)
}

/// Serializes active `(PageId, ChunkId)` pairs into a single compact binary `FileManifestEntry`
/// (`"vmem.swap.map.v2"`, `8 B/page`, `1` heap allocation total instead of `2 * N` string allocations).
fn build_compact_manifest(latest_chunk_for_page: &HashMap<PageId, u32>) -> Vec<FileManifestEntry> {
    if latest_chunk_for_page.is_empty() {
        return Vec::new();
    }
    let mut entries: Vec<(u32, u32)> = latest_chunk_for_page
        .iter()
        .map(|(pid, &cid)| (pid.0, cid))
        .collect();
    entries.sort_unstable_by_key(|&(pid_raw, _)| pid_raw);

    let total_size = (entries.len() * PAGE_BYTES) as u64;
    let mut packed_pairs = Vec::with_capacity(entries.len() * 2);
    for (pid_raw, cid) in entries {
        packed_pairs.push(pid_raw);
        packed_pairs.push(cid);
    }

    vec![FileManifestEntry {
        relative_path: SWAP_COMPACT_MANIFEST_V2.to_string(),
        size: total_size,
        chunk_ids: packed_pairs,
    }]
}

/// Parses both v5 compact binary swap manifests (`"vmem.swap.map.v2"`) and legacy v4
/// `"swap_page_000123.4k"` manifest entries with 100% backwards compatibility.
fn parse_swap_manifest_entries(
    entries: &[FileManifestEntry],
) -> Result<HashMap<PageId, u32>, String> {
    let mut page_to_chunk = HashMap::new();
    for entry in entries {
        if entry.relative_path == SWAP_COMPACT_MANIFEST_V2 {
            if entry.chunk_ids.len() % 2 != 0 {
                return Err(format!(
                    "corrupt compact swap manifest {}: odd chunk_ids length {}",
                    SWAP_COMPACT_MANIFEST_V2,
                    entry.chunk_ids.len()
                ));
            }
            page_to_chunk.reserve(entry.chunk_ids.len() / 2);
            for pair in entry.chunk_ids.chunks_exact(2) {
                page_to_chunk.insert(PageId(pair[0]), pair[1]);
            }
        } else if let Some(mid) = entry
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
    Ok(page_to_chunk)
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

    /// Spills an already-evicted batch of `(PageId, [u8; 4096])` pages into Tier-4 Superblocks,
    /// using `vector_cdc::sha256_batch` (`SHA-NI` / `AVX2 8-Way` multi-buffer SIMD) and single-pass
    /// `Odess` sketching (`reduce_chunk_with_sketch`).
    pub fn spill_evicted_batch(&mut self, batch: &[(PageId, [u8; PAGE_BYTES])]) -> SpillBatchStats {
        let mut compressed_payload_bytes = 0u64;
        let mut lz_pages = 0usize;
        let mut delta_pages = 0usize;
        let mut raw_entropy_bypass_pages = 0usize;
        let mut stream_page_counts = [0usize; 4];

        if batch.is_empty() {
            return SpillBatchStats {
                pages_evicted: 0,
                logical_bytes: 0,
                compressed_payload_bytes: 0,
                lz_pages: 0,
                delta_pages: 0,
                raw_entropy_bypass_pages: 0,
                stream_page_counts,
            };
        }

        // Batch-compute all FIPS 180-4 SHA-256 digests upfront via `SHA-NI` / `AVX2 8-Way` SIMD!
        let page_slices: Vec<&[u8]> = batch.iter().map(|(_, p)| p.as_slice()).collect();
        let sha_digests = sha256_batch(&page_slices);

        for ((pid, page_bytes), sha256_digest) in batch.iter().zip(sha_digests) {
            self.tick += 1;
            let stream = self
                .classifier
                .record_and_classify(pid.0 as u64, self.tick, false);
            stream_page_counts[stream as usize] += 1;

            // Compute Odess sketch ONCE and pass directly into `reduce_page_with_sketch_verified`!
            let sketch = compute_sketch(page_bytes);
            let anchor_cid = self
                .page_base_anchor
                .get(pid)
                .copied()
                .or_else(|| self.sim_index.find_similar(&sketch));

            let reduced = if let Some(bid) = anchor_cid {
                if let Some(base_box) = self.base_pages.get(&bid) {
                    reduce_page_with_sketch_verified(
                        page_bytes,
                        sketch,
                        Some((bid, base_box.as_slice())),
                        SPILL_ENTROPY_THRESHOLD,
                    )
                } else {
                    reduce_page_with_sketch_verified(
                        page_bytes,
                        sketch,
                        None,
                        SPILL_ENTROPY_THRESHOLD,
                    )
                }
            } else {
                reduce_page_with_sketch_verified(page_bytes, sketch, None, SPILL_ENTROPY_THRESHOLD)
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
                sha256: sha256_digest,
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

    /// Streams an evicted batch directly to `path` via [`SuperblockStreamWriter`] (`<= 16 MiB`
    /// constant-RAM 2 MiB `Win11 IoRing v3` / `Linux io_uring` ring) without buffering all superblocks in RAM.
    pub fn stream_evicted_batch_to_file(
        batch: &[(PageId, [u8; PAGE_BYTES])],
        path: &Path,
    ) -> io::Result<(SpillBatchStats, FinalizedSpillStats)> {
        let mut writer = SuperblockStreamWriter::create(path)?;
        let mut classifier = MidasClassifier::new();
        let mut sim_index = SimilarityIndex::new();
        let mut base_pages: HashMap<u32, Box<[u8; PAGE_BYTES]>> = HashMap::new();
        let mut page_base_anchor: HashMap<PageId, u32> = HashMap::new();
        let mut latest_chunk_for_page: HashMap<PageId, u32> = HashMap::new();

        let mut compressed_payload_bytes = 0u64;
        let mut lz_pages = 0usize;
        let mut delta_pages = 0usize;
        let mut raw_entropy_bypass_pages = 0usize;
        let mut stream_page_counts = [0usize; 4];
        let mut next_chunk_id = 0u32;
        let mut tick = 1u64;

        let page_slices: Vec<&[u8]> = batch.iter().map(|(_, p)| p.as_slice()).collect();
        let sha_digests = sha256_batch(&page_slices);

        for ((pid, page_bytes), sha256_digest) in batch.iter().zip(sha_digests) {
            tick += 1;
            let stream = classifier.record_and_classify(pid.0 as u64, tick, false);
            stream_page_counts[stream as usize] += 1;

            let sketch = compute_sketch(page_bytes);
            let anchor_cid = page_base_anchor
                .get(pid)
                .copied()
                .or_else(|| sim_index.find_similar(&sketch));

            let reduced = if let Some(bid) = anchor_cid {
                if let Some(base_box) = base_pages.get(&bid) {
                    reduce_page_with_sketch_verified(
                        page_bytes,
                        sketch,
                        Some((bid, base_box.as_slice())),
                        SPILL_ENTROPY_THRESHOLD,
                    )
                } else {
                    reduce_page_with_sketch_verified(
                        page_bytes,
                        sketch,
                        None,
                        SPILL_ENTROPY_THRESHOLD,
                    )
                }
            } else {
                reduce_page_with_sketch_verified(page_bytes, sketch, None, SPILL_ENTROPY_THRESHOLD)
            };

            let chunk_id = next_chunk_id;
            next_chunk_id += 1;

            match reduced.kind {
                PayloadKind::Raw => {
                    raw_entropy_bypass_pages += 1;
                    if base_pages.len() < 4096 {
                        base_pages.insert(chunk_id, Box::new(*page_bytes));
                        sim_index.insert(chunk_id, reduced.sketch);
                        page_base_anchor.insert(*pid, chunk_id);
                    }
                }
                PayloadKind::LzCompressed => {
                    lz_pages += 1;
                    if base_pages.len() < 4096 {
                        base_pages.insert(chunk_id, Box::new(*page_bytes));
                        sim_index.insert(chunk_id, reduced.sketch);
                        page_base_anchor.insert(*pid, chunk_id);
                    }
                }
                PayloadKind::DeltaCompressed { .. } | PayloadKind::DeltaThenLz { .. } => {
                    delta_pages += 1;
                }
            }

            let (kind_tag, base_id) = kind_to_tag_and_base(reduced.kind);
            let meta = StoredChunkMeta {
                chunk_id,
                sha256: sha256_digest,
                kind_tag,
                base_id,
                original_len: PAGE_BYTES as u32,
                payload_len: reduced.payload.len() as u32,
                stream,
            };
            compressed_payload_bytes += reduced.payload.len() as u64;
            writer.put_chunk(meta, &reduced.payload)?;
            latest_chunk_for_page.insert(*pid, chunk_id);
        }

        drop(base_pages);
        drop(page_base_anchor);
        drop(sim_index);

        let active_spilled_pages = latest_chunk_for_page.len();
        writer.set_file_entries(build_compact_manifest(&latest_chunk_for_page));
        let (_written_bytes, st) = writer.finish()?;

        let batch_stats = SpillBatchStats {
            pages_evicted: batch.len(),
            logical_bytes: (batch.len() * PAGE_BYTES) as u64,
            compressed_payload_bytes,
            lz_pages,
            delta_pages,
            raw_entropy_bypass_pages,
            stream_page_counts,
        };
        let fin_stats = FinalizedSpillStats {
            total_chunk_records: next_chunk_id as usize,
            active_spilled_pages,
            superblocks_written: st.superblocks_written,
            stream_superblocks: st.stream_superblocks,
            payload_bytes: st.payload_bytes,
            container_bytes: st.container_bytes,
            learned_index_bytes: st.learned_index_bytes,
            raw_index_bytes: st.raw_index_bytes,
        };
        Ok((batch_stats, fin_stats))
    }

    fn sync_manifest_and_release_scratch(&mut self) {
        let manifest = build_compact_manifest(&self.latest_chunk_for_page);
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

    /// Saves the finalized 2 MiB-aligned `.fls` swap container (with serialized on-disk `LeaFTL`
    /// `LearnedIndex` + compact binary manifest) to `path`.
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

enum SpillReaderBackend {
    /// Disk-backed `O(1)` positioned reader using a mounted `SuperblockFileReader` + serialized on-disk `LearnedIndex`.
    /// Keeps the mounted `SuperblockFileReader` cached across single-page demand faults (`0` `File::open` and
    /// `0` `LearnedIndex` re-deserialization per 4 KiB page fault!) while automatically releasing the OS file handle
    /// upon `restore_all_into_pool` (or explicit `release_file_handle`) so Windows NTFS `remove_dir_all` never hits `DELETE_PENDING`.
    PositionedFile {
        path: PathBuf,
        stats: StoreStats,
        reader_mount_ram_bytes: usize,
        learned_index: LearnedIndex,
        cached_reader: RwLock<Option<SuperblockFileReader>>,
    },
    /// In-memory byte-slice container backend (`load_from_bytes`).
    InMemory(SuperblockStore),
}

/// Tier-4 Cold Spill Reader restoring spilled 4 KB pages from a `.fls` container back into [`VirtualRamPool`].
pub struct HyperRamSpillReader {
    backend: SpillReaderBackend,
    page_to_chunk: HashMap<PageId, u32>,
}

impl HyperRamSpillReader {
    /// Mounts and verifies a `.fls` swap container on disk via [`SuperblockFileReader::open`] in `< 1 ms`
    /// `O(M)` RAM (reading ONLY the header, 112B hierarchical footer, serialized `LeaFTL` `LearnedIndex`,
    /// and compact swap manifest — **never** calling `std::fs::read` on the `.fls` superblocks!).
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let reader = SuperblockFileReader::open(path)?;
        let stats = reader.stats();
        let reader_mount_ram_bytes = reader.mount_ram_bytes();
        let learned_index = reader.learned_index().clone();
        let manifest = reader.read_manifest()?;

        let page_to_chunk = parse_swap_manifest_entries(&manifest)?;
        Ok(Self {
            backend: SpillReaderBackend::PositionedFile {
                path: path.to_path_buf(),
                stats,
                reader_mount_ram_bytes,
                learned_index,
                cached_reader: RwLock::new(Some(reader)),
            },
            page_to_chunk,
        })
    }

    /// Explicitly closes any cached OS file handle for disk-backed readers (useful on Windows NTFS
    /// before unlinking a parent directory while keeping this `HyperRamSpillReader` alive; subsequent
    /// `decode_spilled_page` calls lazily re-open the container if still present).
    pub fn release_file_handle(&self) {
        if let SpillReaderBackend::PositionedFile { cached_reader, .. } = &self.backend {
            if let Ok(mut guard) = cached_reader.write() {
                *guard = None;
            }
        }
    }

    fn with_positioned_reader<T, F>(
        path: &Path,
        cached_reader: &RwLock<Option<SuperblockFileReader>>,
        f: F,
    ) -> Result<T, String>
    where
        F: FnOnce(&SuperblockFileReader) -> Result<T, String>,
    {
        {
            let guard = cached_reader
                .read()
                .map_err(|_| "spill reader RwLock poisoned".to_string())?;
            if let Some(ref reader) = *guard {
                return f(reader);
            }
        }
        {
            let mut wguard = cached_reader
                .write()
                .map_err(|_| "spill reader RwLock poisoned".to_string())?;
            if wguard.is_none() {
                *wguard = Some(SuperblockFileReader::open(path)?);
            }
        }
        let guard = cached_reader
            .read()
            .map_err(|_| "spill reader RwLock poisoned".to_string())?;
        if let Some(ref reader) = *guard {
            return f(reader);
        }
        let temp = SuperblockFileReader::open(path)?;
        f(&temp)
    }

    /// Loads and verifies a `.fls` swap container from an in-memory byte slice.
    pub fn load_from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let store = SuperblockStore::load_from_bytes(bytes)?;
        let page_to_chunk = parse_swap_manifest_entries(store.files())?;
        Ok(Self {
            backend: SpillReaderBackend::InMemory(store),
            page_to_chunk,
        })
    }

    /// Returns `true` when backed by positioned disk reads (`SuperblockFileReader` + `LeaFTL LearnedIndex`)
    /// rather than an in-RAM copy of the `.fls` container.
    #[inline]
    pub fn is_positioned_file_reader(&self) -> bool {
        matches!(self.backend, SpillReaderBackend::PositionedFile { .. })
    }

    /// Approximate in-RAM footprint of this mounted reader (excluding superblock payloads on disk).
    pub fn mount_ram_bytes(&self) -> usize {
        let map_bytes = self.page_to_chunk.capacity() * (size_of::<PageId>() + size_of::<u32>());
        match &self.backend {
            SpillReaderBackend::PositionedFile {
                reader_mount_ram_bytes,
                learned_index,
                ..
            } => size_of::<Self>() + *reader_mount_ram_bytes + learned_index.memory_bytes() + map_bytes,
            SpillReaderBackend::InMemory(store) => {
                size_of::<Self>() + (store.stats().container_bytes as usize) + map_bytes
            }
        }
    }

    /// Pure in-RAM `O(log M)` `LeaFTL LearnedIndex` lookup returning the exact `.fls` byte offset
    /// of `pid`'s latest spilled chunk (`0` disk I/O).
    pub fn lookup_page_offset(&self, pid: PageId) -> Option<u64> {
        let &cid = self.page_to_chunk.get(&pid)?;
        match &self.backend {
            SpillReaderBackend::PositionedFile { learned_index, .. } => learned_index.lookup(cid),
            SpillReaderBackend::InMemory(store) => store.lookup_chunk_offset(cid),
        }
    }

    /// Number of active spilled pages indexed in the loaded `.fls` container.
    pub fn spilled_page_count(&self) -> usize {
        self.page_to_chunk.len()
    }

    /// Returns container and `LearnedIndex` statistics.
    pub fn stats(&self) -> StoreStats {
        match &self.backend {
            SpillReaderBackend::PositionedFile { stats, .. } => stats.clone(),
            SpillReaderBackend::InMemory(store) => store.stats(),
        }
    }

    /// Decodes a single 4 KB page by `PageId` (using `O(1)` `LeaFTL` positioned reads when disk-backed)
    /// and verifies its cryptographic SHA-256 digest.
    pub fn decode_spilled_page(&self, pid: PageId) -> Result<[u8; PAGE_BYTES], String> {
        let &cid = self
            .page_to_chunk
            .get(&pid)
            .ok_or_else(|| format!("PageId({}) not found in spill container", pid.0))?;

        match &self.backend {
            SpillReaderBackend::PositionedFile {
                path,
                cached_reader,
                ..
            } => {
                let (expected_sha, page) =
                    Self::with_positioned_reader(path, cached_reader, |reader| {
                        let mut payload_buf = Vec::with_capacity(PAGE_BYTES);
                        let mut base_buf = Vec::new();
                        Self::decode_chunk_positioned_unverified(
                            reader,
                            cid,
                            &mut payload_buf,
                            &mut base_buf,
                            None,
                        )
                    })?;
                let actual_sha = sha256_page(&page);
                if actual_sha != expected_sha {
                    return Err(format!("SHA-256 integrity mismatch on spilled chunk {cid}"));
                }
                Ok(page)
            }
            SpillReaderBackend::InMemory(store) => {
                let (expected_sha, page) = Self::decode_chunk_in_memory_unverified(store, cid)?;
                let actual_sha = sha256_page(&page);
                if actual_sha != expected_sha {
                    return Err(format!("SHA-256 integrity mismatch on spilled chunk {cid}"));
                }
                Ok(page)
            }
        }
    }

    fn decode_chunk_positioned_unverified(
        reader: &SuperblockFileReader,
        chunk_id: u32,
        payload_buf: &mut Vec<u8>,
        base_payload_buf: &mut Vec<u8>,
        mut base_cache: Option<&mut HashMap<u32, Box<[u8; PAGE_BYTES]>>>,
    ) -> Result<([u8; 32], [u8; PAGE_BYTES]), String> {
        let meta = reader
            .read_chunk_into(chunk_id, payload_buf)?
            .ok_or_else(|| format!("missing chunk_id={chunk_id} in SuperblockFileReader"))?;

        let kind = tag_to_kind(meta.kind_tag, meta.base_id)?;
        let decoded_vec = match kind {
            PayloadKind::Raw | PayloadKind::LzCompressed => {
                restore_chunk(kind, payload_buf, meta.original_len as usize, None)?
            }
            PayloadKind::DeltaCompressed { base_id } | PayloadKind::DeltaThenLz { base_id } => {
                if let Some(ref cache) = base_cache {
                    if let Some(cached_base) = cache.get(&base_id) {
                        let out = restore_chunk(
                            kind,
                            payload_buf,
                            meta.original_len as usize,
                            Some(cached_base.as_slice()),
                        )?;
                        return Self::finalize_page_array(chunk_id, meta.sha256, &out);
                    }
                }

                let base_meta = reader
                    .read_chunk_into(base_id, base_payload_buf)?
                    .ok_or_else(|| {
                        format!("missing delta base_id={base_id} for chunk {chunk_id}")
                    })?;
                let base_kind = tag_to_kind(base_meta.kind_tag, base_meta.base_id)?;
                if matches!(
                    base_kind,
                    PayloadKind::DeltaCompressed { .. } | PayloadKind::DeltaThenLz { .. }
                ) {
                    return Err(format!(
                        "corrupt delta chain: base_id={base_id} must be depth-0 Raw/Lz"
                    ));
                }
                let base_vec = restore_chunk(
                    base_kind,
                    base_payload_buf,
                    base_meta.original_len as usize,
                    None,
                )?;
                if base_vec.len() == PAGE_BYTES {
                    if let Some(ref mut cache) = base_cache {
                        if cache.len() < MAX_RESTORE_BASE_CACHE {
                            let mut base_arr = Box::new([0u8; PAGE_BYTES]);
                            base_arr.copy_from_slice(&base_vec);
                            cache.insert(base_id, base_arr);
                        }
                    }
                }
                restore_chunk(kind, payload_buf, meta.original_len as usize, Some(&base_vec))?
            }
        };

        Self::finalize_page_array(chunk_id, meta.sha256, &decoded_vec)
    }

    fn decode_chunk_in_memory_unverified(
        store: &SuperblockStore,
        chunk_id: u32,
    ) -> Result<([u8; 32], [u8; PAGE_BYTES]), String> {
        let (meta, payload) = store
            .get_chunk(chunk_id)
            .ok_or_else(|| format!("missing chunk_id={chunk_id} in SuperblockStore"))?;

        let kind = tag_to_kind(meta.kind_tag, meta.base_id)?;
        let decoded_vec = match kind {
            PayloadKind::Raw | PayloadKind::LzCompressed => {
                restore_chunk(kind, payload, meta.original_len as usize, None)?
            }
            PayloadKind::DeltaCompressed { base_id } | PayloadKind::DeltaThenLz { base_id } => {
                let (base_meta, base_payload) = store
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

        Self::finalize_page_array(chunk_id, meta.sha256, &decoded_vec)
    }

    #[inline]
    fn finalize_page_array(
        chunk_id: u32,
        expected_sha: [u8; 32],
        decoded: &[u8],
    ) -> Result<([u8; 32], [u8; PAGE_BYTES]), String> {
        if decoded.len() != PAGE_BYTES {
            return Err(format!(
                "restored page size mismatch for chunk {chunk_id}: got {}, expected {PAGE_BYTES}",
                decoded.len()
            ));
        }
        let mut page = [0u8; PAGE_BYTES];
        page.copy_from_slice(decoded);
        Ok((expected_sha, page))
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

    /// Restores all active spilled pages in the container back into `pool`, batching cryptographic
    /// SHA-256 verification via `vector_cdc::sha256_batch` (`SHA-NI` / `AVX2 8-Way` SIMD) and
    /// caching shared depth-0 delta anchors across positioned reads.
    pub fn restore_all_into_pool(&self, pool: &mut VirtualRamPool) -> Result<usize, String> {
        let mut pairs: Vec<(PageId, u32)> = self
            .page_to_chunk
            .iter()
            .map(|(&pid, &cid)| (pid, cid))
            .collect();
        pairs.sort_unstable_by_key(|(p, _)| p.0);

        match &self.backend {
            SpillReaderBackend::PositionedFile {
                path,
                cached_reader,
                ..
            } => {
                let res = Self::with_positioned_reader(path, cached_reader, |reader| {
                    let mut payload_buf = Vec::with_capacity(PAGE_BYTES);
                    let mut base_payload_buf = Vec::with_capacity(PAGE_BYTES);
                    let mut base_cache: HashMap<u32, Box<[u8; PAGE_BYTES]>> = HashMap::new();

                    for group in pairs.chunks(RESTORE_SHA_BATCH) {
                        let mut decoded_batch: Vec<(PageId, u32, [u8; 32], [u8; PAGE_BYTES])> =
                            Vec::with_capacity(group.len());
                        for &(pid, cid) in group {
                            let (expected_sha, page) = Self::decode_chunk_positioned_unverified(
                                reader,
                                cid,
                                &mut payload_buf,
                                &mut base_payload_buf,
                                Some(&mut base_cache),
                            )?;
                            decoded_batch.push((pid, cid, expected_sha, page));
                        }

                        let actual_shas = {
                            let slices: Vec<&[u8]> = decoded_batch
                                .iter()
                                .map(|(_, _, _, p)| p.as_slice())
                                .collect();
                            sha256_batch(&slices)
                        };
                        for ((pid, cid, expected_sha, page), actual_sha) in
                            decoded_batch.iter().zip(actual_shas)
                        {
                            if actual_sha != *expected_sha {
                                return Err(format!(
                                    "SHA-256 integrity mismatch on spilled chunk {cid}"
                                ));
                            }
                            if !pool.restore_spilled_page(*pid, page) {
                                return Err(format!(
                                    "VirtualRamPool::restore_spilled_page rejected PageId({})",
                                    pid.0
                                ));
                            }
                        }
                    }
                    Ok(())
                });
                // Release the OS file handle after bulk restoration so Windows NTFS callers can
                // immediately `remove_dir_all` temp directories even while `self` remains in scope.
                self.release_file_handle();
                res?;
            }
            SpillReaderBackend::InMemory(store) => {
                for group in pairs.chunks(RESTORE_SHA_BATCH) {
                    let mut decoded_batch: Vec<(PageId, u32, [u8; 32], [u8; PAGE_BYTES])> =
                        Vec::with_capacity(group.len());
                    for &(pid, cid) in group {
                        let (expected_sha, page) =
                            Self::decode_chunk_in_memory_unverified(store, cid)?;
                        decoded_batch.push((pid, cid, expected_sha, page));
                    }

                    let actual_shas = {
                        let slices: Vec<&[u8]> =
                            decoded_batch.iter().map(|(_, _, _, p)| p.as_slice()).collect();
                        sha256_batch(&slices)
                    };
                    for ((pid, cid, expected_sha, page), actual_sha) in
                        decoded_batch.iter().zip(actual_shas)
                    {
                        if actual_sha != *expected_sha {
                            return Err(format!("SHA-256 integrity mismatch on spilled chunk {cid}"));
                        }
                        if !pool.restore_spilled_page(*pid, page) {
                            return Err(format!(
                                "VirtualRamPool::restore_spilled_page rejected PageId({})",
                                pid.0
                            ));
                        }
                    }
                }
            }
        }

        Ok(pairs.len())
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

    #[test]
    fn test_v5_positioned_leaftl_single_page_restore_streaming_and_legacy_manifest_compat() {
        let dir = std::env::temp_dir();
        let pid_sys = std::process::id();
        let stream_fls = dir.join(format!("vmem_spill_v5_stream_{pid_sys}.fls"));
        let legacy_fls = dir.join(format!("vmem_spill_v5_legacy_{pid_sys}.fls"));

        // 1. Build 128 pages (including delta-similar pages & high-entropy pages) and stream via `SuperblockStreamWriter`
        let mut batch = Vec::with_capacity(128);
        for i in 0..128usize {
            let mut p = [0u8; PAGE_BYTES];
            if i % 8 == 7 {
                // High-entropy page
                let mut s = 0xDEAD_BEEF_1234_0000u64 ^ (i as u64);
                for ch in p.chunks_exact_mut(8) {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ch.copy_from_slice(&s.to_le_bytes());
                }
            } else {
                // Structured delta-friendly page family
                let fam = (i / 4) as u64;
                for (w, ch) in p.chunks_exact_mut(8).enumerate() {
                    let val = if w == 511 {
                        i as u64
                    } else {
                        0x0000_7FF7_0000_0000u64 + (fam << 16) + (w as u64) * 8
                    };
                    ch.copy_from_slice(&val.to_le_bytes());
                }
            }
            batch.push((PageId(i as u32), p));
        }

        let (b_stats, fin_stats) =
            HyperRamSpillStore::stream_evicted_batch_to_file(&batch, &stream_fls)
                .expect("stream_evicted_batch_to_file must succeed");
        assert_eq!(b_stats.pages_evicted, 128);
        assert!(b_stats.delta_pages > 0, "expected delta hits in streamed batch");
        assert!(fin_stats.container_bytes >= 2 * 1024 * 1024);

        // 2. Mount via `HyperRamSpillReader::load_from_file` -> MUST use `PositionedFile` (`< 64 KiB` RAM << 2 MiB container!)
        let reader = HyperRamSpillReader::load_from_file(&stream_fls).unwrap();
        assert!(reader.is_positioned_file_reader());
        assert!(
            reader.mount_ram_bytes() < 64 * 1024,
            "PositionedFile mount RAM ({}) must be << 2 MiB container ({})",
            reader.mount_ram_bytes(),
            fin_stats.container_bytes
        );
        assert_eq!(reader.spilled_page_count(), 128);

        // Verify `lookup_page_offset` via serialized LeaFTL LearnedIndex + single-page O(1) positioned restore!
        for &(pid, ref expected_page) in &[batch[0], batch[3], batch[7], batch[65], batch[127]] {
            assert!(reader.lookup_page_offset(pid).is_some());
            let got = reader.decode_spilled_page(pid).unwrap();
            assert_eq!(&got, expected_page);
        }
        let _ = std::fs::remove_file(&stream_fls);

        // 3. Backwards compatibility proof for legacy `"swap_page_000042.4k"` manifest format!
        let mut legacy_store = SuperblockStore::new();
        let sample_page = batch[42].1;
        legacy_store.put_chunk(
            StoredChunkMeta {
                chunk_id: 0,
                sha256: sha256_page(&sample_page),
                kind_tag: 0,
                base_id: 0,
                original_len: PAGE_BYTES as u32,
                payload_len: PAGE_BYTES as u32,
                stream: StreamTemp::ColdArchive,
            },
            &sample_page,
        );
        legacy_store.set_file_entries(vec![FileManifestEntry {
            relative_path: "swap_page_000042.4k".to_string(),
            size: PAGE_BYTES as u64,
            chunk_ids: vec![0],
        }]);
        legacy_store.save_to_file(&legacy_fls).unwrap();

        let legacy_reader = HyperRamSpillReader::load_from_file(&legacy_fls).unwrap();
        assert_eq!(legacy_reader.spilled_page_count(), 1);
        assert_eq!(legacy_reader.decode_spilled_page(PageId(42)).unwrap(), sample_page);
        let _ = std::fs::remove_file(&legacy_fls);

        // 4. Edge cases: empty spill container (0 pages) + on-disk single-chunk bit-flip corruption rejection!
        let empty_fls = dir.join(format!("vmem_spill_v5_empty_{pid_sys}.fls"));
        let mut empty_spill = HyperRamSpillStore::new();
        assert_eq!(empty_spill.spill_evicted_batch(&[]).pages_evicted, 0);
        let empty_fin = empty_spill.save_to_file(&empty_fls).unwrap();
        assert_eq!(empty_fin.active_spilled_pages, 0);
        let empty_reader = HyperRamSpillReader::load_from_file(&empty_fls).unwrap();
        assert_eq!(empty_reader.spilled_page_count(), 0);
        assert!(empty_reader.decode_spilled_page(PageId(0)).is_err());
        let mut empty_pool = VirtualRamPool::new();
        assert_eq!(empty_reader.restore_all_into_pool(&mut empty_pool).unwrap(), 0);
        let _ = std::fs::remove_file(&empty_fls);

        // Single-chunk bit-flip on disk must be caught on positioned `decode_spilled_page`
        // while leaving uncorrupted chunks readable!
        let tamper_fls = dir.join(format!("vmem_spill_v5_tamper_{pid_sys}.fls"));
        HyperRamSpillStore::stream_evicted_batch_to_file(&batch[..8], &tamper_fls).unwrap();
        let tamper_reader = HyperRamSpillReader::load_from_file(&tamper_fls).unwrap();
        let p4_off = tamper_reader.lookup_page_offset(PageId(4)).unwrap() as usize;
        let mut raw_disk = std::fs::read(&tamper_fls).unwrap();
        raw_disk[p4_off + 2] ^= 0x40;
        std::fs::write(&tamper_fls, &raw_disk).unwrap();
        assert!(tamper_reader.decode_spilled_page(PageId(4)).is_err());
        assert_eq!(tamper_reader.decode_spilled_page(PageId(0)).unwrap(), batch[0].1);
        tamper_reader.release_file_handle();
        let _ = std::fs::remove_file(&tamper_fls);

        // 5. Multi-threaded 8-thread concurrent `decode_spilled_page` stress on mounted `PositionedFile`
        //    + lazy re-open verification after `release_file_handle()`!
        let mt_fls = dir.join(format!("vmem_spill_v5_mt_{pid_sys}.fls"));
        HyperRamSpillStore::stream_evicted_batch_to_file(&batch, &mt_fls).unwrap();
        let mt_reader = HyperRamSpillReader::load_from_file(&mt_fls).unwrap();
        std::thread::scope(|s| {
            for tid in 0..8usize {
                let r_ref = &mt_reader;
                let b_ref = &batch;
                s.spawn(move || {
                    for step in 0..64usize {
                        let idx = (tid * 17 + step * 13) & 127;
                        let (pid, ref expected) = b_ref[idx];
                        let got = r_ref
                            .decode_spilled_page(pid)
                            .expect("concurrent positioned decode_spilled_page must succeed");
                        assert_eq!(&got, expected);
                    }
                });
            }
        });
        // Release handle explicitly, then verify subsequent single-page fault lazily re-opens cleanly!
        mt_reader.release_file_handle();
        assert_eq!(mt_reader.decode_spilled_page(batch[63].0).unwrap(), batch[63].1);
        mt_reader.release_file_handle();
        let _ = std::fs::remove_file(&mt_fls);
    }
}
