// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use delta_lz::{
    compute_sketch, reduce_chunk_with_sketch_cold, restore_chunk, OdessSketch, PayloadKind,
    ReducedChunk, SimilarityIndex,
};
use midas_store::{
    FileManifestEntry, MidasClassifier, StoreStats, StoredChunkMeta, StreamTemp,
    SuperblockFileReader, SuperblockStreamWriter,
};
use vector_cdc::{
    chunk_boundaries_avx2_or_scalar, chunk_bytes_single_thread, execute_parallel, fast_hash64,
    sha256, sha256_batch, ChunkConfig, ChunkRef, CuckooDedupTable, Sha256Hasher,
};

/// Default sampled Shannon entropy threshold (bits/byte) for EntropyGate.
pub const DEFAULT_ENTROPY_THRESHOLD: f32 = 7.65;

/// Bounded streaming wave byte budget (`4 MiB` raw wave + `<= 4 MiB` base cache + `<= 8 MiB` writer active/ring).
const STREAM_WAVE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum retained raw depth-0 base chunks for Odess delta similarity (`4 MiB`).
const MAX_SIM_BASE_CACHE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum retained decoded chunks during streaming `unpack_container` (`8 MiB`).
const MAX_UNPACK_CACHE_BYTES: usize = 8 * 1024 * 1024;

/// Summary report returned by [`pack_dir`].
#[derive(Debug, Clone)]
pub struct PackReport {
    pub files_packed: usize,
    pub total_logical_bytes: u64,
    pub total_chunks: usize,
    pub unique_chunks: usize,
    pub dedup_saved_bytes: u64,
    pub entropy_bypassed_chunks: usize,
    pub delta_chunks: usize,
    pub lz_chunks: usize,
    pub raw_chunks: usize,
    pub container_bytes: u64,
    pub elapsed_sec: f64,
    pub store_stats: StoreStats,
}

/// Summary report returned by [`unpack_container`].
#[derive(Debug, Clone)]
pub struct UnpackReport {
    pub files_restored: usize,
    pub total_bytes_restored: u64,
    pub chunks_verified: usize,
    pub elapsed_sec: f64,
}

/// Summary report returned by [`sync_dir`].
#[derive(Debug, Clone)]
pub struct SyncReport {
    pub files_synced: usize,
    pub total_logical_bytes: u64,
    pub total_chunks: usize,
    pub reused_chunks: usize,
    pub reused_bytes: u64,
    pub new_or_changed_chunks: usize,
    pub delta_encoded_chunks: usize,
    pub wire_bytes_transferred: u64,
    pub updated_container_bytes: u64,
    pub elapsed_sec: f64,
}

fn is_metadata_like(rel_path: &str) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    lower.ends_with(".json")
        || lower.ends_with(".toml")
        || lower.ends_with(".yaml")
        || lower.ends_with(".yml")
        || lower.ends_with(".ini")
        || lower.ends_with(".cfg")
        || lower.ends_with(".conf")
        || lower.ends_with(".xml")
        || lower.ends_with(".md")
        || lower.ends_with(".lock")
}

/// Recursively collect all regular files under `root`, sorted deterministically by `/` relative path.
pub fn collect_files(root: &Path) -> io::Result<Vec<(String, PathBuf)>> {
    if !root.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("source path is not a directory: {}", root.display()),
        ));
    }
    let mut out = Vec::new();
    collect_recursive(root, root, &mut out)?;
    out.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

fn collect_recursive(
    root: &Path,
    current: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> io::Result<()> {
    for entry in fs::read_dir(current)? {
        let entry = entry?;
        let path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_dir() {
            collect_recursive(root, &path, out)?;
        } else if ft.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            out.push((rel_str, path));
        }
    }
    Ok(())
}

/// Compute `(relative_path, size, sha256)` for every file in `dir`, sorted by relative path,
/// streaming large files in 1 MiB windows so hashing never OOMs on huge files.
pub fn hash_directory_sha256(dir: &Path) -> io::Result<Vec<(String, u64, [u8; 32])>> {
    let files = collect_files(dir)?;
    let mut out = Vec::with_capacity(files.len());
    let mut stream_buf = Vec::new();
    for (rel, path) in files {
        let meta = fs::metadata(&path)?;
        if meta.len() <= 1024 * 1024 {
            let data = fs::read(&path)?;
            let digest = sha256(&data);
            out.push((rel, data.len() as u64, digest));
        } else {
            if stream_buf.is_empty() {
                stream_buf.resize(1024 * 1024, 0u8);
            }
            let mut f = File::open(&path)?;
            let mut hasher = Sha256Hasher::new();
            let mut total = 0u64;
            loop {
                let n = f.read(&mut stream_buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&stream_buf[..n]);
                total += n as u64;
            }
            out.push((rel, total, hasher.finalize()));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 64-Shard Cuckoo-Gated Exact SHA-256 Dedup Index
// ---------------------------------------------------------------------------

struct DedupShard {
    cuckoo: CuckooDedupTable,
    entries: Vec<([u8; 32], u32)>,
}

impl DedupShard {
    fn new() -> Self {
        Self {
            cuckoo: CuckooDedupTable::with_capacity(128),
            entries: Vec::new(),
        }
    }

    #[inline]
    fn find(&self, fast_hash: u64, sha256: &[u8; 32]) -> Option<u32> {
        let idx = self
            .cuckoo
            .find_verified(fast_hash, |local_idx| {
                self.entries[local_idx as usize].0 == *sha256
            })?;
        Some(self.entries[idx as usize].1)
    }

    #[inline]
    fn insert(&mut self, fast_hash: u64, sha256: [u8; 32], chunk_id: u32) {
        let local_idx = self.entries.len() as u32;
        self.entries.push((sha256, chunk_id));
        self.cuckoo.insert(fast_hash, local_idx);
    }
}

struct ShardedDedupIndex {
    shards: Vec<DedupShard>,
}

impl ShardedDedupIndex {
    fn new() -> Self {
        Self {
            shards: (0..64).map(|_| DedupShard::new()).collect(),
        }
    }

    #[inline]
    fn shard_idx(fast_hash: u64, sha256: &[u8; 32]) -> usize {
        let mix = if fast_hash != 0 {
            fast_hash
        } else {
            u64::from_le_bytes(sha256[0..8].try_into().unwrap())
        };
        (mix as usize) & 63
    }

    #[inline]
    fn find(&self, fast_hash: u64, sha256: &[u8; 32]) -> Option<u32> {
        let s = Self::shard_idx(fast_hash, sha256);
        self.shards[s].find(fast_hash, sha256)
    }

    #[inline]
    fn insert(&mut self, fast_hash: u64, sha256: [u8; 32], chunk_id: u32) {
        let s = Self::shard_idx(fast_hash, &sha256);
        self.shards[s].insert(fast_hash, sha256, chunk_id);
    }
}

// ---------------------------------------------------------------------------
// Sharded Odess Similarity Index + Bounded <= 4 MiB Base Chunk Ring Cache
// ---------------------------------------------------------------------------

struct BoundedSimilarityCache {
    sim: SimilarityIndex,
    bases: HashMap<u32, (OdessSketch, Arc<Vec<u8>>)>,
    fifo: VecDeque<u32>,
    cached_bytes: usize,
    max_bytes: usize,
}

impl BoundedSimilarityCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            sim: SimilarityIndex::new(),
            bases: HashMap::new(),
            fifo: VecDeque::new(),
            cached_bytes: 0,
            max_bytes,
        }
    }

    #[inline]
    fn find_base(&self, sketch: &OdessSketch) -> Option<(u32, Arc<Vec<u8>>)> {
        let bid = self.sim.find_similar(sketch)?;
        let (_, arc) = self.bases.get(&bid)?;
        Some((bid, Arc::clone(arc)))
    }

    fn insert_base(&mut self, base_id: u32, sketch: OdessSketch, raw: Arc<Vec<u8>>) {
        let len = raw.len();
        if len > self.max_bytes {
            return;
        }
        while self.cached_bytes + len > self.max_bytes {
            let Some(old_id) = self.fifo.pop_front() else {
                break;
            };
            if let Some((old_sketch, old_buf)) = self.bases.remove(&old_id) {
                self.cached_bytes = self.cached_bytes.saturating_sub(old_buf.len());
                self.sim.remove_if_matches(old_id, &old_sketch);
            }
        }
        self.sim.insert(base_id, sketch);
        self.cached_bytes += len;
        self.bases.insert(base_id, (sketch, raw));
        self.fifo.push_back(base_id);
    }
}

// ---------------------------------------------------------------------------
// Bounded Decoded Chunk Cache for Streaming Unpack (<= 8 MiB)
// ---------------------------------------------------------------------------

struct BoundedDecodedCache {
    map: HashMap<u32, Arc<Vec<u8>>>,
    fifo: VecDeque<u32>,
    cached_bytes: usize,
    max_bytes: usize,
}

impl BoundedDecodedCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            fifo: VecDeque::new(),
            cached_bytes: 0,
            max_bytes,
        }
    }

    #[inline]
    fn get(&self, cid: u32) -> Option<Arc<Vec<u8>>> {
        self.map.get(&cid).cloned()
    }

    fn insert(&mut self, cid: u32, data: Arc<Vec<u8>>) {
        if self.map.contains_key(&cid) {
            return;
        }
        let len = data.len();
        if len > self.max_bytes {
            return;
        }
        while self.cached_bytes + len > self.max_bytes {
            let Some(old_id) = self.fifo.pop_front() else {
                break;
            };
            if let Some(old_arc) = self.map.remove(&old_id) {
                self.cached_bytes = self.cached_bytes.saturating_sub(old_arc.len());
            }
        }
        self.cached_bytes += len;
        self.map.insert(cid, data);
        self.fifo.push_back(cid);
    }
}

struct VerifiedChunkTracker {
    bits: Vec<u64>,
    sparse: HashSet<u32>,
    count: usize,
}

impl VerifiedChunkTracker {
    fn with_expected(expected_chunks: usize) -> Self {
        let words = expected_chunks.saturating_add(1024).div_ceil(64);
        Self {
            bits: vec![0u64; words],
            sparse: HashSet::new(),
            count: 0,
        }
    }

    #[inline]
    fn mark_verified(&mut self, cid: u32) {
        let word_idx = (cid as usize) >> 6;
        let mask = 1u64 << (cid & 63);
        if word_idx < self.bits.len() {
            if (self.bits[word_idx] & mask) == 0 {
                self.bits[word_idx] |= mask;
                self.count += 1;
            }
        } else if self.sparse.insert(cid) {
            self.count += 1;
        }
    }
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
fn tag_and_base_to_kind(tag: u8, base_id: u32) -> Result<PayloadKind, String> {
    match tag {
        0 => Ok(PayloadKind::Raw),
        1 => Ok(PayloadKind::LzCompressed),
        2 => Ok(PayloadKind::DeltaCompressed { base_id }),
        3 => Ok(PayloadKind::DeltaThenLz { base_id }),
        _ => Err(format!("unknown payload kind_tag: {tag}")),
    }
}

#[inline]
fn reduce_chunk_fast(
    data: &[u8],
    sketch: OdessSketch,
    base_lookup: Option<(u32, &[u8])>,
    entropy_threshold: f32,
    cold_archive: bool,
) -> ReducedChunk {
    let red =
        reduce_chunk_with_sketch_cold(data, sketch, base_lookup, entropy_threshold, cold_archive);

    #[cfg(debug_assertions)]
    if red.kind != PayloadKind::Raw {
        let base_slice = base_lookup.map(|(_, b)| b);
        let restored = restore_chunk(red.kind, &red.payload, data.len(), base_slice)
            .expect("debug roundtrip restore failed");
        debug_assert_eq!(restored.as_slice(), data);
    }

    red
}

// ---------------------------------------------------------------------------
// Wave Preparation Helpers (Flat Persistent Pool, Zero Nested Thread Spawns)
// ---------------------------------------------------------------------------

struct WaveChunk {
    cref: ChunkRef,
    sketch: OdessSketch,
}

struct WaveSmallFile {
    file_idx: usize,
    is_meta: bool,
    data: Vec<u8>,
    chunks: Vec<WaveChunk>,
}

fn prepare_small_file_wave(
    batch: &[(usize, String, PathBuf, u64)],
    cfg: &ChunkConfig,
) -> io::Result<Vec<WaveSmallFile>> {
    if batch.is_empty() {
        return Ok(Vec::new());
    }
    let slots: Vec<Mutex<Option<io::Result<WaveSmallFile>>>> =
        (0..batch.len()).map(|_| Mutex::new(None)).collect();

    execute_parallel(batch.len(), |i| {
        let (file_idx, ref rel, ref path, _) = batch[i];
        let res = fs::read(path).map(|data| {
            let crefs = chunk_bytes_single_thread(&data, cfg);
            let chunks = crefs
                .into_iter()
                .map(|cref| {
                    let sl = &data[cref.offset..cref.offset + cref.length];
                    WaveChunk {
                        sketch: compute_sketch(sl),
                        cref,
                    }
                })
                .collect();
            WaveSmallFile {
                file_idx,
                is_meta: is_metadata_like(rel),
                data,
                chunks,
            }
        });
        *slots[i].lock().unwrap() = Some(res);
    });

    let mut out = Vec::with_capacity(batch.len());
    for s in slots {
        out.push(s.into_inner().unwrap().expect("missing wave slot")?);
    }
    Ok(out)
}

/// Prepare a `<= 4 MiB` window of a large file (`> 4 MiB`) using bit-exact CDC tail carry-over
/// and parallel `sha256_batch` + `fast_hash64` + `compute_sketch` on the persistent worker pool.
fn prepare_large_window_chunks(window: &[u8], committed_cuts: &[usize]) -> Vec<WaveChunk> {
    let n = committed_cuts.len();
    if n == 0 {
        return Vec::new();
    }
    let mut bounds = Vec::with_capacity(n);
    let mut start = 0usize;
    for &end in committed_cuts {
        bounds.push((start, end));
        start = end;
    }

    let workers = vector_cdc::global_worker_pool()
        .worker_count()
        .min(n.div_ceil(8))
        .max(1);
    if workers <= 1 {
        let slices: Vec<&[u8]> = bounds.iter().map(|&(s, e)| &window[s..e]).collect();
        let shas = sha256_batch(&slices);
        return bounds
            .into_iter()
            .zip(shas)
            .map(|((s, e), sh)| {
                let sl = &window[s..e];
                WaveChunk {
                    cref: ChunkRef {
                        offset: s,
                        length: e - s,
                        fast_hash: fast_hash64(sl),
                        sha256: sh,
                    },
                    sketch: compute_sketch(sl),
                }
            })
            .collect();
    }

    let per_w = n.div_ceil(workers);
    let parts_n = n.div_ceil(per_w);
    let parts: Vec<Mutex<Vec<WaveChunk>>> =
        (0..parts_n).map(|_| Mutex::new(Vec::new())).collect();

    execute_parallel(parts_n, |wid| {
        let s_i = wid * per_w;
        let e_i = (s_i + per_w).min(n);
        let sub_bounds = &bounds[s_i..e_i];
        let slices: Vec<&[u8]> = sub_bounds.iter().map(|&(s, e)| &window[s..e]).collect();
        let shas = sha256_batch(&slices);
        let local: Vec<WaveChunk> = sub_bounds
            .iter()
            .zip(shas)
            .map(|(&(s, e), sh)| {
                let sl = &window[s..e];
                WaveChunk {
                    cref: ChunkRef {
                        offset: s,
                        length: e - s,
                        fast_hash: fast_hash64(sl),
                        sha256: sh,
                    },
                    sketch: compute_sketch(sl),
                }
            })
            .collect();
        *parts[wid].lock().unwrap() = local;
    });

    let mut out = Vec::with_capacity(n);
    for p in parts {
        out.extend(p.into_inner().unwrap());
    }
    out
}

struct ReduceTask<'a> {
    chunk_id: u32,
    data: &'a [u8],
    sketch: OdessSketch,
    sha256: [u8; 32],
    stream: StreamTemp,
    base: Option<(u32, Arc<Vec<u8>>)>,
    /// Present during `sync_dir` for new/changed unique chunks against `existing_container`.
    sync_wire_probe: Option<Option<(u32, Arc<Vec<u8>>)>>,
}

struct ReduceOutcome {
    reduced: ReducedChunk,
    sync_wire: Option<(u64, bool)>,
}

fn execute_reduce_tasks(tasks: &[ReduceTask<'_>]) -> Vec<ReduceOutcome> {
    if tasks.is_empty() {
        return Vec::new();
    }
    let slots: Vec<Mutex<Option<ReduceOutcome>>> =
        (0..tasks.len()).map(|_| Mutex::new(None)).collect();

    execute_parallel(tasks.len(), |idx| {
        let t = &tasks[idx];
        let is_cold = t.stream == StreamTemp::ColdArchive;
        let base_ref = t.base.as_ref().map(|(bid, arc)| (*bid, arc.as_slice()));
        let reduced = reduce_chunk_fast(
            t.data,
            t.sketch,
            base_ref,
            DEFAULT_ENTROPY_THRESHOLD,
            is_cold,
        );

        let sync_wire = t.sync_wire_probe.as_ref().map(|ext_base_opt| match ext_base_opt {
            Some((ebid, earc)) => {
                let wire_red = reduce_chunk_fast(
                    t.data,
                    t.sketch,
                    Some((*ebid, earc.as_slice())),
                    DEFAULT_ENTROPY_THRESHOLD,
                    false,
                );
                let is_delta = matches!(
                    wire_red.kind,
                    PayloadKind::DeltaCompressed { .. } | PayloadKind::DeltaThenLz { .. }
                );
                (wire_red.payload.len() as u64, is_delta)
            }
            None => {
                // Reuse already-reduced standalone chunk length when `reduced` wasn't delta-coded against updated_sim!
                match reduced.kind {
                    PayloadKind::Raw | PayloadKind::LzCompressed => {
                        (reduced.payload.len() as u64, false)
                    }
                    PayloadKind::DeltaCompressed { .. } | PayloadKind::DeltaThenLz { .. } => {
                        let wire_red = reduce_chunk_fast(
                            t.data,
                            t.sketch,
                            None,
                            DEFAULT_ENTROPY_THRESHOLD,
                            false,
                        );
                        (wire_red.payload.len() as u64, false)
                    }
                }
            }
        });

        *slots[idx].lock().unwrap() = Some(ReduceOutcome { reduced, sync_wire });
    });

    slots
        .into_iter()
        .map(|s| s.into_inner().unwrap().expect("missing reduce outcome"))
        .collect()
}

// ---------------------------------------------------------------------------
// Bounded-RAM Streaming `pack_dir`
// ---------------------------------------------------------------------------

/// Pack a directory recursively into a FlashStream `.fls` container using all 5 layers
/// with bounded `<= 16 MiB` streaming superblock ring RAM and flat persistent worker pool execution.
pub fn pack_dir(src_dir: &Path, dest_container: &Path) -> Result<PackReport, String> {
    let t0 = Instant::now();
    let cfg = ChunkConfig::default();
    let raw_files = collect_files(src_dir).map_err(|e| format!("collect_files failed: {e}"))?;

    let mut files_with_sizes = Vec::with_capacity(raw_files.len());
    for (idx, (rel, path)) in raw_files.into_iter().enumerate() {
        let len = fs::metadata(&path)
            .map_err(|e| format!("metadata {} failed: {e}", path.display()))?
            .len();
        files_with_sizes.push((idx, rel, path, len));
    }

    let mut writer = SuperblockStreamWriter::create(dest_container)
        .map_err(|e| format!("create SuperblockStreamWriter failed: {e}"))?;
    let mut clf = MidasClassifier::new();
    let mut dedup = ShardedDedupIndex::new();
    let mut sim_cache = BoundedSimilarityCache::new(MAX_SIM_BASE_CACHE_BYTES);

    let mut manifest_entries: Vec<FileManifestEntry> = files_with_sizes
        .iter()
        .map(|(_, rel, _, _)| FileManifestEntry {
            relative_path: rel.clone(),
            size: 0,
            chunk_ids: Vec::new(),
        })
        .collect();

    let mut next_chunk_id: u32 = 0;
    let mut tick: u64 = 0;
    let mut total_logical_bytes = 0u64;
    let mut total_chunks = 0usize;
    let mut dedup_saved_bytes = 0u64;
    let mut entropy_bypassed_chunks = 0usize;
    let mut delta_chunks = 0usize;
    let mut lz_chunks = 0usize;
    let mut raw_chunks = 0usize;

    let mut f_cursor = 0usize;
    while f_cursor < files_with_sizes.len() {
        let (f_idx, ref rel, ref path, f_len) = files_with_sizes[f_cursor];

        // Case A: Single large file (> 4 MiB) -> stream through a 4 MiB rolling window with CDC tail carry-over!
        if f_len > STREAM_WAVE_BYTES as u64 {
            f_cursor += 1;
            let is_meta = is_metadata_like(rel);
            let mut file =
                File::open(path).map_err(|e| format!("open {} failed: {e}", path.display()))?;
            let mut carry = Vec::with_capacity(STREAM_WAVE_BYTES + cfg.max_size + 128);
            let mut read_scratch = vec![0u8; 256 * 1024];
            let mut actual_file_size = 0u64;
            let mut eof = false;

            loop {
                while !eof && carry.len() < STREAM_WAVE_BYTES + cfg.max_size + 64 {
                    let n = file
                        .read(&mut read_scratch)
                        .map_err(|e| format!("read {} failed: {e}", path.display()))?;
                    if n == 0 {
                        eof = true;
                    } else {
                        carry.extend_from_slice(&read_scratch[..n]);
                        actual_file_size += n as u64;
                    }
                }
                if carry.is_empty() {
                    break;
                }

                let all_cuts = chunk_boundaries_avx2_or_scalar(&carry, &cfg);
                let mut committed_cuts = Vec::with_capacity(all_cuts.len());
                let mut prev = 0usize;
                for &cut in &all_cuts {
                    if eof || prev + cfg.max_size + 64 <= carry.len() {
                        committed_cuts.push(cut);
                        prev = cut;
                    } else {
                        break;
                    }
                }
                if committed_cuts.is_empty() {
                    // Safety progress guarantee if `cfg.max_size` ever exceeded `STREAM_WAVE_BYTES`
                    committed_cuts.push(all_cuts[0]);
                    prev = all_cuts[0];
                }

                let wave_chunks = prepare_large_window_chunks(&carry[..prev], &committed_cuts);
                let mut tasks = Vec::new();
                for wc in &wave_chunks {
                    total_chunks += 1;
                    if let Some(existing_id) = dedup.find(wc.cref.fast_hash, &wc.cref.sha256) {
                        dedup_saved_bytes += wc.cref.length as u64;
                        manifest_entries[f_idx].chunk_ids.push(existing_id);
                    } else {
                        let cid = next_chunk_id;
                        next_chunk_id += 1;
                        let stream = clf.record_and_classify(wc.cref.fast_hash, tick, is_meta);
                        tick += 1;
                        let sl = &carry[wc.cref.offset..wc.cref.offset + wc.cref.length];
                        let base = sim_cache.find_base(&wc.sketch);
                        dedup.insert(wc.cref.fast_hash, wc.cref.sha256, cid);
                        if base.is_none() {
                            sim_cache.insert_base(cid, wc.sketch, Arc::new(sl.to_vec()));
                        }
                        manifest_entries[f_idx].chunk_ids.push(cid);
                        tasks.push(ReduceTask {
                            chunk_id: cid,
                            data: sl,
                            sketch: wc.sketch,
                            sha256: wc.cref.sha256,
                            stream,
                            base,
                            sync_wire_probe: None,
                        });
                    }
                }

                let outcomes = execute_reduce_tasks(&tasks);
                for (task, out) in tasks.iter().zip(outcomes.into_iter()) {
                    let red = out.reduced;
                    if task.base.is_none() && red.entropy > DEFAULT_ENTROPY_THRESHOLD {
                        entropy_bypassed_chunks += 1;
                    }
                    match red.kind {
                        PayloadKind::Raw => raw_chunks += 1,
                        PayloadKind::LzCompressed => lz_chunks += 1,
                        PayloadKind::DeltaCompressed { .. } | PayloadKind::DeltaThenLz { .. } => {
                            delta_chunks += 1
                        }
                    }
                    let (kind_tag, base_id) = kind_to_tag_and_base(red.kind);
                    let meta = StoredChunkMeta {
                        chunk_id: task.chunk_id,
                        sha256: task.sha256,
                        kind_tag,
                        base_id,
                        original_len: task.data.len() as u32,
                        payload_len: red.payload.len() as u32,
                        stream: task.stream,
                    };
                    writer
                        .put_chunk(meta, &red.payload)
                        .map_err(|e| format!("writer.put_chunk failed: {e}"))?;
                }

                carry.drain(..prev);
                if eof && carry.is_empty() {
                    break;
                }
            }

            manifest_entries[f_idx].size = actual_file_size;
            total_logical_bytes += actual_file_size;
            continue;
        }

        // Case B: Batch of small/medium files up to `STREAM_WAVE_BYTES` (4 MiB)
        let wave_start = f_cursor;
        let mut wave_bytes = 0usize;
        while f_cursor < files_with_sizes.len() {
            let next_len = files_with_sizes[f_cursor].3;
            if next_len > STREAM_WAVE_BYTES as u64 {
                break;
            }
            if f_cursor > wave_start && wave_bytes + (next_len as usize) > STREAM_WAVE_BYTES {
                break;
            }
            wave_bytes += next_len as usize;
            f_cursor += 1;
        }

        let prepared_wave = prepare_small_file_wave(&files_with_sizes[wave_start..f_cursor], &cfg)
            .map_err(|e| format!("prepare_small_file_wave failed: {e}"))?;

        let mut tasks = Vec::new();
        for wf in &prepared_wave {
            let f_size = wf.data.len() as u64;
            manifest_entries[wf.file_idx].size = f_size;
            total_logical_bytes += f_size;
            manifest_entries[wf.file_idx]
                .chunk_ids
                .reserve(wf.chunks.len());

            for wc in &wf.chunks {
                total_chunks += 1;
                if let Some(existing_id) = dedup.find(wc.cref.fast_hash, &wc.cref.sha256) {
                    dedup_saved_bytes += wc.cref.length as u64;
                    manifest_entries[wf.file_idx].chunk_ids.push(existing_id);
                } else {
                    let cid = next_chunk_id;
                    next_chunk_id += 1;
                    let stream = clf.record_and_classify(wc.cref.fast_hash, tick, wf.is_meta);
                    tick += 1;
                    let sl = &wf.data[wc.cref.offset..wc.cref.offset + wc.cref.length];
                    let base = sim_cache.find_base(&wc.sketch);
                    dedup.insert(wc.cref.fast_hash, wc.cref.sha256, cid);
                    if base.is_none() {
                        sim_cache.insert_base(cid, wc.sketch, Arc::new(sl.to_vec()));
                    }
                    manifest_entries[wf.file_idx].chunk_ids.push(cid);
                    tasks.push(ReduceTask {
                        chunk_id: cid,
                        data: sl,
                        sketch: wc.sketch,
                        sha256: wc.cref.sha256,
                        stream,
                        base,
                        sync_wire_probe: None,
                    });
                }
            }
        }

        let outcomes = execute_reduce_tasks(&tasks);
        for (task, out) in tasks.iter().zip(outcomes.into_iter()) {
            let red = out.reduced;
            if task.base.is_none() && red.entropy > DEFAULT_ENTROPY_THRESHOLD {
                entropy_bypassed_chunks += 1;
            }
            match red.kind {
                PayloadKind::Raw => raw_chunks += 1,
                PayloadKind::LzCompressed => lz_chunks += 1,
                PayloadKind::DeltaCompressed { .. } | PayloadKind::DeltaThenLz { .. } => {
                    delta_chunks += 1
                }
            }
            let (kind_tag, base_id) = kind_to_tag_and_base(red.kind);
            let meta = StoredChunkMeta {
                chunk_id: task.chunk_id,
                sha256: task.sha256,
                kind_tag,
                base_id,
                original_len: task.data.len() as u32,
                payload_len: red.payload.len() as u32,
                stream: task.stream,
            };
            writer
                .put_chunk(meta, &red.payload)
                .map_err(|e| format!("writer.put_chunk failed: {e}"))?;
        }
    }

    let files_packed = manifest_entries.len();
    writer.set_file_entries(manifest_entries);
    let (container_bytes, store_stats) = writer
        .finish()
        .map_err(|e| format!("SuperblockStreamWriter::finish failed: {e}"))?;

    Ok(PackReport {
        files_packed,
        total_logical_bytes,
        total_chunks,
        unique_chunks: next_chunk_id as usize,
        dedup_saved_bytes,
        entropy_bypassed_chunks,
        delta_chunks,
        lz_chunks,
        raw_chunks,
        container_bytes,
        elapsed_sec: t0.elapsed().as_secs_f64(),
        store_stats,
    })
}

// ---------------------------------------------------------------------------
// Bounded-RAM Positioned-I/O Streaming `unpack_container` (100% SHA-256 Verified)
// ---------------------------------------------------------------------------

fn safe_join_manifest_path(out_dir: &Path, rel_path: &str) -> Result<PathBuf, String> {
    if rel_path.is_empty() || rel_path.contains('\0') || rel_path.contains(':') {
        return Err(format!("invalid manifest relative_path: '{rel_path}'"));
    }
    let normalized = rel_path.replace('\\', "/");
    let mut clean = out_dir.to_path_buf();
    let mut pushed = false;
    for comp in Path::new(&normalized).components() {
        match comp {
            Component::Normal(seg) if !seg.is_empty() => {
                clean.push(seg);
                pushed = true;
            }
            Component::CurDir => {}
            _ => {
                return Err(format!(
                    "unsafe path traversal component in manifest relative_path: '{rel_path}'"
                ));
            }
        }
    }
    if !pushed {
        return Err(format!("empty normalized manifest relative_path: '{rel_path}'"));
    }
    Ok(clean)
}

fn restore_chunk_positioned(
    reader: &SuperblockFileReader,
    chunk_id: u32,
    cache: &mut BoundedDecodedCache,
    verified: &mut VerifiedChunkTracker,
    visiting: &mut HashSet<u32>,
) -> Result<Arc<Vec<u8>>, String> {
    if let Some(existing) = cache.get(chunk_id) {
        return Ok(existing);
    }
    if !visiting.insert(chunk_id) {
        return Err(format!("cyclic delta dependency at chunk_id {chunk_id}"));
    }

    let res = (|| -> Result<Arc<Vec<u8>>, String> {
        let (meta, payload) = reader
            .read_chunk(chunk_id)?
            .ok_or_else(|| format!("missing chunk_id {chunk_id} in container"))?;
        let kind = tag_and_base_to_kind(meta.kind_tag, meta.base_id)?;
        let base_arc = match kind {
            PayloadKind::DeltaCompressed { base_id } | PayloadKind::DeltaThenLz { base_id } => {
                Some(restore_chunk_positioned(
                    reader, base_id, cache, verified, visiting,
                )?)
            }
            PayloadKind::Raw | PayloadKind::LzCompressed => None,
        };

        let restored = restore_chunk(
            kind,
            &payload,
            meta.original_len as usize,
            base_arc.as_deref().map(Vec::as_slice),
        )?;

        let actual_sha = sha256(&restored);
        if actual_sha != meta.sha256 {
            return Err(format!(
                "SHA-256 verification failed for chunk_id {chunk_id}"
            ));
        }

        verified.mark_verified(chunk_id);
        let arc = Arc::new(restored);
        cache.insert(chunk_id, Arc::clone(&arc));
        Ok(arc)
    })();

    visiting.remove(&chunk_id);
    res
}

/// Unpack a FlashStream `.fls` container to `out_dir` using `O(M)`-mount [`SuperblockFileReader`]
/// positioned reads, bounded `<= 8 MiB` decoded chunk cache, and 100% `SHA-256` chunk verification.
pub fn unpack_container(src_container: &Path, out_dir: &Path) -> Result<UnpackReport, String> {
    const MAX_UNPACK_WAVE_BYTES: usize = MAX_UNPACK_CACHE_BYTES / 2; // 4 MiB wave <= 50% of cache so batch never self-evicts!
    let t0 = Instant::now();
    let reader = SuperblockFileReader::open(src_container)?;
    let manifest = reader.read_manifest()?;

    fs::create_dir_all(out_dir).map_err(|e| format!("create_dir_all out_dir failed: {e}"))?;

    let mut cache = BoundedDecodedCache::new(MAX_UNPACK_CACHE_BYTES);
    let mut verified = VerifiedChunkTracker::with_expected(reader.chunk_count());
    let mut visiting: HashSet<u32> = HashSet::new();
    let mut total_bytes_restored = 0u64;

    for entry in &manifest {
        let target_path = safe_join_manifest_path(out_dir, &entry.relative_path)?;
        if let Some(parent) = target_path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
        }
        let out_file = File::create(&target_path)
            .map_err(|e| format!("create {} failed: {e}", target_path.display()))?;
        let mut buf_writer = BufWriter::with_capacity(256 * 1024, out_file);
        let mut written_for_file = 0u64;

        // Batch-process chunks in bounded <= 4 MiB / 64-chunk windows for parallel decompression + SHA-256!
        for cid_batch in entry.chunk_ids.chunks(64) {
            if cid_batch.len() >= 8 {
                let mut uncached_ids = Vec::new();
                let mut seen_in_batch = HashSet::new();
                for &cid in cid_batch {
                    if cache.get(cid).is_none() && seen_in_batch.insert(cid) {
                        uncached_ids.push(cid);
                    }
                }

                // Parallel read + decompress + SHA-256 verify for standalone (`Raw`/`LzCompressed`) uncached chunks,
                // bounded by `MAX_UNPACK_WAVE_BYTES` (4 MiB) so oversized chunks never exceed RAM or evict peers!
                if uncached_ids.len() >= 8 {
                    let wave_budget = AtomicUsize::new(0);
                    let par_slots: Vec<Mutex<Option<Result<Option<(u32, Vec<u8>)>, String>>>> =
                        (0..uncached_ids.len()).map(|_| Mutex::new(None)).collect();

                    execute_parallel(uncached_ids.len(), |k| {
                        let cid = uncached_ids[k];
                        if wave_budget.load(Ordering::Relaxed) >= MAX_UNPACK_WAVE_BYTES {
                            *par_slots[k].lock().unwrap() = Ok(None).into();
                            return;
                        }
                        let res = (|| -> Result<Option<(u32, Vec<u8>)>, String> {
                            let (meta, payload) = reader
                                .read_chunk(cid)?
                                .ok_or_else(|| format!("missing chunk_id {cid} in container"))?;
                            let orig_len = meta.original_len as usize;
                            let kind = tag_and_base_to_kind(meta.kind_tag, meta.base_id)?;
                            match kind {
                                PayloadKind::Raw | PayloadKind::LzCompressed => {
                                    let prev =
                                        wave_budget.fetch_add(orig_len, Ordering::Relaxed);
                                    if prev >= MAX_UNPACK_WAVE_BYTES
                                        || orig_len > MAX_UNPACK_WAVE_BYTES
                                    {
                                        return Ok(None);
                                    }
                                    let restored =
                                        restore_chunk(kind, &payload, orig_len, None)?;
                                    if sha256(&restored) != meta.sha256 {
                                        return Err(format!(
                                            "SHA-256 verification failed for chunk_id {cid}"
                                        ));
                                    }
                                    Ok(Some((cid, restored)))
                                }
                                PayloadKind::DeltaCompressed { .. }
                                | PayloadKind::DeltaThenLz { .. } => Ok(None),
                            }
                        })();
                        *par_slots[k].lock().unwrap() = Some(res);
                    });

                    for s in par_slots {
                        if let Some((cid, vec_bytes)) = s.into_inner().unwrap().unwrap()? {
                            verified.mark_verified(cid);
                            cache.insert(cid, Arc::new(vec_bytes));
                        }
                    }
                }
            }

            for &cid in cid_batch {
                let arc =
                    restore_chunk_positioned(&reader, cid, &mut cache, &mut verified, &mut visiting)?;
                buf_writer
                    .write_all(&arc)
                    .map_err(|e| format!("write {} failed: {e}", target_path.display()))?;
                written_for_file += arc.len() as u64;
            }
        }

        if written_for_file != entry.size {
            return Err(format!(
                "file size mismatch for {}: got {}, expected {}",
                entry.relative_path, written_for_file, entry.size
            ));
        }
        buf_writer
            .flush()
            .map_err(|e| format!("flush {} failed: {e}", target_path.display()))?;
        total_bytes_restored += entry.size;
    }

    Ok(UnpackReport {
        files_restored: manifest.len(),
        total_bytes_restored,
        chunks_verified: verified.count,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    })
}

// ---------------------------------------------------------------------------
// Bounded-RAM Streaming `sync_dir`
// ---------------------------------------------------------------------------

fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn resolve_existing_base_on_demand(
    existing_reader: &SuperblockFileReader,
    existing_sim_index: &SimilarityIndex,
    existing_base_cache: &mut BoundedDecodedCache,
    sketch: &OdessSketch,
) -> Result<Option<(u32, Arc<Vec<u8>>)>, String> {
    let Some(ebid) = existing_sim_index.find_similar(sketch) else {
        return Ok(None);
    };
    if let Some(arc) = existing_base_cache.get(ebid) {
        return Ok(Some((ebid, arc)));
    }
    let Some((meta, payload)) = existing_reader.read_chunk(ebid)? else {
        return Ok(None);
    };
    let kind = tag_and_base_to_kind(meta.kind_tag, meta.base_id)?;
    if !matches!(kind, PayloadKind::Raw | PayloadKind::LzCompressed) {
        return Ok(None);
    }
    let raw = restore_chunk(kind, &payload, meta.original_len as usize, None)?;
    if sha256(&raw) != meta.sha256 {
        return Err(format!(
            "existing container SHA-256 mismatch on base chunk {ebid}"
        ));
    }
    let arc = Arc::new(raw);
    existing_base_cache.insert(ebid, Arc::clone(&arc));
    Ok(Some((ebid, arc)))
}

struct TempFileCleanup(Option<PathBuf>);

impl Drop for TempFileCleanup {
    fn drop(&mut self) {
        if let Some(ref p) = self.0 {
            let _ = fs::remove_file(p);
        }
    }
}

/// Incremental CDC + Odess Delta sync from `src_dir` against `existing_container` into `updated_container`
/// using `O(M)` positioned [`SuperblockFileReader`] metadata scan and bounded-RAM [`SuperblockStreamWriter`].
pub fn sync_dir(
    src_dir: &Path,
    existing_container: &Path,
    updated_container: &Path,
) -> Result<SyncReport, String> {
    const MAX_INDEXED_EXISTING_SKETCHES: usize = 131_072; // ~2 GiB of 16 KiB base chunks in <= 4 MiB index RAM
    const SEED_WAVE_BYTES: usize = 2 * 1024 * 1024;

    let t0 = Instant::now();
    let existing_reader = SuperblockFileReader::open(existing_container)
        .map_err(|e| format!("open existing_container failed: {e}"))?;

    // 1. Read Section B chunk metadata (72 B/chunk) for exact SHA-256 reuse set, and stream-index
    //    24-byte `OdessSketch`es across `existing_container` in bounded <= 2 MiB waves while retaining
    //    at most <= 4 MiB of decoded base chunks in `existing_base_cache` (fetching any uncached hit on demand!).
    let existing_metas = existing_reader.read_all_chunk_metas()?;
    let mut existing_shas: HashSet<[u8; 32]> = HashSet::with_capacity(existing_metas.len());
    let mut existing_sim_index = SimilarityIndex::new();
    let mut existing_base_cache = BoundedDecodedCache::new(MAX_SIM_BASE_CACHE_BYTES);
    let mut depth0_cids: Vec<(u32, usize)> = Vec::new();

    for m in &existing_metas {
        existing_shas.insert(m.sha256);
        if (m.kind_tag == 0 || m.kind_tag == 1)
            && depth0_cids.len() < MAX_INDEXED_EXISTING_SKETCHES
            && (m.original_len as usize) <= SEED_WAVE_BYTES
        {
            depth0_cids.push((m.chunk_id, m.original_len as usize));
        }
    }

    let mut d_cur = 0usize;
    while d_cur < depth0_cids.len() {
        let w_start = d_cur;
        let mut w_bytes = 0usize;
        while d_cur < depth0_cids.len() {
            let next_b = depth0_cids[d_cur].1;
            if d_cur > w_start && w_bytes + next_b > SEED_WAVE_BYTES {
                break;
            }
            w_bytes += next_b;
            d_cur += 1;
        }
        let wave = &depth0_cids[w_start..d_cur];
        let keep_raw = existing_base_cache.cached_bytes < MAX_SIM_BASE_CACHE_BYTES;
        let seed_slots: Vec<Mutex<Option<Result<(u32, OdessSketch, Option<Vec<u8>>), String>>>> =
            (0..wave.len()).map(|_| Mutex::new(None)).collect();

        execute_parallel(wave.len(), |k| {
            let (cid, _) = wave[k];
            let res = (|| -> Result<(u32, OdessSketch, Option<Vec<u8>>), String> {
                let (meta, payload) = existing_reader
                    .read_chunk(cid)?
                    .ok_or_else(|| format!("missing seed chunk {cid}"))?;
                let kind = tag_and_base_to_kind(meta.kind_tag, meta.base_id)?;
                let raw = restore_chunk(kind, &payload, meta.original_len as usize, None)?;
                if sha256(&raw) != meta.sha256 {
                    return Err(format!("existing container SHA-256 mismatch on chunk {cid}"));
                }
                let sk = compute_sketch(&raw);
                let retained = if keep_raw { Some(raw) } else { None };
                Ok((cid, sk, retained))
            })();
            *seed_slots[k].lock().unwrap() = Some(res);
        });

        for s in seed_slots {
            let (cid, sk, opt_raw) = s.into_inner().unwrap().unwrap()?;
            existing_sim_index.insert(cid, sk);
            if let Some(raw) = opt_raw {
                if existing_base_cache.cached_bytes + raw.len() <= MAX_SIM_BASE_CACHE_BYTES {
                    existing_base_cache.insert(cid, Arc::new(raw));
                }
            }
        }
    }

    // 2. Stream `src_dir` in <= 4 MiB waves directly into `SuperblockStreamWriter`
    //    (using an atomic sibling temp file if `existing_container == updated_container` so in-place sync is 100% safe!).
    let cfg = ChunkConfig::default();
    let raw_files = collect_files(src_dir).map_err(|e| format!("collect_files failed: {e}"))?;
    let mut files_with_sizes = Vec::with_capacity(raw_files.len());
    for (idx, (rel, path)) in raw_files.into_iter().enumerate() {
        let len = fs::metadata(&path)
            .map_err(|e| format!("metadata {} failed: {e}", path.display()))?
            .len();
        files_with_sizes.push((idx, rel, path, len));
    }

    let in_place = paths_refer_to_same_file(existing_container, updated_container);
    let actual_write_path = if in_place {
        updated_container.with_extension(format!("fls.sync_tmp_{}", std::process::id()))
    } else {
        updated_container.to_path_buf()
    };
    let mut tmp_cleanup = TempFileCleanup(if in_place {
        Some(actual_write_path.clone())
    } else {
        None
    });

    let mut writer = SuperblockStreamWriter::create(&actual_write_path)
        .map_err(|e| format!("create updated_container writer failed: {e}"))?;
    let mut clf = MidasClassifier::new();
    let mut updated_dedup = ShardedDedupIndex::new();
    let mut updated_sim = BoundedSimilarityCache::new(MAX_SIM_BASE_CACHE_BYTES);

    let mut manifest_entries: Vec<FileManifestEntry> = files_with_sizes
        .iter()
        .map(|(_, rel, _, _)| FileManifestEntry {
            relative_path: rel.clone(),
            size: 0,
            chunk_ids: Vec::new(),
        })
        .collect();

    let mut next_chunk_id: u32 = 0;
    let mut tick: u64 = 0;
    let mut total_logical_bytes = 0u64;
    let mut total_chunks = 0usize;
    let mut reused_chunks = 0usize;
    let mut reused_bytes = 0u64;
    let mut new_or_changed_chunks = 0usize;
    let mut delta_encoded_chunks = 0usize;
    let mut wire_bytes_transferred = 0u64;

    for (_, rel, _, _) in &files_with_sizes {
        wire_bytes_transferred += 16 + rel.len() as u64;
    }

    let mut f_cursor = 0usize;
    while f_cursor < files_with_sizes.len() {
        let (f_idx, ref rel, ref path, f_len) = files_with_sizes[f_cursor];

        if f_len > STREAM_WAVE_BYTES as u64 {
            f_cursor += 1;
            let is_meta = is_metadata_like(rel);
            let mut file =
                File::open(path).map_err(|e| format!("open {} failed: {e}", path.display()))?;
            let mut carry = Vec::with_capacity(STREAM_WAVE_BYTES + cfg.max_size + 128);
            let mut read_scratch = vec![0u8; 256 * 1024];
            let mut actual_file_size = 0u64;
            let mut eof = false;

            loop {
                while !eof && carry.len() < STREAM_WAVE_BYTES + cfg.max_size + 64 {
                    let n = file
                        .read(&mut read_scratch)
                        .map_err(|e| format!("read {} failed: {e}", path.display()))?;
                    if n == 0 {
                        eof = true;
                    } else {
                        carry.extend_from_slice(&read_scratch[..n]);
                        actual_file_size += n as u64;
                    }
                }
                if carry.is_empty() {
                    break;
                }

                let all_cuts = chunk_boundaries_avx2_or_scalar(&carry, &cfg);
                let mut committed_cuts = Vec::with_capacity(all_cuts.len());
                let mut prev = 0usize;
                for &cut in &all_cuts {
                    if eof || prev + cfg.max_size + 64 <= carry.len() {
                        committed_cuts.push(cut);
                        prev = cut;
                    } else {
                        break;
                    }
                }
                if committed_cuts.is_empty() {
                    committed_cuts.push(all_cuts[0]);
                    prev = all_cuts[0];
                }

                let wave_chunks = prepare_large_window_chunks(&carry[..prev], &committed_cuts);
                let mut tasks = Vec::new();
                for wc in &wave_chunks {
                    total_chunks += 1;
                    let in_existing = existing_shas.contains(&wc.cref.sha256);
                    if let Some(existing_id) = updated_dedup.find(wc.cref.fast_hash, &wc.cref.sha256)
                    {
                        manifest_entries[f_idx].chunk_ids.push(existing_id);
                        if in_existing {
                            reused_chunks += 1;
                            reused_bytes += wc.cref.length as u64;
                        }
                    } else {
                        let cid = next_chunk_id;
                        next_chunk_id += 1;
                        let stream = clf.record_and_classify(wc.cref.fast_hash, tick, is_meta);
                        tick += 1;
                        let sl = &carry[wc.cref.offset..wc.cref.offset + wc.cref.length];
                        let base = updated_sim.find_base(&wc.sketch);
                        updated_dedup.insert(wc.cref.fast_hash, wc.cref.sha256, cid);
                        if base.is_none() {
                            updated_sim.insert_base(cid, wc.sketch, Arc::new(sl.to_vec()));
                        }
                        let sync_wire_probe = if in_existing {
                            reused_chunks += 1;
                            reused_bytes += wc.cref.length as u64;
                            None
                        } else {
                            new_or_changed_chunks += 1;
                            Some(resolve_existing_base_on_demand(
                                &existing_reader,
                                &existing_sim_index,
                                &mut existing_base_cache,
                                &wc.sketch,
                            )?)
                        };
                        manifest_entries[f_idx].chunk_ids.push(cid);
                        tasks.push(ReduceTask {
                            chunk_id: cid,
                            data: sl,
                            sketch: wc.sketch,
                            sha256: wc.cref.sha256,
                            stream,
                            base,
                            sync_wire_probe,
                        });
                    }
                }

                let outcomes = execute_reduce_tasks(&tasks);
                for (task, out) in tasks.iter().zip(outcomes.into_iter()) {
                    if let Some((w_bytes, is_delta)) = out.sync_wire {
                        wire_bytes_transferred += w_bytes + 54;
                        if is_delta {
                            delta_encoded_chunks += 1;
                        }
                    }
                    let red = out.reduced;
                    let (kind_tag, base_id) = kind_to_tag_and_base(red.kind);
                    let meta = StoredChunkMeta {
                        chunk_id: task.chunk_id,
                        sha256: task.sha256,
                        kind_tag,
                        base_id,
                        original_len: task.data.len() as u32,
                        payload_len: red.payload.len() as u32,
                        stream: task.stream,
                    };
                    writer
                        .put_chunk(meta, &red.payload)
                        .map_err(|e| format!("writer.put_chunk failed: {e}"))?;
                }

                carry.drain(..prev);
                if eof && carry.is_empty() {
                    break;
                }
            }

            manifest_entries[f_idx].size = actual_file_size;
            total_logical_bytes += actual_file_size;
            continue;
        }

        let wave_start = f_cursor;
        let mut wave_bytes = 0usize;
        while f_cursor < files_with_sizes.len() {
            let next_len = files_with_sizes[f_cursor].3;
            if next_len > STREAM_WAVE_BYTES as u64 {
                break;
            }
            if f_cursor > wave_start && wave_bytes + (next_len as usize) > STREAM_WAVE_BYTES {
                break;
            }
            wave_bytes += next_len as usize;
            f_cursor += 1;
        }

        let prepared_wave = prepare_small_file_wave(&files_with_sizes[wave_start..f_cursor], &cfg)
            .map_err(|e| format!("prepare_small_file_wave failed: {e}"))?;

        let mut tasks = Vec::new();
        for wf in &prepared_wave {
            let f_size = wf.data.len() as u64;
            manifest_entries[wf.file_idx].size = f_size;
            total_logical_bytes += f_size;
            manifest_entries[wf.file_idx]
                .chunk_ids
                .reserve(wf.chunks.len());

            for wc in &wf.chunks {
                total_chunks += 1;
                let in_existing = existing_shas.contains(&wc.cref.sha256);
                if let Some(existing_id) = updated_dedup.find(wc.cref.fast_hash, &wc.cref.sha256) {
                    manifest_entries[wf.file_idx].chunk_ids.push(existing_id);
                    if in_existing {
                        reused_chunks += 1;
                        reused_bytes += wc.cref.length as u64;
                    }
                } else {
                    let cid = next_chunk_id;
                    next_chunk_id += 1;
                    let stream = clf.record_and_classify(wc.cref.fast_hash, tick, wf.is_meta);
                    tick += 1;
                    let sl = &wf.data[wc.cref.offset..wc.cref.offset + wc.cref.length];
                    let base = updated_sim.find_base(&wc.sketch);
                    updated_dedup.insert(wc.cref.fast_hash, wc.cref.sha256, cid);
                    if base.is_none() {
                        updated_sim.insert_base(cid, wc.sketch, Arc::new(sl.to_vec()));
                    }
                    let sync_wire_probe = if in_existing {
                        reused_chunks += 1;
                        reused_bytes += wc.cref.length as u64;
                        None
                    } else {
                        new_or_changed_chunks += 1;
                        Some(resolve_existing_base_on_demand(
                            &existing_reader,
                            &existing_sim_index,
                            &mut existing_base_cache,
                            &wc.sketch,
                        )?)
                    };
                    manifest_entries[wf.file_idx].chunk_ids.push(cid);
                    tasks.push(ReduceTask {
                        chunk_id: cid,
                        data: sl,
                        sketch: wc.sketch,
                        sha256: wc.cref.sha256,
                        stream,
                        base,
                        sync_wire_probe,
                    });
                }
            }
        }

        let outcomes = execute_reduce_tasks(&tasks);
        for (task, out) in tasks.iter().zip(outcomes.into_iter()) {
            if let Some((w_bytes, is_delta)) = out.sync_wire {
                wire_bytes_transferred += w_bytes + 54;
                if is_delta {
                    delta_encoded_chunks += 1;
                }
            }
            let red = out.reduced;
            let (kind_tag, base_id) = kind_to_tag_and_base(red.kind);
            let meta = StoredChunkMeta {
                chunk_id: task.chunk_id,
                sha256: task.sha256,
                kind_tag,
                base_id,
                original_len: task.data.len() as u32,
                payload_len: red.payload.len() as u32,
                stream: task.stream,
            };
            writer
                .put_chunk(meta, &red.payload)
                .map_err(|e| format!("writer.put_chunk failed: {e}"))?;
        }
    }

    let files_synced = manifest_entries.len();
    writer.set_file_entries(manifest_entries);
    let (updated_container_bytes, _) = writer
        .finish()
        .map_err(|e| format!("finish updated_container failed: {e}"))?;
    drop(existing_reader);

    if in_place {
        fs::rename(&actual_write_path, updated_container)
            .map_err(|e| format!("atomic rename into {} failed: {e}", updated_container.display()))?;
        tmp_cleanup.0 = None;
    }

    Ok(SyncReport {
        files_synced,
        total_logical_bytes,
        total_chunks,
        reused_chunks,
        reused_bytes,
        new_or_changed_chunks,
        delta_encoded_chunks,
        wire_bytes_transferred,
        updated_container_bytes,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    })
}
