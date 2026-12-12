// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use delta_lz::{
    compute_sketch, encode_delta, reduce_chunk, restore_chunk, PayloadKind, ReducedChunk,
    SimilarityIndex,
};
use midas_store::{FileManifestEntry, MidasClassifier, StoreStats, StoredChunkMeta, SuperblockStore};
use vector_cdc::{chunk_bytes, sha256, ChunkConfig, ChunkRef};

/// Default sampled Shannon entropy threshold (bits/byte) for EntropyGate.
pub const DEFAULT_ENTROPY_THRESHOLD: f32 = 7.65;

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

struct PreparedChunk {
    cref: ChunkRef,
    sketch: [u64; 3],
}

struct PreparedFile {
    relative_path: String,
    data: Vec<u8>,
    is_meta: bool,
    chunks: Vec<PreparedChunk>,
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

/// Compute `(relative_path, size, sha256)` for every file in `dir`, sorted by relative path.
pub fn hash_directory_sha256(dir: &Path) -> io::Result<Vec<(String, u64, [u8; 32])>> {
    let files = collect_files(dir)?;
    let mut out = Vec::with_capacity(files.len());
    for (rel, path) in files {
        let data = fs::read(&path)?;
        let digest = sha256(&data);
        out.push((rel, data.len() as u64, digest));
    }
    Ok(out)
}

fn parallel_prepare_files(
    files: &[(String, PathBuf)],
    cfg: &ChunkConfig,
) -> io::Result<Vec<PreparedFile>> {
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 16)
        .min(files.len());

    let cursor = AtomicUsize::new(0);
    let mut slots: Vec<Option<io::Result<PreparedFile>>> = (0..files.len()).map(|_| None).collect();

    std::thread::scope(|s| {
        let chunk_slots: Vec<&mut Option<io::Result<PreparedFile>>> = slots.iter_mut().collect();
        // Use a mutex-free approach: each worker writes to a thread-local Vec<(usize, io::Result<PreparedFile>)>.
        let mut handles = Vec::with_capacity(num_threads);
        drop(chunk_slots);

        for _ in 0..num_threads {
            let cursor_ref = &cursor;
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let idx = cursor_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= files.len() {
                        break;
                    }
                    let (ref rel, ref path) = files[idx];
                    let res = fs::read(path).map(|data| {
                        let c_refs = chunk_bytes(&data, cfg);
                        let chunks: Vec<PreparedChunk> = if c_refs.len() >= 128 {
                            let workers = std::thread::available_parallelism()
                                .map(|n| n.get().clamp(1, 16))
                                .unwrap_or(4)
                                .min(c_refs.len() / 32);
                            if workers > 1 {
                                let per_w = c_refs.len().div_ceil(workers);
                                std::thread::scope(|sc| {
                                    let mut hs = Vec::with_capacity(workers);
                                    for wid in 0..workers {
                                        let s_i = wid * per_w;
                                        if s_i >= c_refs.len() {
                                            break;
                                        }
                                        let e_i = (s_i + per_w).min(c_refs.len());
                                        let sub = &c_refs[s_i..e_i];
                                        let d_ref = &data;
                                        hs.push(sc.spawn(move || {
                                            sub.iter()
                                                .map(|cr| {
                                                    let sl = &d_ref[cr.offset..cr.offset + cr.length];
                                                    PreparedChunk {
                                                        cref: cr.clone(),
                                                        sketch: compute_sketch(sl),
                                                    }
                                                })
                                                .collect::<Vec<_>>()
                                        }));
                                    }
                                    hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
                                })
                            } else {
                                c_refs
                                    .into_iter()
                                    .map(|cref| {
                                        let slice = &data[cref.offset..cref.offset + cref.length];
                                        PreparedChunk {
                                            sketch: compute_sketch(slice),
                                            cref,
                                        }
                                    })
                                    .collect()
                            }
                        } else {
                            c_refs
                                .into_iter()
                                .map(|cref| {
                                    let slice = &data[cref.offset..cref.offset + cref.length];
                                    PreparedChunk {
                                        sketch: compute_sketch(slice),
                                        cref,
                                    }
                                })
                                .collect()
                        };
                        PreparedFile {
                            relative_path: rel.clone(),
                            is_meta: is_metadata_like(rel),
                            data,
                            chunks,
                        }
                    });
                    local.push((idx, res));
                }
                local
            }));
        }

        for h in handles {
            for (idx, res) in h.join().expect("worker thread panicked") {
                slots[idx] = Some(res);
            }
        }
    });

    let mut prepared = Vec::with_capacity(files.len());
    for slot in slots {
        prepared.push(slot.expect("missing prepared file slot")?);
    }
    Ok(prepared)
}

#[derive(Clone, Copy)]
struct UniqueChunkPlan {
    chunk_id: u32,
    file_idx: usize,
    offset: usize,
    length: usize,
    fast_hash: u64,
    sha256: [u8; 32],
    base_id: Option<u32>,
    is_meta: bool,
}

fn parallel_reduce_chunks(
    plans: &[UniqueChunkPlan],
    prepared: &[PreparedFile],
    raw_locs: &[(usize, usize, usize)],
    entropy_threshold: f32,
) -> Vec<ReducedChunk> {
    if plans.is_empty() {
        return Vec::new();
    }
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 16)
        .min(plans.len());

    let cursor = AtomicUsize::new(0);
    let mut results: Vec<Option<ReducedChunk>> = (0..plans.len()).map(|_| None).collect();

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            let cursor_ref = &cursor;
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let idx = cursor_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= plans.len() {
                        break;
                    }
                    let plan = &plans[idx];
                    let data = &prepared[plan.file_idx].data[plan.offset..plan.offset + plan.length];
                    let base_lookup = plan.base_id.map(|bid| {
                        let (bf, bo, bl) = raw_locs[bid as usize];
                        (bid, &prepared[bf].data[bo..bo + bl])
                    });
                    let reduced = reduce_chunk_verified(data, base_lookup, entropy_threshold);
                    local.push((idx, reduced));
                }
                local
            }));
        }

        for h in handles {
            for (idx, red) in h.join().expect("reduce worker panicked") {
                results[idx] = Some(red);
            }
        }
    });

    results
        .into_iter()
        .map(|r| r.expect("missing reduced chunk"))
        .collect()
}

fn reduce_chunk_verified(
    data: &[u8],
    base_lookup: Option<(u32, &[u8])>,
    entropy_threshold: f32,
) -> ReducedChunk {
    let red = reduce_chunk(data, base_lookup, entropy_threshold);
    if red.kind == PayloadKind::Raw {
        return red;
    }
    let base_slice = base_lookup.map(|(_, b)| b);
    if let Ok(restored) = restore_chunk(red.kind, &red.payload, data.len(), base_slice) {
        if restored == data {
            return red;
        }
    }
    // Fallback if LZ codec hit an edge-case mismatch: try pure delta if available, else Raw.
    if let Some((base_id, base)) = base_lookup {
        let delta = encode_delta(base, data);
        if delta.len() < data.len() {
            if let Ok(restored) = delta_lz::decode_delta(base, &delta) {
                if restored == data {
                    return ReducedChunk {
                        kind: PayloadKind::DeltaCompressed { base_id },
                        payload: delta,
                        original_len: data.len(),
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
        original_len: data.len(),
        entropy: red.entropy,
        sketch: red.sketch,
    }
}

fn kind_to_tag_and_base(kind: PayloadKind) -> (u8, u32) {
    match kind {
        PayloadKind::Raw => (0, 0),
        PayloadKind::LzCompressed => (1, 0),
        PayloadKind::DeltaCompressed { base_id } => (2, base_id),
        PayloadKind::DeltaThenLz { base_id } => (3, base_id),
    }
}

fn tag_and_base_to_kind(tag: u8, base_id: u32) -> Result<PayloadKind, String> {
    match tag {
        0 => Ok(PayloadKind::Raw),
        1 => Ok(PayloadKind::LzCompressed),
        2 => Ok(PayloadKind::DeltaCompressed { base_id }),
        3 => Ok(PayloadKind::DeltaThenLz { base_id }),
        _ => Err(format!("unknown payload kind_tag: {tag}")),
    }
}

/// Pack a directory recursively into a FlashStream `.fls` container using all 5 layers.
pub fn pack_dir(src_dir: &Path, dest_container: &Path) -> Result<PackReport, String> {
    let t0 = Instant::now();
    let cfg = ChunkConfig::default();
    let files = collect_files(src_dir).map_err(|e| format!("collect_files failed: {e}"))?;
    let prepared =
        parallel_prepare_files(&files, &cfg).map_err(|e| format!("prepare_files failed: {e}"))?;

    let mut dedup_map: HashMap<[u8; 32], u32> = HashMap::new();
    let mut sim_index = SimilarityIndex::new();
    let mut plans: Vec<UniqueChunkPlan> = Vec::new();
    let mut raw_locs: Vec<(usize, usize, usize)> = Vec::new();
    let mut file_chunk_ids: Vec<Vec<u32>> = Vec::with_capacity(prepared.len());

    let mut total_logical_bytes = 0u64;
    let mut total_chunks = 0usize;
    let mut dedup_saved_bytes = 0u64;

    for (f_idx, pf) in prepared.iter().enumerate() {
        total_logical_bytes += pf.data.len() as u64;
        let mut cids = Vec::with_capacity(pf.chunks.len());
        for pc in &pf.chunks {
            total_chunks += 1;
            if let Some(&existing_id) = dedup_map.get(&pc.cref.sha256) {
                dedup_saved_bytes += pc.cref.length as u64;
                cids.push(existing_id);
            } else {
                let cid = plans.len() as u32;
                let base_id = sim_index.find_similar(&pc.sketch);
                // Only index non-delta base chunks to bound delta chain depth to 1.
                if base_id.is_none() {
                    sim_index.insert(cid, pc.sketch);
                }
                dedup_map.insert(pc.cref.sha256, cid);
                raw_locs.push((f_idx, pc.cref.offset, pc.cref.length));
                plans.push(UniqueChunkPlan {
                    chunk_id: cid,
                    file_idx: f_idx,
                    offset: pc.cref.offset,
                    length: pc.cref.length,
                    fast_hash: pc.cref.fast_hash,
                    sha256: pc.cref.sha256,
                    base_id,
                    is_meta: pf.is_meta,
                });
                cids.push(cid);
            }
        }
        file_chunk_ids.push(cids);
    }

    let reduced_chunks =
        parallel_reduce_chunks(&plans, &prepared, &raw_locs, DEFAULT_ENTROPY_THRESHOLD);

    let mut store = SuperblockStore::new();
    let mut clf = MidasClassifier::new();
    let mut entropy_bypassed_chunks = 0usize;
    let mut delta_chunks = 0usize;
    let mut lz_chunks = 0usize;
    let mut raw_chunks = 0usize;

    for (tick, (plan, red)) in plans.iter().zip(reduced_chunks.iter()).enumerate() {
        if plan.base_id.is_none() && red.entropy > DEFAULT_ENTROPY_THRESHOLD {
            entropy_bypassed_chunks += 1;
        }
        match red.kind {
            PayloadKind::Raw => raw_chunks += 1,
            PayloadKind::LzCompressed => lz_chunks += 1,
            PayloadKind::DeltaCompressed { .. } | PayloadKind::DeltaThenLz { .. } => {
                delta_chunks += 1
            }
        }

        let stream = clf.record_and_classify(plan.fast_hash, tick as u64, plan.is_meta);
        let (kind_tag, base_id) = kind_to_tag_and_base(red.kind);
        let meta = StoredChunkMeta {
            chunk_id: plan.chunk_id,
            sha256: plan.sha256,
            kind_tag,
            base_id,
            original_len: plan.length as u32,
            payload_len: red.payload.len() as u32,
            stream,
        };
        store.put_chunk(meta, &red.payload);
    }

    for (pf, cids) in prepared.iter().zip(file_chunk_ids.into_iter()) {
        store.add_file_entry(FileManifestEntry {
            relative_path: pf.relative_path.clone(),
            size: pf.data.len() as u64,
            chunk_ids: cids,
        });
    }

    if let Some(parent) = dest_container.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
        }
    }
    let container_bytes = store
        .save_to_file(dest_container)
        .map_err(|e| format!("save_to_file failed: {e}"))?;
    let store_stats = store.stats();

    Ok(PackReport {
        files_packed: prepared.len(),
        total_logical_bytes,
        total_chunks,
        unique_chunks: plans.len(),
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

fn restore_chunk_memo(
    store: &SuperblockStore,
    chunk_id: u32,
    cache: &mut HashMap<u32, Vec<u8>>,
    visiting: &mut HashSet<u32>,
) -> Result<Vec<u8>, String> {
    if let Some(existing) = cache.get(&chunk_id) {
        return Ok(existing.clone());
    }
    if !visiting.insert(chunk_id) {
        return Err(format!("cyclic delta dependency at chunk_id {chunk_id}"));
    }

    let (meta, payload) = store
        .get_chunk(chunk_id)
        .ok_or_else(|| format!("missing chunk_id {chunk_id} in container"))?;
    let kind = tag_and_base_to_kind(meta.kind_tag, meta.base_id)?;
    let base_bytes = match kind {
        PayloadKind::DeltaCompressed { base_id } | PayloadKind::DeltaThenLz { base_id } => {
            Some(restore_chunk_memo(store, base_id, cache, visiting)?)
        }
        PayloadKind::Raw | PayloadKind::LzCompressed => None,
    };

    let restored = restore_chunk(
        kind,
        payload,
        meta.original_len as usize,
        base_bytes.as_deref(),
    )?;

    let actual_sha = sha256(&restored);
    if actual_sha != meta.sha256 {
        return Err(format!(
            "SHA-256 verification failed for chunk_id {chunk_id}"
        ));
    }

    visiting.remove(&chunk_id);
    cache.insert(chunk_id, restored.clone());
    Ok(restored)
}

/// Unpack a FlashStream `.fls` container to `out_dir`, verifying SHA-256 of every chunk.
pub fn unpack_container(src_container: &Path, out_dir: &Path) -> Result<UnpackReport, String> {
    let t0 = Instant::now();
    let store = SuperblockStore::load_from_file(src_container)
        .map_err(|e| format!("load_from_file failed: {e}"))?;

    fs::create_dir_all(out_dir).map_err(|e| format!("create_dir_all out_dir failed: {e}"))?;

    let mut cache: HashMap<u32, Vec<u8>> = HashMap::new();
    let mut visiting: HashSet<u32> = HashSet::new();
    let mut total_bytes_restored = 0u64;

    for entry in store.files() {
        let mut assembled = Vec::with_capacity(entry.size as usize);
        for &cid in &entry.chunk_ids {
            let bytes = restore_chunk_memo(&store, cid, &mut cache, &mut visiting)?;
            assembled.extend_from_slice(&bytes);
        }
        if assembled.len() as u64 != entry.size {
            return Err(format!(
                "file size mismatch for {}: got {}, expected {}",
                entry.relative_path,
                assembled.len(),
                entry.size
            ));
        }

        let target_path = out_dir.join(&entry.relative_path);
        if let Some(parent) = target_path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
        }
        fs::write(&target_path, &assembled)
            .map_err(|e| format!("write {} failed: {e}", target_path.display()))?;
        total_bytes_restored += entry.size;
    }

    Ok(UnpackReport {
        files_restored: store.files().len(),
        total_bytes_restored,
        chunks_verified: cache.len(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
    })
}

/// Incremental CDC + Odess Delta sync from `src_dir` against `existing_container` into `updated_container`.
/// Transfers/counts ONLY new or changed chunks & deltas while producing a self-contained `updated_container`.
pub fn sync_dir(
    src_dir: &Path,
    existing_container: &Path,
    updated_container: &Path,
) -> Result<SyncReport, String> {
    let t0 = Instant::now();
    let existing_store = SuperblockStore::load_from_file(existing_container)
        .map_err(|e| format!("load existing_container failed: {e}"))?;

    // Restore all chunks from existing_container to build exact-dedup + Odess similarity index.
    let mut existing_cache: HashMap<u32, Vec<u8>> = HashMap::new();
    let mut visiting: HashSet<u32> = HashSet::new();
    let mut existing_sha_to_raw: HashMap<[u8; 32], Vec<u8>> = HashMap::new();
    let mut existing_raws: Vec<Vec<u8>> = Vec::new();
    let mut existing_sim = SimilarityIndex::new();

    for entry in existing_store.files() {
        for &cid in &entry.chunk_ids {
            if !existing_cache.contains_key(&cid) {
                let raw = restore_chunk_memo(&existing_store, cid, &mut existing_cache, &mut visiting)?;
                let (meta, _) = existing_store.get_chunk(cid).unwrap();
                if !existing_sha_to_raw.contains_key(&meta.sha256) {
                    let base_idx = existing_raws.len() as u32;
                    let sketch = compute_sketch(&raw);
                    existing_sim.insert(base_idx, sketch);
                    existing_sha_to_raw.insert(meta.sha256, raw.clone());
                    existing_raws.push(raw);
                }
            }
        }
    }

    // Scan current src_dir in parallel with VectorCDC.
    let cfg = ChunkConfig::default();
    let files = collect_files(src_dir).map_err(|e| format!("collect_files failed: {e}"))?;
    let prepared =
        parallel_prepare_files(&files, &cfg).map_err(|e| format!("prepare_files failed: {e}"))?;

    // Build self-contained updated_container plan + measure exact incremental wire bytes.
    let mut dedup_map: HashMap<[u8; 32], u32> = HashMap::new();
    let mut updated_sim = SimilarityIndex::new();
    let mut plans: Vec<UniqueChunkPlan> = Vec::new();
    let mut raw_locs: Vec<(usize, usize, usize)> = Vec::new();
    let mut file_chunk_ids: Vec<Vec<u32>> = Vec::with_capacity(prepared.len());

    let mut total_logical_bytes = 0u64;
    let mut total_chunks = 0usize;
    let mut reused_chunks = 0usize;
    let mut reused_bytes = 0u64;
    let mut new_or_changed_chunks = 0usize;
    let mut delta_encoded_chunks = 0usize;
    let mut wire_bytes_transferred = 0u64;

    // Track which unique chunks in `plans` are new/changed (not present in `existing_container`).
    let mut is_new_unique: Vec<bool> = Vec::new();
    let mut wire_delta_base_for_new: Vec<Option<u32>> = Vec::new();

    for (f_idx, pf) in prepared.iter().enumerate() {
        total_logical_bytes += pf.data.len() as u64;
        let mut cids = Vec::with_capacity(pf.chunks.len());
        for pc in &pf.chunks {
            total_chunks += 1;
            if let Some(&existing_id) = dedup_map.get(&pc.cref.sha256) {
                cids.push(existing_id);
                if existing_sha_to_raw.contains_key(&pc.cref.sha256) {
                    reused_chunks += 1;
                    reused_bytes += pc.cref.length as u64;
                }
            } else {
                let cid = plans.len() as u32;
                let in_existing = existing_sha_to_raw.contains_key(&pc.cref.sha256);
                let base_id = updated_sim.find_similar(&pc.sketch);
                if base_id.is_none() {
                    updated_sim.insert(cid, pc.sketch);
                }
                dedup_map.insert(pc.cref.sha256, cid);
                raw_locs.push((f_idx, pc.cref.offset, pc.cref.length));
                plans.push(UniqueChunkPlan {
                    chunk_id: cid,
                    file_idx: f_idx,
                    offset: pc.cref.offset,
                    length: pc.cref.length,
                    fast_hash: pc.cref.fast_hash,
                    sha256: pc.cref.sha256,
                    base_id,
                    is_meta: pf.is_meta,
                });
                if in_existing {
                    reused_chunks += 1;
                    reused_bytes += pc.cref.length as u64;
                    is_new_unique.push(false);
                    wire_delta_base_for_new.push(None);
                } else {
                    new_or_changed_chunks += 1;
                    is_new_unique.push(true);
                    wire_delta_base_for_new.push(existing_sim.find_similar(&pc.sketch));
                }
                cids.push(cid);
            }
        }
        file_chunk_ids.push(cids);
    }

    // Parallel reduction for the self-contained updated_container.
    let reduced_chunks =
        parallel_reduce_chunks(&plans, &prepared, &raw_locs, DEFAULT_ENTROPY_THRESHOLD);

    // Compute exact wire bytes for ONLY new/changed chunks & deltas against existing_container.
    let new_indices: Vec<usize> = (0..plans.len()).filter(|&i| is_new_unique[i]).collect();
    if !new_indices.is_empty() {
        let cursor = AtomicUsize::new(0);
        let num_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16)
            .min(new_indices.len());
        let mut wire_results: Vec<(u64, bool)> = vec![(0, false); new_indices.len()];

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_threads);
            for _ in 0..num_threads {
                let cursor_ref = &cursor;
                let new_idx_ref = &new_indices;
                let plans_ref = &plans;
                let prep_ref = &prepared;
                let base_for_new_ref = &wire_delta_base_for_new;
                let ex_raws_ref = &existing_raws;
                handles.push(s.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let k = cursor_ref.fetch_add(1, Ordering::Relaxed);
                        if k >= new_idx_ref.len() {
                            break;
                        }
                        let plan_idx = new_idx_ref[k];
                        let plan = &plans_ref[plan_idx];
                        let data =
                            &prep_ref[plan.file_idx].data[plan.offset..plan.offset + plan.length];
                        let base_lookup = base_for_new_ref[plan_idx]
                            .map(|bidx| (bidx, ex_raws_ref[bidx as usize].as_slice()));
                        let red = reduce_chunk_verified(data, base_lookup, DEFAULT_ENTROPY_THRESHOLD);
                        let is_delta = matches!(
                            red.kind,
                            PayloadKind::DeltaCompressed { .. } | PayloadKind::DeltaThenLz { .. }
                        );
                        local.push((k, red.payload.len() as u64, is_delta));
                    }
                    local
                }));
            }
            for h in handles {
                for (k, bytes, is_delta) in h.join().expect("sync wire worker panicked") {
                    wire_results[k] = (bytes, is_delta);
                }
            }
        });

        for (bytes, is_delta) in wire_results {
            wire_bytes_transferred += bytes + 54; // chunk payload + StoredChunkMeta header
            if is_delta {
                delta_encoded_chunks += 1;
            }
        }
    }

    // Add manifest metadata overhead for updated file tree.
    for pf in &prepared {
        wire_bytes_transferred += 16 + pf.relative_path.len() as u64;
    }

    // Write self-contained updated_container.
    let mut store = SuperblockStore::new();
    let mut clf = MidasClassifier::new();
    for (tick, (plan, red)) in plans.iter().zip(reduced_chunks.iter()).enumerate() {
        let stream = clf.record_and_classify(plan.fast_hash, tick as u64, plan.is_meta);
        let (kind_tag, base_id) = kind_to_tag_and_base(red.kind);
        let meta = StoredChunkMeta {
            chunk_id: plan.chunk_id,
            sha256: plan.sha256,
            kind_tag,
            base_id,
            original_len: plan.length as u32,
            payload_len: red.payload.len() as u32,
            stream,
        };
        store.put_chunk(meta, &red.payload);
    }

    for (pf, cids) in prepared.iter().zip(file_chunk_ids.into_iter()) {
        store.add_file_entry(FileManifestEntry {
            relative_path: pf.relative_path.clone(),
            size: pf.data.len() as u64,
            chunk_ids: cids,
        });
    }

    if let Some(parent) = updated_container.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
        }
    }
    let updated_container_bytes = store
        .save_to_file(updated_container)
        .map_err(|e| format!("save_to_file updated_container failed: {e}"))?;

    Ok(SyncReport {
        files_synced: prepared.len(),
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
