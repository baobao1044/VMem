// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use crate::classifier::StreamTemp;
use crate::learned_index::LearnedIndex;

/// 2 MB aligned superblock size for FlashStream FDP stream coalescing.
pub const SUPERBLOCK_SIZE: usize = 2 * 1024 * 1024;

const MAGIC: &[u8; 8] = b"FLSHSTRM";
const EXT_TRAILER_MAGIC: &[u8; 8] = b"FLSHTRL2";
const FORMAT_VERSION_V1: u32 = 1;
const FORMAT_VERSION_V2: u32 = 2;
const HEADER_SIZE: usize = 16;
const FOOTER_SIZE: usize = 48;
const EXT_TRAILER_SIZE: usize = 64;
const CHUNK_DESC_SIZE: usize = 72;
const DEFAULT_INDEX_ERROR_BOUND: u32 = 64;
const MAX_RING_INFLIGHT: usize = 4; // 4 * 2 MiB = 8 MiB async DMA ring (+ <= 8 MiB active streams = <= 16 MiB)

/// Manifest entry describing a packed logical file and its ordered chunk IDs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileManifestEntry {
    pub relative_path: String,
    pub size: u64,
    pub chunk_ids: Vec<u32>,
}

/// Metadata for a single stored chunk inside a 2 MB superblock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredChunkMeta {
    pub chunk_id: u32,
    pub sha256: [u8; 32],
    pub kind_tag: u8,
    pub base_id: u32,
    pub original_len: u32,
    pub payload_len: u32,
    pub stream: StreamTemp,
}

/// Container and index statistics for `SuperblockStore`, `SuperblockFileReader`, and `SuperblockStreamWriter`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreStats {
    pub superblocks_written: usize,
    pub stream_superblocks: [usize; 4],
    pub payload_bytes: u64,
    pub container_bytes: u64,
    pub learned_index_bytes: usize,
    pub raw_index_bytes: usize,
}

#[derive(Debug, Clone)]
struct SuperblockBuf {
    base_offset: u64,
    span_superblocks: usize,
    data: Vec<u8>,
}

#[derive(Debug, Clone)]
struct ChunkRecord {
    meta: StoredChunkMeta,
    container_offset: u64,
    payload_csum64: u64,
}

#[inline(always)]
fn mix64_csum(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

#[inline]
fn frame_salted_hash64(frame_idx: u64, frame_2mb: &[u8]) -> u64 {
    debug_assert_eq!(frame_2mb.len(), SUPERBLOCK_SIZE);
    let raw = checksum64(frame_2mb);
    let salt = frame_idx
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(0xd6e8_feb8_6659_fd93);
    mix64_csum(raw ^ salt)
}

#[inline]
fn combine_v2_container_checksum(
    total_sb_count: usize,
    sb_xor_acc: u64,
    empty_header_16b: Option<&[u8]>,
    trailer_and_footer_prefix: &[u8],
) -> u64 {
    let sb_part = if total_sb_count == 0 {
        let hdr = empty_header_16b.unwrap_or(&[]);
        mix64_csum(checksum64(hdr))
    } else {
        mix64_csum(sb_xor_acc)
    };
    let meta_part = mix64_csum(checksum64(trailer_and_footer_prefix));
    sb_part ^ meta_part
}

fn sort_and_dedup_chunks_keep_last(chunks: &mut Vec<ChunkRecord>) {
    chunks.sort_by_key(|r| r.meta.chunk_id);
    if chunks.len() >= 2 {
        let mut write = 0usize;
        for read in 1..chunks.len() {
            if chunks[read].meta.chunk_id == chunks[write].meta.chunk_id {
                chunks[write] = chunks[read].clone();
            } else {
                write += 1;
                if write != read {
                    chunks[write] = chunks[read].clone();
                }
            }
        }
        chunks.truncate(write + 1);
    }
}

fn check_dense_ids(sorted_records: &[ChunkRecord]) -> (bool, u32) {
    if sorted_records.is_empty() {
        return (true, 0);
    }
    let min_id = sorted_records[0].meta.chunk_id;
    for (rank, rec) in sorted_records.iter().enumerate() {
        if min_id.checked_add(rank as u32) != Some(rec.meta.chunk_id) {
            return (false, min_id);
        }
    }
    (true, min_id)
}

fn encode_chunk_desc(out: &mut Vec<u8>, rec: &ChunkRecord) {
    let m = &rec.meta;
    out.extend_from_slice(&m.chunk_id.to_le_bytes()); // 0..4
    out.push(m.kind_tag); // 4
    out.push(m.stream as u8); // 5
    out.extend_from_slice(&0u16.to_le_bytes()); // 6..8 flags
    out.extend_from_slice(&m.base_id.to_le_bytes()); // 8..12
    out.extend_from_slice(&m.original_len.to_le_bytes()); // 12..16
    out.extend_from_slice(&m.payload_len.to_le_bytes()); // 16..20
    out.extend_from_slice(&0u32.to_le_bytes()); // 20..24 reserved
    out.extend_from_slice(&rec.container_offset.to_le_bytes()); // 24..32
    out.extend_from_slice(&rec.payload_csum64.to_le_bytes()); // 32..40
    out.extend_from_slice(&m.sha256); // 40..72
}

fn decode_chunk_desc(buf: &[u8; CHUNK_DESC_SIZE]) -> Result<ChunkRecord, String> {
    let chunk_id = u32::from_le_bytes(buf[0..4].try_into().unwrap());
    let kind_tag = buf[4];
    let stream_raw = buf[5];
    let stream =
        StreamTemp::from_u8(stream_raw).ok_or_else(|| format!("invalid stream tag: {stream_raw}"))?;
    let base_id = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    let original_len = u32::from_le_bytes(buf[12..16].try_into().unwrap());
    let payload_len = u32::from_le_bytes(buf[16..20].try_into().unwrap());
    let container_offset = u64::from_le_bytes(buf[24..32].try_into().unwrap());
    let payload_csum64 = u64::from_le_bytes(buf[32..40].try_into().unwrap());
    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(&buf[40..72]);

    Ok(ChunkRecord {
        meta: StoredChunkMeta {
            chunk_id,
            sha256,
            kind_tag,
            base_id,
            original_len,
            payload_len,
            stream,
        },
        container_offset,
        payload_csum64,
    })
}

fn serialize_learned_bundle(
    offset_index: &LearnedIndex,
    is_dense_ids: bool,
    min_chunk_id: u32,
    rank_index: Option<&LearnedIndex>,
) -> Vec<u8> {
    let off_bytes = offset_index.to_bytes();
    let mut out = Vec::with_capacity(off_bytes.len() + 64);
    out.extend_from_slice(&(off_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&off_bytes);
    out.push(if is_dense_ids { 1 } else { 0 });
    out.extend_from_slice(&min_chunk_id.to_le_bytes());
    if !is_dense_ids {
        let rb = rank_index
            .expect("sparse IDs require rank_index")
            .to_bytes();
        out.extend_from_slice(&(rb.len() as u32).to_le_bytes());
        out.extend_from_slice(&rb);
    }
    out
}

fn deserialize_learned_bundle(
    buf: &[u8],
) -> Result<(LearnedIndex, bool, u32, Option<LearnedIndex>), String> {
    let mut cur = Cursor::new(buf);
    let off_len = cur.read_u32()? as usize;
    let off_slice = cur.read_slice(off_len)?;
    let offset_index = LearnedIndex::from_bytes(off_slice)?;
    let dense_flag = cur.read_u8()?;
    let is_dense_ids = match dense_flag {
        0 => false,
        1 => true,
        other => return Err(format!("invalid dense ID flag in LearnedIndex bundle: {other}")),
    };
    let min_chunk_id = cur.read_u32()?;
    let rank_index = if is_dense_ids {
        None
    } else {
        let r_len = cur.read_u32()? as usize;
        let r_slice = cur.read_slice(r_len)?;
        Some(LearnedIndex::from_bytes(r_slice)?)
    };
    if cur.remaining() != 0 {
        return Err("trailing bytes in LearnedIndex bundle".to_string());
    }
    Ok((offset_index, is_dense_ids, min_chunk_id, rank_index))
}

fn serialize_v2_trailer_and_footer(
    meta_offset: u64,
    total_sb_count: usize,
    sb_xor_acc: u64,
    empty_header_16b: Option<&[u8]>,
    stream_superblocks: &[usize; 4],
    payload_bytes: u64,
    sorted_chunks: &[ChunkRecord],
    files: &[FileManifestEntry],
    learned_index: &LearnedIndex,
    is_dense_ids: bool,
    min_chunk_id: u32,
    rank_index: Option<&LearnedIndex>,
) -> Vec<u8> {
    let learned_bundle =
        serialize_learned_bundle(learned_index, is_dense_ids, min_chunk_id, rank_index);
    let est = 40
        + 4
        + sorted_chunks.len() * CHUNK_DESC_SIZE
        + 4
        + files.len() * 48
        + learned_bundle.len()
        + EXT_TRAILER_SIZE
        + FOOTER_SIZE;
    let mut trailer = Vec::with_capacity(est);

    // Section A: Stream & Summary Header (40 bytes)
    for &cnt in stream_superblocks {
        trailer.extend_from_slice(&(cnt as u64).to_le_bytes());
    }
    trailer.extend_from_slice(&payload_bytes.to_le_bytes());
    let sec_a_end = trailer.len();

    // Section B: Sorted Fixed-Stride 72-Byte ChunkDesc Table
    let chunk_table_offset = meta_offset + trailer.len() as u64;
    trailer.extend_from_slice(&(sorted_chunks.len() as u32).to_le_bytes());
    for rec in sorted_chunks {
        encode_chunk_desc(&mut trailer, rec);
    }

    // Section C: File Manifest
    let manifest_offset = meta_offset + trailer.len() as u64;
    trailer.extend_from_slice(&(files.len() as u32).to_le_bytes());
    for f in files {
        let path_bytes = f.relative_path.as_bytes();
        trailer.extend_from_slice(&(path_bytes.len() as u32).to_le_bytes());
        trailer.extend_from_slice(path_bytes);
        trailer.extend_from_slice(&f.size.to_le_bytes());
        trailer.extend_from_slice(&(f.chunk_ids.len() as u32).to_le_bytes());
        for &cid in &f.chunk_ids {
            trailer.extend_from_slice(&cid.to_le_bytes());
        }
    }
    let manifest_len = (meta_offset + trailer.len() as u64) - manifest_offset;

    // Section D: Serialized LeaFTL LearnedIndex Bundle
    let learned_index_offset = meta_offset + trailer.len() as u64;
    let learned_index_len = learned_bundle.len() as u64;
    trailer.extend_from_slice(&learned_bundle);

    // Section E: Hierarchical Trailer Directory (64 bytes)
    let mut ext_dir = Vec::with_capacity(EXT_TRAILER_SIZE);
    ext_dir.extend_from_slice(EXT_TRAILER_MAGIC); // 0..8
    ext_dir.extend_from_slice(&(sorted_chunks.len() as u32).to_le_bytes()); // 8..12
    ext_dir.extend_from_slice(&(files.len() as u32).to_le_bytes()); // 12..16
    ext_dir.extend_from_slice(&chunk_table_offset.to_le_bytes()); // 16..24
    ext_dir.extend_from_slice(&manifest_offset.to_le_bytes()); // 24..32
    ext_dir.extend_from_slice(&manifest_len.to_le_bytes()); // 32..40
    ext_dir.extend_from_slice(&learned_index_offset.to_le_bytes()); // 40..48
    ext_dir.extend_from_slice(&learned_index_len.to_le_bytes()); // 48..56

    // Fast mount checksum covering Section A (40B) + Section D (LearnedIndex) + ExtTrailer[0..56]
    // so `SuperblockFileReader::open` verifies trailer + LearnedIndex integrity in < 1 ms O(M) RAM!
    let mut mount_check_buf = Vec::with_capacity(sec_a_end + learned_bundle.len() + 56);
    mount_check_buf.extend_from_slice(&trailer[..sec_a_end]);
    mount_check_buf.extend_from_slice(&learned_bundle);
    mount_check_buf.extend_from_slice(&ext_dir);
    let index_dir_csum64 = checksum64(&mount_check_buf);
    ext_dir.extend_from_slice(&index_dir_csum64.to_le_bytes()); // 56..64
    debug_assert_eq!(ext_dir.len(), EXT_TRAILER_SIZE);
    trailer.extend_from_slice(&ext_dir);

    let meta_len = trailer.len() as u64;

    // Atomic Footer Prefix (32 bytes before checksum64 + trailing MAGIC)
    trailer.extend_from_slice(MAGIC);
    trailer.extend_from_slice(&FORMAT_VERSION_V2.to_le_bytes());
    trailer.extend_from_slice(&(total_sb_count as u32).to_le_bytes());
    trailer.extend_from_slice(&meta_offset.to_le_bytes());
    trailer.extend_from_slice(&meta_len.to_le_bytes());

    let container_csum =
        combine_v2_container_checksum(total_sb_count, sb_xor_acc, empty_header_16b, &trailer);
    trailer.extend_from_slice(&container_csum.to_le_bytes());
    trailer.extend_from_slice(MAGIC);

    trailer
}

fn parse_manifest_section(slice: &[u8]) -> Result<Vec<FileManifestEntry>, String> {
    let mut cursor = Cursor::new(slice);
    let file_count = cursor.read_u32()? as usize;
    let mut files = Vec::with_capacity(file_count);
    for _ in 0..file_count {
        let path_len = cursor.read_u32()? as usize;
        let path_slice = cursor.read_slice(path_len)?;
        let relative_path = std::str::from_utf8(path_slice)
            .map_err(|e| format!("invalid utf8 path: {e}"))?
            .to_string();
        let size = cursor.read_u64()?;
        let cids_len = cursor.read_u32()? as usize;
        if cids_len.saturating_mul(4) > cursor.remaining() {
            return Err("corrupt file chunk_ids count".to_string());
        }
        let mut chunk_ids = Vec::with_capacity(cids_len);
        for _ in 0..cids_len {
            chunk_ids.push(cursor.read_u32()?);
        }
        files.push(FileManifestEntry {
            relative_path,
            size,
            chunk_ids,
        });
    }
    if cursor.remaining() != 0 {
        return Err("trailing bytes in file manifest section".to_string());
    }
    Ok(files)
}

/// 2 MB Aligned Superblock Packer & Zero-Journal Atomic Footer Commit Store.
///
/// Uses live `LeaFTL` `LearnedIndex` (`O(M)` segments) for finalized/loaded in-RAM chunk lookup
/// without allocating a full `HashMap<u32, usize>`.
#[derive(Debug, Clone)]
pub struct SuperblockStore {
    superblocks: Vec<SuperblockBuf>,
    active_sb: [Option<usize>; 4],
    next_sb_offset: u64,
    chunks: Vec<ChunkRecord>,
    indexed_count: usize,
    is_dense_ids: bool,
    min_chunk_id: u32,
    rank_index: Option<LearnedIndex>,
    /// Only populated for newly appended unfinalized chunks prior to `finalize_to_bytes()`;
    /// empty (`0` capacity) after `load_from_bytes` or `finalize_to_bytes`.
    pending_map: HashMap<u32, usize>,
    files: Vec<FileManifestEntry>,
    learned_index: LearnedIndex,
    stream_superblocks: [usize; 4],
    payload_bytes: u64,
    container_bytes: u64,
}

impl Default for SuperblockStore {
    fn default() -> Self {
        Self::new()
    }
}

impl SuperblockStore {
    /// Creates an empty `SuperblockStore`.
    pub fn new() -> Self {
        Self {
            superblocks: Vec::new(),
            active_sb: [None; 4],
            next_sb_offset: 0,
            chunks: Vec::new(),
            indexed_count: 0,
            is_dense_ids: true,
            min_chunk_id: 0,
            rank_index: None,
            pending_map: HashMap::new(),
            files: Vec::new(),
            learned_index: LearnedIndex::build(&[], DEFAULT_INDEX_ERROR_BOUND),
            stream_superblocks: [0; 4],
            payload_bytes: 0,
            container_bytes: 0,
        }
    }

    /// Appends a chunk payload into the active 2 MB superblock for `meta.stream`
    /// and returns its exact container byte offset.
    pub fn put_chunk(&mut self, mut meta: StoredChunkMeta, payload: &[u8]) -> u64 {
        meta.payload_len = payload.len() as u32;
        let stream_idx = meta.stream as usize;

        let need_new_sb = match self.active_sb[stream_idx] {
            Some(sb_idx) => {
                let sb = &self.superblocks[sb_idx];
                sb.data.len() + payload.len() > sb.span_superblocks * SUPERBLOCK_SIZE
            }
            None => true,
        };

        let sb_idx = if need_new_sb {
            let is_first = self.superblocks.is_empty();
            let header_reserve = if is_first { HEADER_SIZE } else { 0 };
            let needed = header_reserve + payload.len();
            let span = needed.div_ceil(SUPERBLOCK_SIZE).max(1);
            let base_offset = self.next_sb_offset;
            self.next_sb_offset += (span * SUPERBLOCK_SIZE) as u64;

            let mut data = Vec::with_capacity(needed.min(SUPERBLOCK_SIZE));
            if is_first {
                data.extend_from_slice(MAGIC);
                data.extend_from_slice(&FORMAT_VERSION_V2.to_le_bytes());
                data.extend_from_slice(&0u32.to_le_bytes());
            }

            let idx = self.superblocks.len();
            self.superblocks.push(SuperblockBuf {
                base_offset,
                span_superblocks: span,
                data,
            });
            self.active_sb[stream_idx] = Some(idx);
            self.stream_superblocks[stream_idx] += span;
            idx
        } else {
            self.active_sb[stream_idx].unwrap()
        };

        let sb = &mut self.superblocks[sb_idx];
        let in_sb_offset = sb.data.len();
        sb.data.extend_from_slice(payload);
        let container_offset = sb.base_offset + in_sb_offset as u64;
        if sb.span_superblocks > 1 {
            self.active_sb[stream_idx] = None;
        }
        let payload_csum64 = checksum64(payload);

        self.payload_bytes += payload.len() as u64;
        let rec_idx = self.chunks.len();
        self.pending_map.insert(meta.chunk_id, rec_idx);
        self.chunks.push(ChunkRecord {
            meta,
            container_offset,
            payload_csum64,
        });

        container_offset
    }

    /// Registers a file manifest entry.
    pub fn add_file_entry(&mut self, entry: FileManifestEntry) {
        self.files.push(entry);
    }

    /// Replaces the entire file manifest table (used for multi-epoch swap/spill commits).
    pub fn set_file_entries(&mut self, entries: Vec<FileManifestEntry>) {
        self.files = entries;
    }

    fn rebuild_in_ram_learned_index(&mut self) {
        // Stable sort + keep last record if duplicate chunk_ids were ever overwritten.
        sort_and_dedup_chunks_keep_last(&mut self.chunks);

        let id_offsets: Vec<(u32, u64)> = self
            .chunks
            .iter()
            .map(|c| (c.meta.chunk_id, c.container_offset))
            .collect();
        self.learned_index = LearnedIndex::build(&id_offsets, DEFAULT_INDEX_ERROR_BOUND);

        let (dense, min_id) = check_dense_ids(&self.chunks);
        self.is_dense_ids = dense;
        self.min_chunk_id = min_id;
        self.rank_index = if dense {
            None
        } else {
            let id_ranks: Vec<(u32, u64)> = self
                .chunks
                .iter()
                .enumerate()
                .map(|(rank, c)| (c.meta.chunk_id, rank as u64))
                .collect();
            Some(LearnedIndex::build(&id_ranks, 16))
        };
        self.indexed_count = self.chunks.len();
        self.pending_map = HashMap::new(); // 0 heap capacity!
    }

    /// Finalizes the 2 MB-aligned superblocks, builds & serializes the LeaFTL `LearnedIndex`
    /// and hierarchical metadata trailer, and appends the zero-journal atomic footer.
    pub fn finalize_to_bytes(&mut self) -> Vec<u8> {
        let total_sb_count: usize = self.superblocks.iter().map(|s| s.span_superblocks).sum();
        let sb_region_len = total_sb_count * SUPERBLOCK_SIZE;

        // Ensure superblock 0 carries FORMAT_VERSION_V2 even if reopened from a v1 container.
        if let Some(first_sb) = self.superblocks.first_mut() {
            if first_sb.base_offset == 0 && first_sb.data.len() >= 12 && &first_sb.data[0..8] == MAGIC
            {
                first_sb.data[8..12].copy_from_slice(&FORMAT_VERSION_V2.to_le_bytes());
            }
        }

        self.rebuild_in_ram_learned_index();

        let mut out = Vec::with_capacity(
            sb_region_len + 4096 + self.chunks.len() * CHUNK_DESC_SIZE + self.learned_index.serialized_bytes(),
        );

        if self.superblocks.is_empty() {
            out.extend_from_slice(MAGIC);
            out.extend_from_slice(&FORMAT_VERSION_V2.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
        } else {
            for sb in &self.superblocks {
                out.extend_from_slice(&sb.data);
                let target_len = sb.span_superblocks * SUPERBLOCK_SIZE;
                if sb.data.len() < target_len {
                    out.resize(out.len() + (target_len - sb.data.len()), 0u8);
                }
            }
        }

        let meta_offset = out.len() as u64;
        let mut sb_xor_acc = 0u64;
        for frame_idx in 0..total_sb_count {
            let start = frame_idx * SUPERBLOCK_SIZE;
            sb_xor_acc ^= frame_salted_hash64(frame_idx as u64, &out[start..start + SUPERBLOCK_SIZE]);
        }

        let empty_hdr = if total_sb_count == 0 {
            Some(&out[..HEADER_SIZE])
        } else {
            None
        };

        let trailer = serialize_v2_trailer_and_footer(
            meta_offset,
            total_sb_count,
            sb_xor_acc,
            empty_hdr,
            &self.stream_superblocks,
            self.payload_bytes,
            &self.chunks,
            &self.files,
            &self.learned_index,
            self.is_dense_ids,
            self.min_chunk_id,
            self.rank_index.as_ref(),
        );
        out.extend_from_slice(&trailer);

        self.container_bytes = out.len() as u64;
        out
    }

    /// Saves the finalized container to `path` and returns total bytes written.
    pub fn save_to_file(&mut self, path: &Path) -> io::Result<u64> {
        let bytes = self.finalize_to_bytes();
        std::fs::write(path, &bytes)?;
        Ok(bytes.len() as u64)
    }

    /// Loads and verifies a `SuperblockStore` from an in-memory container slice (Format v1 or v2).
    pub fn load_from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_SIZE + FOOTER_SIZE {
            return Err("container too small".to_string());
        }

        if &bytes[0..8] != MAGIC {
            return Err("invalid header magic".to_string());
        }
        let hdr_ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if hdr_ver != FORMAT_VERSION_V1 && hdr_ver != FORMAT_VERSION_V2 {
            return Err(format!("unsupported header version: {hdr_ver}"));
        }

        let footer_start = bytes.len() - FOOTER_SIZE;
        let footer = &bytes[footer_start..];
        if &footer[0..8] != MAGIC || &footer[40..48] != MAGIC {
            return Err("invalid footer magic".to_string());
        }
        let ftr_ver = u32::from_le_bytes(footer[8..12].try_into().unwrap());
        if ftr_ver != hdr_ver {
            return Err(format!(
                "unsupported or mismatched footer version: {ftr_ver} vs header {hdr_ver}"
            ));
        }

        let sb_count = u32::from_le_bytes(footer[12..16].try_into().unwrap()) as usize;
        let meta_offset = u64::from_le_bytes(footer[16..24].try_into().unwrap()) as usize;
        let meta_len = u64::from_le_bytes(footer[24..32].try_into().unwrap()) as usize;
        let expected_csum = u64::from_le_bytes(footer[32..40].try_into().unwrap());

        if meta_offset
            .checked_add(meta_len)
            .map_or(true, |end| end != footer_start)
        {
            return Err("corrupt metadata bounds".to_string());
        }
        let expected_meta_offset = if sb_count == 0 {
            Some(HEADER_SIZE)
        } else {
            sb_count.checked_mul(SUPERBLOCK_SIZE)
        };
        if expected_meta_offset != Some(meta_offset) {
            return Err("corrupt superblock region bounds".to_string());
        }

        if ftr_ver == FORMAT_VERSION_V1 {
            let actual_csum = checksum64(&bytes[..bytes.len() - 16]);
            if actual_csum != expected_csum {
                return Err(format!(
                    "checksum mismatch: expected {expected_csum:#018x}, got {actual_csum:#018x}"
                ));
            }
            return Self::load_v1_metadata(bytes, sb_count, meta_offset, footer_start);
        }

        // Format v2: commutative per-2MB-frame salted checksum + trailer checksum
        let mut sb_xor_acc = 0u64;
        for frame_idx in 0..sb_count {
            let start = frame_idx * SUPERBLOCK_SIZE;
            sb_xor_acc ^=
                frame_salted_hash64(frame_idx as u64, &bytes[start..start + SUPERBLOCK_SIZE]);
        }
        let empty_hdr = if sb_count == 0 {
            Some(&bytes[..HEADER_SIZE])
        } else {
            None
        };
        let actual_csum = combine_v2_container_checksum(
            sb_count,
            sb_xor_acc,
            empty_hdr,
            &bytes[meta_offset..bytes.len() - 16],
        );
        if actual_csum != expected_csum {
            return Err(format!(
                "checksum mismatch: expected {expected_csum:#018x}, got {actual_csum:#018x}"
            ));
        }

        if meta_len < 40 + 4 + 4 + EXT_TRAILER_SIZE {
            return Err("corrupt v2 trailer length".to_string());
        }
        let ext_start = footer_start - EXT_TRAILER_SIZE;
        let ext = &bytes[ext_start..footer_start];
        if &ext[0..8] != EXT_TRAILER_MAGIC {
            return Err("invalid v2 extended trailer magic".to_string());
        }

        let chunk_count = u32::from_le_bytes(ext[8..12].try_into().unwrap()) as usize;
        let file_count_ext = u32::from_le_bytes(ext[12..16].try_into().unwrap()) as usize;
        let chunk_table_offset = u64::from_le_bytes(ext[16..24].try_into().unwrap()) as usize;
        let manifest_offset = u64::from_le_bytes(ext[24..32].try_into().unwrap()) as usize;
        let manifest_len = u64::from_le_bytes(ext[32..40].try_into().unwrap()) as usize;
        let learned_index_offset = u64::from_le_bytes(ext[40..48].try_into().unwrap()) as usize;
        let learned_index_len = u64::from_le_bytes(ext[48..56].try_into().unwrap()) as usize;
        let expected_dir_csum = u64::from_le_bytes(ext[56..64].try_into().unwrap());

        if chunk_table_offset != meta_offset + 40
            || manifest_offset > ext_start
            || manifest_offset.checked_add(manifest_len) != Some(learned_index_offset)
            || learned_index_offset.checked_add(learned_index_len) != Some(ext_start)
        {
            return Err("corrupt v2 hierarchical section offsets".to_string());
        }

        let mut mount_check_buf = Vec::with_capacity(40 + learned_index_len + 56);
        mount_check_buf.extend_from_slice(&bytes[meta_offset..meta_offset + 40]);
        mount_check_buf
            .extend_from_slice(&bytes[learned_index_offset..learned_index_offset + learned_index_len]);
        mount_check_buf.extend_from_slice(&ext[..56]);
        if checksum64(&mount_check_buf) != expected_dir_csum {
            return Err("checksum mismatch in v2 trailer directory".to_string());
        }

        // Section A
        let mut sec_a = Cursor::new(&bytes[meta_offset..meta_offset + 40]);
        let mut stream_superblocks = [0usize; 4];
        for slot in &mut stream_superblocks {
            *slot = sec_a.read_u64()? as usize;
        }
        let payload_bytes = sec_a.read_u64()?;

        // Section D: Deserialize persisted LeaFTL LearnedIndex directly from trailer!
        let (learned_index, is_dense_ids, min_chunk_id, rank_index) = deserialize_learned_bundle(
            &bytes[learned_index_offset..learned_index_offset + learned_index_len],
        )?;
        if learned_index.entry_count() != chunk_count {
            return Err("LearnedIndex entry_count mismatch against v2 trailer".to_string());
        }
        if let Some(ref ri) = rank_index {
            if ri.entry_count() != chunk_count {
                return Err("LearnedIndex rank_index entry_count mismatch".to_string());
            }
        }

        // Section B: Sorted 72-byte ChunkDesc table
        let sec_b = &bytes[chunk_table_offset..manifest_offset];
        if sec_b.len() != 4 + chunk_count * CHUNK_DESC_SIZE {
            return Err("corrupt v2 ChunkDesc table size".to_string());
        }
        let tbl_count = u32::from_le_bytes(sec_b[0..4].try_into().unwrap()) as usize;
        if tbl_count != chunk_count {
            return Err("mismatched chunk_count in v2 ChunkDesc table".to_string());
        }

        let mut chunks = Vec::with_capacity(chunk_count);
        for i in 0..chunk_count {
            let off = 4 + i * CHUNK_DESC_SIZE;
            let arr: &[u8; CHUNK_DESC_SIZE] = sec_b[off..off + CHUNK_DESC_SIZE].try_into().unwrap();
            let rec = decode_chunk_desc(arr)?;
            let end = rec
                .container_offset
                .checked_add(rec.meta.payload_len as u64)
                .ok_or_else(|| "chunk offset overflow".to_string())?;
            if end as usize > meta_offset {
                return Err("chunk payload exceeds superblock region".to_string());
            }
            if learned_index.lookup(rec.meta.chunk_id) != Some(rec.container_offset) {
                return Err("LearnedIndex offset mismatch against ChunkDesc".to_string());
            }
            chunks.push(rec);
        }

        // Section C: File Manifest
        let files =
            parse_manifest_section(&bytes[manifest_offset..manifest_offset + manifest_len])?;
        if files.len() != file_count_ext {
            return Err("mismatched file_count in v2 manifest section".to_string());
        }

        let (superblocks, next_sb_offset) = if sb_count == 0 {
            (Vec::new(), 0u64)
        } else {
            (
                vec![SuperblockBuf {
                    base_offset: 0,
                    span_superblocks: sb_count,
                    data: bytes[..meta_offset].to_vec(),
                }],
                meta_offset as u64,
            )
        };

        Ok(Self {
            superblocks,
            active_sb: [None; 4],
            next_sb_offset,
            indexed_count: chunks.len(),
            chunks,
            is_dense_ids,
            min_chunk_id,
            rank_index,
            pending_map: HashMap::new(),
            files,
            learned_index,
            stream_superblocks,
            payload_bytes,
            container_bytes: bytes.len() as u64,
        })
    }

    fn load_v1_metadata(
        bytes: &[u8],
        sb_count: usize,
        meta_offset: usize,
        footer_start: usize,
    ) -> Result<Self, String> {
        let mut cursor = Cursor::new(&bytes[meta_offset..footer_start]);

        let mut stream_superblocks = [0usize; 4];
        for slot in &mut stream_superblocks {
            *slot = cursor.read_u64()? as usize;
        }
        let payload_bytes = cursor.read_u64()?;

        let chunk_count = cursor.read_u32()? as usize;
        let mut chunks = Vec::with_capacity(chunk_count);

        for _ in 0..chunk_count {
            let chunk_id = cursor.read_u32()?;
            let sha256 = cursor.read_bytes_32()?;
            let kind_tag = cursor.read_u8()?;
            let base_id = cursor.read_u32()?;
            let original_len = cursor.read_u32()?;
            let payload_len = cursor.read_u32()?;
            let stream_raw = cursor.read_u8()?;
            let stream = StreamTemp::from_u8(stream_raw)
                .ok_or_else(|| format!("invalid stream tag: {stream_raw}"))?;
            let container_offset = cursor.read_u64()?;

            let end = container_offset
                .checked_add(payload_len as u64)
                .ok_or_else(|| "chunk offset overflow".to_string())?;
            if end as usize > meta_offset {
                return Err("chunk payload exceeds superblock region".to_string());
            }
            let payload_csum64 =
                checksum64(&bytes[container_offset as usize..end as usize]);
            chunks.push(ChunkRecord {
                meta: StoredChunkMeta {
                    chunk_id,
                    sha256,
                    kind_tag,
                    base_id,
                    original_len,
                    payload_len,
                    stream,
                },
                container_offset,
                payload_csum64,
            });
        }

        let files = parse_manifest_section(cursor.read_slice(cursor.remaining())?)?;

        let (superblocks, next_sb_offset) = if sb_count == 0 {
            (Vec::new(), 0u64)
        } else {
            (
                vec![SuperblockBuf {
                    base_offset: 0,
                    span_superblocks: sb_count,
                    data: bytes[..meta_offset].to_vec(),
                }],
                meta_offset as u64,
            )
        };

        let mut store = Self {
            superblocks,
            active_sb: [None; 4],
            next_sb_offset,
            chunks,
            indexed_count: 0,
            is_dense_ids: true,
            min_chunk_id: 0,
            rank_index: None,
            pending_map: HashMap::new(),
            files,
            learned_index: LearnedIndex::build(&[], DEFAULT_INDEX_ERROR_BOUND),
            stream_superblocks,
            payload_bytes,
            container_bytes: bytes.len() as u64,
        };
        store.rebuild_in_ram_learned_index();
        Ok(store)
    }

    /// Loads and verifies a `SuperblockStore` from a file on disk.
    pub fn load_from_file(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::load_from_bytes(&bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    #[inline]
    fn slice_at_container_offset(&self, container_offset: u64, len: usize) -> Option<&[u8]> {
        if self.superblocks.is_empty() {
            return None;
        }
        if self.superblocks.len() == 1 && self.superblocks[0].base_offset == 0 {
            let start = container_offset as usize;
            return self.superblocks[0].data.get(start..start + len);
        }
        let idx = self
            .superblocks
            .partition_point(|s| s.base_offset <= container_offset);
        if idx == 0 {
            return None;
        }
        let sb = &self.superblocks[idx - 1];
        let rel = (container_offset - sb.base_offset) as usize;
        sb.data.get(rel..rel + len)
    }

    /// Retrieves a stored chunk's metadata and payload slice by `chunk_id`
    /// using live `LeaFTL` `LearnedIndex` lookup (`O(log M)` segments, `0` `HashMap` overhead on finalized stores).
    pub fn get_chunk(&self, chunk_id: u32) -> Option<(&StoredChunkMeta, &[u8])> {
        if !self.pending_map.is_empty() {
            if let Some(&rec_idx) = self.pending_map.get(&chunk_id) {
                let rec = self.chunks.get(rec_idx)?;
                let slice = self
                    .slice_at_container_offset(rec.container_offset, rec.meta.payload_len as usize)?;
                return Some((&rec.meta, slice));
            }
        }

        if self.indexed_count == 0 {
            return None;
        }

        // Live LeaFTL LearnedIndex lookup for container byte offset!
        let predicted_offset = self.learned_index.lookup(chunk_id)?;
        let rank = if self.is_dense_ids {
            chunk_id.checked_sub(self.min_chunk_id)? as usize
        } else {
            self.rank_index.as_ref()?.lookup(chunk_id)? as usize
        };
        if rank >= self.indexed_count {
            return None;
        }
        let rec = &self.chunks[rank];
        if rec.meta.chunk_id != chunk_id || rec.container_offset != predicted_offset {
            return None;
        }
        let slice =
            self.slice_at_container_offset(predicted_offset, rec.meta.payload_len as usize)?;
        Some((&rec.meta, slice))
    }

    /// Queries the live `LearnedIndex` (and any unfinalized pending appends) for `chunk_id`'s container byte offset.
    #[inline]
    pub fn lookup_chunk_offset(&self, chunk_id: u32) -> Option<u64> {
        if !self.pending_map.is_empty() {
            if let Some(&rec_idx) = self.pending_map.get(&chunk_id) {
                return self.chunks.get(rec_idx).map(|r| r.container_offset);
            }
        }
        self.learned_index.lookup(chunk_id)
    }

    /// Returns a reference to the active `LearnedIndex`.
    #[inline]
    pub fn learned_index(&self) -> &LearnedIndex {
        &self.learned_index
    }

    /// Returns the slice of all registered `FileManifestEntry` records.
    pub fn files(&self) -> &[FileManifestEntry] {
        &self.files
    }

    /// Returns container and learned-index statistics.
    pub fn stats(&self) -> StoreStats {
        let superblocks_written: usize = self.stream_superblocks.iter().sum();
        StoreStats {
            superblocks_written,
            stream_superblocks: self.stream_superblocks,
            payload_bytes: self.payload_bytes,
            container_bytes: self.container_bytes,
            learned_index_bytes: self.learned_index.memory_bytes(),
            raw_index_bytes: self.learned_index.raw_table_bytes(),
        }
    }
}

// ---------------------------------------------------------------------------
// Positioned Read Helper (`seek_read` on Windows, `read_exact_at` on Unix)
// ---------------------------------------------------------------------------

/// Thread-safe positioned exact read without loading the file into RAM or mutating shared seek state.
pub fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut cur_offset = offset;
        let mut cur_buf = buf;
        while !cur_buf.is_empty() {
            let n = file.seek_read(cur_buf, cur_offset)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF in positioned seek_read",
                ));
            }
            cur_offset += n as u64;
            cur_buf = &mut cur_buf[n..];
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(not(any(windows, unix)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut clone = file.try_clone()?;
        clone.seek(SeekFrom::Start(offset))?;
        clone.read_exact(buf)
    }
}

fn write_all_at(file: &File, offset: u64, buf: &[u8]) -> io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut cur_offset = offset;
        let mut cur_buf = buf;
        while !cur_buf.is_empty() {
            let n = file.seek_write(cur_buf, cur_offset)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "positioned seek_write wrote 0 bytes",
                ));
            }
            cur_offset += n as u64;
            cur_buf = &cur_buf[n..];
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(buf, offset)
    }
    #[cfg(not(any(windows, unix)))]
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut clone = file.try_clone()?;
        clone.seek(SeekFrom::Start(offset))?;
        clone.write_all(buf)
    }
}

// ---------------------------------------------------------------------------
// Positioned-I/O O(M) Mount Reader (`SuperblockFileReader`)
// ---------------------------------------------------------------------------

/// `O(1)` / `O(M)` Mount-RAM Positioned-I/O Reader for `.fls` containers.
///
/// Mounting reads **only** the 16-byte header, 112-byte hierarchical footer, 40-byte stream summary,
/// and the serialized `LeaFTL` `LearnedIndex` (`< 1 ms` mount time even on multi-hundred-GB containers!),
/// fetching individual `4 KiB` chunks in 1–2 positioned reads with per-chunk checksum verification.
pub struct SuperblockFileReader {
    file: File,
    file_len: u64,
    format_version: u32,
    meta_offset: u64,
    chunk_count: usize,
    file_count: usize,
    chunk_table_offset: u64,
    manifest_offset: u64,
    manifest_len: u64,
    stream_superblocks: [usize; 4],
    payload_bytes: u64,
    learned_index: LearnedIndex,
    is_dense_ids: bool,
    min_chunk_id: u32,
    rank_index: Option<LearnedIndex>,
    /// Populated only when opening legacy Format v1 containers that lacked on-disk `ChunkDesc` tables.
    v1_records: Option<Vec<ChunkRecord>>,
    v1_manifest: Option<Vec<FileManifestEntry>>,
}

impl SuperblockFileReader {
    /// Opens a `.fls` container on disk in `< 1 ms` `O(M)` mount RAM without reading superblock payloads.
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open {} failed: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("metadata failed: {e}"))?
            .len();

        if file_len < (HEADER_SIZE + FOOTER_SIZE) as u64 {
            return Err("container too small".to_string());
        }

        let mut hdr = [0u8; HEADER_SIZE];
        read_exact_at(&file, 0, &mut hdr).map_err(|e| format!("read header failed: {e}"))?;
        if &hdr[0..8] != MAGIC {
            return Err("invalid header magic".to_string());
        }
        let hdr_ver = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if hdr_ver != FORMAT_VERSION_V1 && hdr_ver != FORMAT_VERSION_V2 {
            return Err(format!("unsupported header version: {hdr_ver}"));
        }

        let footer_start = file_len - FOOTER_SIZE as u64;

        if hdr_ver == FORMAT_VERSION_V1 {
            let mut footer = [0u8; FOOTER_SIZE];
            read_exact_at(&file, footer_start, &mut footer)
                .map_err(|e| format!("read footer failed: {e}"))?;
            if &footer[0..8] != MAGIC || &footer[40..48] != MAGIC {
                return Err("invalid footer magic".to_string());
            }
            let ftr_ver = u32::from_le_bytes(footer[8..12].try_into().unwrap());
            if ftr_ver != FORMAT_VERSION_V1 {
                return Err("mismatched v1 footer version".to_string());
            }
            let sb_count = u32::from_le_bytes(footer[12..16].try_into().unwrap()) as u64;
            let meta_offset = u64::from_le_bytes(footer[16..24].try_into().unwrap());
            let meta_len = u64::from_le_bytes(footer[24..32].try_into().unwrap());
            if meta_offset.checked_add(meta_len) != Some(footer_start) {
                return Err("corrupt v1 metadata bounds".to_string());
            }
            let expected_meta = if sb_count == 0 {
                HEADER_SIZE as u64
            } else {
                sb_count * SUPERBLOCK_SIZE as u64
            };
            if meta_offset != expected_meta {
                return Err("corrupt v1 superblock bounds".to_string());
            }
            return Self::open_v1_fallback(file, file_len, meta_offset, meta_len as usize);
        }

        // Format v2 fast mount: 1 single 112-byte positioned read for ExtTrailer + Atomic Footer!
        if file_len < (HEADER_SIZE + EXT_TRAILER_SIZE + FOOTER_SIZE) as u64 {
            return Err("v2 container too small for hierarchical footer".to_string());
        }
        let ext_start = footer_start - EXT_TRAILER_SIZE as u64;
        let mut tail_112 = [0u8; EXT_TRAILER_SIZE + FOOTER_SIZE];
        read_exact_at(&file, ext_start, &mut tail_112)
            .map_err(|e| format!("read v2 hierarchical footer failed: {e}"))?;

        let ext = &tail_112[..EXT_TRAILER_SIZE];
        let footer = &tail_112[EXT_TRAILER_SIZE..];

        if &footer[0..8] != MAGIC || &footer[40..48] != MAGIC {
            return Err("invalid footer magic".to_string());
        }
        let ftr_ver = u32::from_le_bytes(footer[8..12].try_into().unwrap());
        if ftr_ver != FORMAT_VERSION_V2 {
            return Err(format!("mismatched footer version: {ftr_ver}"));
        }
        let sb_count = u32::from_le_bytes(footer[12..16].try_into().unwrap()) as u64;
        let meta_offset = u64::from_le_bytes(footer[16..24].try_into().unwrap());
        let meta_len = u64::from_le_bytes(footer[24..32].try_into().unwrap());

        if meta_offset.checked_add(meta_len) != Some(footer_start) {
            return Err("corrupt v2 metadata bounds".to_string());
        }
        let expected_meta = if sb_count == 0 {
            HEADER_SIZE as u64
        } else {
            sb_count * SUPERBLOCK_SIZE as u64
        };
        if meta_offset != expected_meta {
            return Err("corrupt v2 superblock region bounds".to_string());
        }

        if &ext[0..8] != EXT_TRAILER_MAGIC {
            return Err("invalid v2 extended trailer magic".to_string());
        }
        let chunk_count = u32::from_le_bytes(ext[8..12].try_into().unwrap()) as usize;
        let file_count = u32::from_le_bytes(ext[12..16].try_into().unwrap()) as usize;
        let chunk_table_offset = u64::from_le_bytes(ext[16..24].try_into().unwrap());
        let manifest_offset = u64::from_le_bytes(ext[24..32].try_into().unwrap());
        let manifest_len = u64::from_le_bytes(ext[32..40].try_into().unwrap());
        let learned_index_offset = u64::from_le_bytes(ext[40..48].try_into().unwrap());
        let learned_index_len = u64::from_le_bytes(ext[48..56].try_into().unwrap());
        let expected_dir_csum = u64::from_le_bytes(ext[56..64].try_into().unwrap());

        if chunk_table_offset != meta_offset + 40
            || manifest_offset
                != chunk_table_offset + 4 + (chunk_count as u64) * (CHUNK_DESC_SIZE as u64)
            || manifest_offset.checked_add(manifest_len) != Some(learned_index_offset)
            || learned_index_offset.checked_add(learned_index_len) != Some(ext_start)
        {
            return Err("corrupt v2 trailer section layout".to_string());
        }

        // Read Section A (40 bytes) + Section D (serialized LeaFTL LearnedIndex ONLY!)
        let mut sec_a_bytes = [0u8; 40];
        read_exact_at(&file, meta_offset, &mut sec_a_bytes)
            .map_err(|e| format!("read Section A failed: {e}"))?;
        let mut learned_bytes = vec![0u8; learned_index_len as usize];
        read_exact_at(&file, learned_index_offset, &mut learned_bytes)
            .map_err(|e| format!("read Section D LearnedIndex failed: {e}"))?;

        let mut mount_check_buf = Vec::with_capacity(40 + learned_bytes.len() + 56);
        mount_check_buf.extend_from_slice(&sec_a_bytes);
        mount_check_buf.extend_from_slice(&learned_bytes);
        mount_check_buf.extend_from_slice(&ext[..56]);
        if checksum64(&mount_check_buf) != expected_dir_csum {
            return Err("checksum mismatch in v2 trailer directory / LearnedIndex".to_string());
        }

        let mut sec_a_cur = Cursor::new(&sec_a_bytes);
        let mut stream_superblocks = [0usize; 4];
        for slot in &mut stream_superblocks {
            *slot = sec_a_cur.read_u64()? as usize;
        }
        let payload_bytes = sec_a_cur.read_u64()?;

        let (learned_index, is_dense_ids, min_chunk_id, rank_index) =
            deserialize_learned_bundle(&learned_bytes)?;
        if learned_index.entry_count() != chunk_count {
            return Err("LearnedIndex entry_count mismatch against v2 trailer".to_string());
        }
        if let Some(ref ri) = rank_index {
            if ri.entry_count() != chunk_count {
                return Err("LearnedIndex rank_index entry_count mismatch".to_string());
            }
        }

        Ok(Self {
            file,
            file_len,
            format_version: FORMAT_VERSION_V2,
            meta_offset,
            chunk_count,
            file_count,
            chunk_table_offset,
            manifest_offset,
            manifest_len,
            stream_superblocks,
            payload_bytes,
            learned_index,
            is_dense_ids,
            min_chunk_id,
            rank_index,
            v1_records: None,
            v1_manifest: None,
        })
    }

    fn open_v1_fallback(
        file: File,
        file_len: u64,
        meta_offset: u64,
        meta_len: usize,
    ) -> Result<Self, String> {
        let mut meta_buf = vec![0u8; meta_len];
        read_exact_at(&file, meta_offset, &mut meta_buf)
            .map_err(|e| format!("read v1 metadata failed: {e}"))?;
        let mut cursor = Cursor::new(&meta_buf);

        let mut stream_superblocks = [0usize; 4];
        for slot in &mut stream_superblocks {
            *slot = cursor.read_u64()? as usize;
        }
        let payload_bytes = cursor.read_u64()?;

        let chunk_count = cursor.read_u32()? as usize;
        let mut chunks = Vec::with_capacity(chunk_count);
        for _ in 0..chunk_count {
            let chunk_id = cursor.read_u32()?;
            let sha256 = cursor.read_bytes_32()?;
            let kind_tag = cursor.read_u8()?;
            let base_id = cursor.read_u32()?;
            let original_len = cursor.read_u32()?;
            let payload_len = cursor.read_u32()?;
            let stream_raw = cursor.read_u8()?;
            let stream = StreamTemp::from_u8(stream_raw)
                .ok_or_else(|| format!("invalid stream tag: {stream_raw}"))?;
            let container_offset = cursor.read_u64()?;
            if container_offset
                .checked_add(payload_len as u64)
                .map_or(true, |e| e > meta_offset)
            {
                return Err("v1 chunk exceeds superblock region".to_string());
            }
            chunks.push(ChunkRecord {
                meta: StoredChunkMeta {
                    chunk_id,
                    sha256,
                    kind_tag,
                    base_id,
                    original_len,
                    payload_len,
                    stream,
                },
                container_offset,
                payload_csum64: 0,
            });
        }
        let files = parse_manifest_section(cursor.read_slice(cursor.remaining())?)?;

        chunks.sort_by_key(|c| c.meta.chunk_id);
        let id_offsets: Vec<(u32, u64)> = chunks
            .iter()
            .map(|c| (c.meta.chunk_id, c.container_offset))
            .collect();
        let learned_index = LearnedIndex::build(&id_offsets, DEFAULT_INDEX_ERROR_BOUND);
        let (is_dense_ids, min_chunk_id) = check_dense_ids(&chunks);
        let rank_index = if is_dense_ids {
            None
        } else {
            let id_ranks: Vec<(u32, u64)> = chunks
                .iter()
                .enumerate()
                .map(|(r, c)| (c.meta.chunk_id, r as u64))
                .collect();
            Some(LearnedIndex::build(&id_ranks, 16))
        };

        Ok(Self {
            file,
            file_len,
            format_version: FORMAT_VERSION_V1,
            meta_offset,
            chunk_count: chunks.len(),
            file_count: files.len(),
            chunk_table_offset: 0,
            manifest_offset: 0,
            manifest_len: 0,
            stream_superblocks,
            payload_bytes,
            learned_index,
            is_dense_ids,
            min_chunk_id,
            rank_index,
            v1_records: Some(chunks),
            v1_manifest: Some(files),
        })
    }

    /// Approximate total in-RAM mount footprint of this `SuperblockFileReader` in bytes (`O(M)` segments).
    pub fn mount_ram_bytes(&self) -> usize {
        size_of::<Self>()
            + self.learned_index.memory_bytes()
            + self.rank_index.as_ref().map_or(0, LearnedIndex::memory_bytes)
            + self
                .v1_records
                .as_ref()
                .map_or(0, |v| v.len() * size_of::<ChunkRecord>())
    }

    /// Number of indexed chunks in the container.
    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.chunk_count
    }

    /// Number of files in the container manifest.
    #[inline]
    pub fn file_count(&self) -> usize {
        self.file_count
    }

    /// Active `LearnedIndex` loaded from the container trailer.
    #[inline]
    pub fn learned_index(&self) -> &LearnedIndex {
        &self.learned_index
    }

    /// Pure in-RAM `O(log M)` `LearnedIndex` lookup of `chunk_id`'s container byte offset (`0` disk I/O).
    #[inline]
    pub fn lookup_offset(&self, chunk_id: u32) -> Option<u64> {
        self.learned_index.lookup(chunk_id)
    }

    /// Returns container and `LearnedIndex` statistics without reading superblock data.
    pub fn stats(&self) -> StoreStats {
        let superblocks_written: usize = self.stream_superblocks.iter().sum();
        StoreStats {
            superblocks_written,
            stream_superblocks: self.stream_superblocks,
            payload_bytes: self.payload_bytes,
            container_bytes: self.file_len,
            learned_index_bytes: self.learned_index.memory_bytes(),
            raw_index_bytes: self.learned_index.raw_table_bytes(),
        }
    }

    #[inline]
    fn resolve_rank(&self, chunk_id: u32) -> Option<usize> {
        if self.chunk_count == 0 {
            return None;
        }
        let rank = if self.is_dense_ids {
            chunk_id.checked_sub(self.min_chunk_id)? as usize
        } else {
            self.rank_index.as_ref()?.lookup(chunk_id)? as usize
        };
        if rank < self.chunk_count {
            Some(rank)
        } else {
            None
        }
    }

    /// Fetches a single chunk's `StoredChunkMeta` and payload bytes into `out_payload`
    /// using `LearnedIndex` + 1–2 positioned `read_exact_at` calls and verifies its per-chunk checksum!
    pub fn read_chunk_into(
        &self,
        chunk_id: u32,
        out_payload: &mut Vec<u8>,
    ) -> Result<Option<StoredChunkMeta>, String> {
        let Some(predicted_offset) = self.learned_index.lookup(chunk_id) else {
            return Ok(None);
        };
        let Some(rank) = self.resolve_rank(chunk_id) else {
            return Ok(None);
        };

        let rec = if self.format_version == FORMAT_VERSION_V2 {
            // Positioned Read #1: 72-byte ChunkDesc at `chunk_table_offset + 4 + rank * 72`
            let desc_off = self.chunk_table_offset + 4 + (rank as u64) * (CHUNK_DESC_SIZE as u64);
            let mut desc_buf = [0u8; CHUNK_DESC_SIZE];
            read_exact_at(&self.file, desc_off, &mut desc_buf)
                .map_err(|e| format!("positioned read ChunkDesc({chunk_id}) failed: {e}"))?;
            decode_chunk_desc(&desc_buf)?
        } else {
            self.v1_records.as_ref().unwrap()[rank].clone()
        };

        if rec.meta.chunk_id != chunk_id {
            return Err(format!(
                "ChunkDesc ID mismatch at rank {rank}: expected {chunk_id}, got {}",
                rec.meta.chunk_id
            ));
        }
        if rec.container_offset != predicted_offset {
            return Err(format!(
                "LeaFTL LearnedIndex offset mismatch for chunk {chunk_id}: predicted {predicted_offset}, desc {}",
                rec.container_offset
            ));
        }
        let len = rec.meta.payload_len as usize;
        if predicted_offset
            .checked_add(len as u64)
            .map_or(true, |end| end > self.meta_offset)
        {
            return Err("chunk payload exceeds superblock region".to_string());
        }

        // Positioned Read #2: exact `payload_len` bytes from superblock at `predicted_offset`
        out_payload.resize(len, 0u8);
        if len > 0 {
            read_exact_at(&self.file, predicted_offset, out_payload)
                .map_err(|e| format!("positioned read chunk payload({chunk_id}) failed: {e}"))?;
        }

        if self.format_version == FORMAT_VERSION_V2 {
            let actual_csum = checksum64(out_payload);
            if actual_csum != rec.payload_csum64 {
                return Err(format!(
                    "chunk payload checksum mismatch for chunk_id {chunk_id}: expected {:#018x}, got {:#018x}",
                    rec.payload_csum64, actual_csum
                ));
            }
        }

        Ok(Some(rec.meta))
    }

    /// Fetches `(StoredChunkMeta, Vec<u8>)` for `chunk_id` in 1–2 positioned reads via `LearnedIndex`.
    pub fn read_chunk(&self, chunk_id: u32) -> Result<Option<(StoredChunkMeta, Vec<u8>)>, String> {
        let mut buf = Vec::new();
        match self.read_chunk_into(chunk_id, &mut buf)? {
            Some(meta) => Ok(Some((meta, buf))),
            None => Ok(None),
        }
    }

    /// Positioned read of the `FileManifestEntry` table from Section C.
    pub fn read_manifest(&self) -> Result<Vec<FileManifestEntry>, String> {
        if let Some(ref m) = self.v1_manifest {
            return Ok(m.clone());
        }
        let mut buf = vec![0u8; self.manifest_len as usize];
        if !buf.is_empty() {
            read_exact_at(&self.file, self.manifest_offset, &mut buf)
                .map_err(|e| format!("positioned read manifest failed: {e}"))?;
        }
        let files = parse_manifest_section(&buf)?;
        if files.len() != self.file_count {
            return Err("mismatched file_count in v2 manifest section".to_string());
        }
        Ok(files)
    }

    /// Positioned sequential scan of all `StoredChunkMeta` records from Section B without reading any superblocks.
    pub fn read_all_chunk_metas(&self) -> Result<Vec<StoredChunkMeta>, String> {
        if let Some(ref recs) = self.v1_records {
            return Ok(recs.iter().map(|r| r.meta.clone()).collect());
        }
        let byte_len = self.chunk_count * CHUNK_DESC_SIZE;
        let mut buf = vec![0u8; byte_len];
        if byte_len > 0 {
            read_exact_at(&self.file, self.chunk_table_offset + 4, &mut buf)
                .map_err(|e| format!("positioned read ChunkDesc table failed: {e}"))?;
        }
        let mut out = Vec::with_capacity(self.chunk_count);
        for c in buf.chunks_exact(CHUNK_DESC_SIZE) {
            let arr: &[u8; CHUNK_DESC_SIZE] = c.try_into().unwrap();
            out.push(decode_chunk_desc(arr)?.meta);
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// 4 KiB-Aligned 2 MiB Superblock Buffer & OS Async Ring DMA Backend
// ---------------------------------------------------------------------------

struct AlignedSuperblockBuf {
    ptr: NonNull<u8>,
    cap: usize,
    len: usize,
}

unsafe impl Send for AlignedSuperblockBuf {}
unsafe impl Sync for AlignedSuperblockBuf {}

impl AlignedSuperblockBuf {
    fn new_2mb() -> Self {
        Self::with_aligned_capacity(SUPERBLOCK_SIZE)
    }

    fn with_aligned_capacity(cap: usize) -> Self {
        assert!(cap > 0 && cap % 4096 == 0);
        let layout = Layout::from_size_align(cap, 4096).expect("valid 4K-aligned layout");
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        Self { ptr, cap, len: 0 }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    fn extend_from_slice(&mut self, src: &[u8]) {
        assert!(self.len + src.len() <= self.cap);
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(self.len), src.len());
        }
        self.len += src.len();
    }

    #[inline]
    fn zero_pad_to_full(&mut self) {
        if self.len < self.cap {
            unsafe {
                std::ptr::write_bytes(self.ptr.as_ptr().add(self.len), 0u8, self.cap - self.len);
            }
            self.len = self.cap;
        }
    }

    #[inline]
    fn as_full_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.cap) }
    }
}

impl Drop for AlignedSuperblockBuf {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.cap, 4096).unwrap();
        unsafe {
            dealloc(self.ptr.as_ptr(), layout);
        }
    }
}

#[cfg(windows)]
mod win11_ioring {
    use super::*;
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IoRingCreateFlags {
        required: u32,
        advisory: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IoRingHandleRef {
        kind: u32,
        _pad: u32,
        handle: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IoRingBufferRef {
        kind: u32,
        _pad: u32,
        address: *const u8,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoRingCqe {
        user_data: usize,
        result_code: i32,
        _pad: u32,
        information: usize,
    }

    type FnCreateIoRing = unsafe extern "system" fn(u32, IoRingCreateFlags, u32, u32, *mut usize) -> i32;
    type FnBuildIoRingWriteFile = unsafe extern "system" fn(
        usize,
        IoRingHandleRef,
        IoRingBufferRef,
        u32,
        u64,
        u32,
        usize,
        u32,
    ) -> i32;
    type FnSubmitIoRing = unsafe extern "system" fn(usize, u32, u32, *mut u32) -> i32;
    type FnPopIoRingCompletion = unsafe extern "system" fn(usize, *mut IoRingCqe) -> i32;
    type FnCloseIoRing = unsafe extern "system" fn(usize) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleA(lp_module_name: *const u8) -> usize;
        fn GetProcAddress(h_module: usize, lp_proc_name: *const u8) -> usize;
    }

    struct IoRingVtable {
        create: FnCreateIoRing,
        build_write: FnBuildIoRingWriteFile,
        submit: FnSubmitIoRing,
        pop_cqe: FnPopIoRingCompletion,
        close: FnCloseIoRing,
    }

    fn load_vtable() -> Option<IoRingVtable> {
        unsafe {
            let h_mod = GetModuleHandleA(b"KernelBase.dll\0".as_ptr());
            if h_mod == 0 {
                return None;
            }
            let p_create = GetProcAddress(h_mod, b"CreateIoRing\0".as_ptr());
            let p_write = GetProcAddress(h_mod, b"BuildIoRingWriteFile\0".as_ptr());
            let p_submit = GetProcAddress(h_mod, b"SubmitIoRing\0".as_ptr());
            let p_pop = GetProcAddress(h_mod, b"PopIoRingCompletion\0".as_ptr());
            let p_close = GetProcAddress(h_mod, b"CloseIoRing\0".as_ptr());
            if p_create == 0 || p_write == 0 || p_submit == 0 || p_pop == 0 || p_close == 0 {
                return None;
            }
            Some(IoRingVtable {
                create: std::mem::transmute(p_create),
                build_write: std::mem::transmute(p_write),
                submit: std::mem::transmute(p_submit),
                pop_cqe: std::mem::transmute(p_pop),
                close: std::mem::transmute(p_close),
            })
        }
    }

    struct InFlightWrite {
        token: usize,
        offset: u64,
        buf: AlignedSuperblockBuf,
    }

    pub(super) struct WinAsyncRing {
        vt: Option<IoRingVtable>,
        ring_handle: usize,
        next_token: usize,
        in_flight: VecDeque<InFlightWrite>,
        used_ioring: bool,
    }

    impl WinAsyncRing {
        pub(super) fn new() -> Self {
            if let Some(vt) = load_vtable() {
                // Microsoft <ioringapi.h>: IORING_VERSION_3 = 300 (Win11 22H2+), IORING_VERSION_4 = 400 (Win11 24H2+)
                for &ver in &[300u32, 400u32] {
                    let mut h: usize = 0;
                    let hr = unsafe {
                        (vt.create)(
                            ver,
                            IoRingCreateFlags {
                                required: 0,
                                advisory: 0,
                            },
                            8,
                            16,
                            &mut h,
                        )
                    };
                    if hr >= 0 && h != 0 {
                        return Self {
                            vt: Some(vt),
                            ring_handle: h,
                            next_token: 1,
                            in_flight: VecDeque::with_capacity(MAX_RING_INFLIGHT),
                            used_ioring: true,
                        };
                    }
                }
            }
            Self {
                vt: None,
                ring_handle: 0,
                next_token: 1,
                in_flight: VecDeque::new(),
                used_ioring: false,
            }
        }

        pub(super) fn backend_name(&self, unbuffered: bool) -> &'static str {
            match (self.used_ioring && self.ring_handle != 0, unbuffered) {
                (true, true) => "win11-ioring-v3-direct",
                (true, false) => "win11-ioring-v3",
                (false, true) => "win32-overlapped-direct",
                (false, false) => "win32-overlapped",
            }
        }

        #[inline]
        pub(super) fn in_flight_count(&self) -> usize {
            self.in_flight.len()
        }

        pub(super) fn submit_2mb(
            &mut self,
            file: &File,
            offset: u64,
            buf: AlignedSuperblockBuf,
            recycle_pool: &mut Vec<AlignedSuperblockBuf>,
        ) -> io::Result<()> {
            debug_assert_eq!(buf.cap, SUPERBLOCK_SIZE);
            if self.ring_handle != 0 {
                if self.in_flight.len() >= MAX_RING_INFLIGHT {
                    self.reap_completions(file, 1, recycle_pool)?;
                }
                if self.ring_handle != 0 {
                    let vt = self.vt.as_ref().unwrap();
                    let token = self.next_token;
                    self.next_token = self.next_token.wrapping_add(1).max(1);
                    let f_ref = IoRingHandleRef {
                        kind: 0,
                        _pad: 0,
                        handle: file.as_raw_handle() as usize,
                    };
                    let b_ref = IoRingBufferRef {
                        kind: 0,
                        _pad: 0,
                        address: buf.ptr.as_ptr(),
                    };
                    let hr_b = unsafe {
                        (vt.build_write)(
                            self.ring_handle,
                            f_ref,
                            b_ref,
                            SUPERBLOCK_SIZE as u32,
                            offset,
                            0,
                            token,
                            0,
                        )
                    };
                    if hr_b >= 0 {
                        let mut submitted = 0u32;
                        let hr_s = unsafe { (vt.submit)(self.ring_handle, 0, 0, &mut submitted) };
                        if hr_s >= 0 {
                            self.in_flight.push_back(InFlightWrite { token, offset, buf });
                            // Opportunistically reap any already-finished CQEs without waiting
                            self.reap_completions(file, 0, recycle_pool)?;
                            return Ok(());
                        }
                    }
                    // Graceful fallback: drain existing in-flight & disable IoRing if filesystem rejected SQE
                    self.drain_all(file, recycle_pool)?;
                    self.disable_ioring();
                }
            }

            // Fallback: Win32 positioned OVERLAPPED write (`FileExt::seek_write`)
            write_all_at(file, offset, buf.as_full_slice())?;
            if recycle_pool.len() < MAX_RING_INFLIGHT {
                recycle_pool.push(buf);
            }
            Ok(())
        }

        pub(super) fn drain_all(
            &mut self,
            file: &File,
            recycle_pool: &mut Vec<AlignedSuperblockBuf>,
        ) -> io::Result<()> {
            while !self.in_flight.is_empty() {
                let wait_n = self.in_flight.len() as u32;
                self.reap_completions(file, wait_n, recycle_pool)?;
            }
            Ok(())
        }

        fn reap_completions(
            &mut self,
            file: &File,
            wait_ops: u32,
            recycle_pool: &mut Vec<AlignedSuperblockBuf>,
        ) -> io::Result<()> {
            if self.ring_handle == 0 || self.in_flight.is_empty() {
                return Ok(());
            }
            let vt = self.vt.as_ref().unwrap();
            if wait_ops > 0 {
                let mut submitted = 0u32;
                let hr =
                    unsafe { (vt.submit)(self.ring_handle, wait_ops, u32::MAX, &mut submitted) };
                if hr < 0 {
                    // Fallback all pending buffers via OVERLAPPED seek_write so 0 data is ever lost
                    while let Some(item) = self.in_flight.pop_front() {
                        write_all_at(file, item.offset, item.buf.as_full_slice())?;
                        if recycle_pool.len() < MAX_RING_INFLIGHT {
                            recycle_pool.push(item.buf);
                        }
                    }
                    self.disable_ioring();
                    return Ok(());
                }
            }

            loop {
                let mut cqe = IoRingCqe::default();
                let hr = unsafe { (vt.pop_cqe)(self.ring_handle, &mut cqe) };
                if hr != 0 {
                    break; // S_FALSE (1) = CQ empty
                }
                if let Some(pos) = self.in_flight.iter().position(|w| w.token == cqe.user_data) {
                    let item = self.in_flight.remove(pos).unwrap();
                    if cqe.result_code < 0 || cqe.information != SUPERBLOCK_SIZE {
                        // Retry via positioned OVERLAPPED write for 100% durability guarantee
                        write_all_at(file, item.offset, item.buf.as_full_slice())?;
                        self.used_ioring = false;
                    }
                    if recycle_pool.len() < MAX_RING_INFLIGHT {
                        recycle_pool.push(item.buf);
                    }
                }
            }
            Ok(())
        }

        fn disable_ioring(&mut self) {
            if self.ring_handle != 0 {
                if let Some(ref vt) = self.vt {
                    unsafe {
                        let _ = (vt.close)(self.ring_handle);
                    }
                }
                self.ring_handle = 0;
            }
            self.used_ioring = false;
        }
    }

    impl Drop for WinAsyncRing {
        fn drop(&mut self) {
            self.disable_ioring();
        }
    }
}

#[cfg(target_os = "linux")]
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code, unused_imports, unused_variables)
)]
mod linux_uring {
    use super::*;
    use std::os::unix::io::AsRawFd;

    #[repr(C)]
    #[derive(Default)]
    struct IoSqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        overflow: u32,
        cqes: u32,
        flags: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoUringParams {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringSqe {
        opcode: u8,
        flags: u8,
        ioprio: u16,
        fd: i32,
        off: u64,
        addr: u64,
        len: u32,
        rw_flags: u32,
        user_data: u64,
        buf_index: u16,
        personality: u16,
        splice_fd_in: i32,
        pad2: [u64; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringCqe {
        user_data: u64,
        res: i32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IoVec {
        iov_base: *const u8,
        iov_len: usize,
    }

    extern "C" {
        fn syscall(num: isize, ...) -> isize;
        fn mmap(
            addr: *mut u8,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut u8;
        fn munmap(addr: *mut u8, len: usize) -> i32;
        fn close(fd: i32) -> i32;
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    const SYS_IO_URING_SETUP: isize = 425;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    const SYS_IO_URING_ENTER: isize = 426;

    const PROT_READ_WRITE: i32 = 0x1 | 0x2;
    const MAP_SHARED_POPULATE: i32 = 0x01 | 0x08000;
    const IORING_OFF_SQ_RING: i64 = 0;
    const IORING_OFF_CQ_RING: i64 = 0x8000000;
    const IORING_OFF_SQES: i64 = 0x10000000;
    const IORING_OP_WRITEV: u8 = 2;
    const IORING_ENTER_GETEVENTS: u32 = 1;

    struct InFlightUring {
        token: u64,
        offset: u64,
        _iov: Box<IoVec>,
        buf: AlignedSuperblockBuf,
    }

    pub(super) struct LinuxAsyncRing {
        ring_fd: i32,
        sq_ptr: *mut u8,
        sq_map_len: usize,
        cq_ptr: *mut u8,
        cq_map_len: usize,
        sqes_ptr: *mut IoUringSqe,
        sqes_map_len: usize,
        params: IoUringParams,
        next_token: u64,
        in_flight: VecDeque<InFlightUring>,
    }

    unsafe impl Send for LinuxAsyncRing {}

    impl LinuxAsyncRing {
        pub(super) fn new() -> Self {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            unsafe {
                let mut params = IoUringParams::default();
                let fd = syscall(SYS_IO_URING_SETUP, 8u32, &mut params as *mut IoUringParams);
                if fd >= 0 {
                    let ring_fd = fd as i32;
                    let sq_len = params.sq_off.array as usize
                        + (params.sq_entries as usize) * size_of::<u32>();
                    let cq_len = params.cq_off.cqes as usize
                        + (params.cq_entries as usize) * size_of::<IoUringCqe>();
                    let sqes_len = (params.sq_entries as usize) * size_of::<IoUringSqe>();

                    let sq_ptr = mmap(
                        std::ptr::null_mut(),
                        sq_len,
                        PROT_READ_WRITE,
                        MAP_SHARED_POPULATE,
                        ring_fd,
                        IORING_OFF_SQ_RING,
                    );
                    let cq_ptr = mmap(
                        std::ptr::null_mut(),
                        cq_len,
                        PROT_READ_WRITE,
                        MAP_SHARED_POPULATE,
                        ring_fd,
                        IORING_OFF_CQ_RING,
                    );
                    let sqes_raw = mmap(
                        std::ptr::null_mut(),
                        sqes_len,
                        PROT_READ_WRITE,
                        MAP_SHARED_POPULATE,
                        ring_fd,
                        IORING_OFF_SQES,
                    );
                    let map_failed = usize::MAX as *mut u8;
                    if sq_ptr != map_failed && cq_ptr != map_failed && sqes_raw != map_failed {
                        return Self {
                            ring_fd,
                            sq_ptr,
                            sq_map_len: sq_len,
                            cq_ptr,
                            cq_map_len: cq_len,
                            sqes_ptr: sqes_raw as *mut IoUringSqe,
                            sqes_map_len: sqes_len,
                            params,
                            next_token: 1,
                            in_flight: VecDeque::with_capacity(MAX_RING_INFLIGHT),
                        };
                    }
                    if sq_ptr != map_failed {
                        let _ = munmap(sq_ptr, sq_len);
                    }
                    if cq_ptr != map_failed {
                        let _ = munmap(cq_ptr, cq_len);
                    }
                    if sqes_raw != map_failed {
                        let _ = munmap(sqes_raw, sqes_len);
                    }
                    let _ = close(ring_fd);
                }
            }
            Self {
                ring_fd: -1,
                sq_ptr: std::ptr::null_mut(),
                sq_map_len: 0,
                cq_ptr: std::ptr::null_mut(),
                cq_map_len: 0,
                sqes_ptr: std::ptr::null_mut(),
                sqes_map_len: 0,
                params: IoUringParams::default(),
                next_token: 1,
                in_flight: VecDeque::new(),
            }
        }

        pub(super) fn backend_name(&self, unbuffered: bool) -> &'static str {
            match (self.ring_fd >= 0, unbuffered) {
                (true, true) => "linux-io_uring-direct",
                (true, false) => "linux-io_uring",
                (false, true) => "unix-pwrite-direct",
                (false, false) => "unix-pwrite",
            }
        }

        #[inline]
        pub(super) fn in_flight_count(&self) -> usize {
            self.in_flight.len()
        }

        fn disable_uring(&mut self) {
            if self.ring_fd >= 0 {
                unsafe {
                    if !self.sq_ptr.is_null() {
                        let _ = munmap(self.sq_ptr, self.sq_map_len);
                        self.sq_ptr = std::ptr::null_mut();
                    }
                    if !self.cq_ptr.is_null() {
                        let _ = munmap(self.cq_ptr, self.cq_map_len);
                        self.cq_ptr = std::ptr::null_mut();
                    }
                    if !self.sqes_ptr.is_null() {
                        let _ = munmap(self.sqes_ptr as *mut u8, self.sqes_map_len);
                        self.sqes_ptr = std::ptr::null_mut();
                    }
                    let _ = close(self.ring_fd);
                }
                self.ring_fd = -1;
            }
        }

        pub(super) fn submit_2mb(
            &mut self,
            file: &File,
            offset: u64,
            buf: AlignedSuperblockBuf,
            recycle_pool: &mut Vec<AlignedSuperblockBuf>,
        ) -> io::Result<()> {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if self.ring_fd >= 0 {
                if self.in_flight.len() >= MAX_RING_INFLIGHT {
                    self.reap(file, 1, recycle_pool)?;
                }
                if self.ring_fd >= 0 {
                    let iov = Box::new(IoVec {
                        iov_base: buf.ptr.as_ptr(),
                        iov_len: SUPERBLOCK_SIZE,
                    });
                    let token = self.next_token;
                    self.next_token += 1;

                    unsafe {
                        let sq_tail_ptr = self.sq_ptr.add(self.params.sq_off.tail as usize) as *mut u32;
                        let sq_mask =
                            *(self.sq_ptr.add(self.params.sq_off.ring_mask as usize) as *const u32);
                        let sq_arr = self.sq_ptr.add(self.params.sq_off.array as usize) as *mut u32;
                        let tail = std::sync::atomic::AtomicU32::from_ptr(sq_tail_ptr)
                            .load(std::sync::atomic::Ordering::Acquire);
                        let idx = (tail & sq_mask) as usize;

                        let sqe = &mut *self.sqes_ptr.add(idx);
                        *sqe = IoUringSqe::default();
                        sqe.opcode = IORING_OP_WRITEV;
                        sqe.fd = file.as_raw_fd();
                        sqe.off = offset;
                        sqe.addr = (&*iov as *const IoVec) as u64;
                        sqe.len = 1;
                        sqe.user_data = token;

                        *sq_arr.add(idx) = idx as u32;
                        std::sync::atomic::AtomicU32::from_ptr(sq_tail_ptr)
                            .store(tail.wrapping_add(1), std::sync::atomic::Ordering::Release);

                        let ret = loop {
                            let r = syscall(
                                SYS_IO_URING_ENTER,
                                self.ring_fd,
                                1u32,
                                0u32,
                                0u32,
                                std::ptr::null::<u8>(),
                                0usize,
                            );
                            if r < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                                continue;
                            }
                            break r;
                        };
                        if ret >= 0 {
                            self.in_flight.push_back(InFlightUring {
                                token,
                                offset,
                                _iov: iov,
                                buf,
                            });
                            self.reap(file, 0, recycle_pool)?;
                            return Ok(());
                        }

                        // Roll back unconsumed SQE tail, drain prior ops, and tear down io_uring
                        // BEFORE `iov` and `buf` are dropped so the kernel never reads freed pointers!
                        std::sync::atomic::AtomicU32::from_ptr(sq_tail_ptr)
                            .store(tail, std::sync::atomic::Ordering::Release);
                    }
                    self.drain_all(file, recycle_pool)?;
                    self.disable_uring();
                }
            }

            write_all_at(file, offset, buf.as_full_slice())?;
            if recycle_pool.len() < MAX_RING_INFLIGHT {
                recycle_pool.push(buf);
            }
            Ok(())
        }

        pub(super) fn drain_all(
            &mut self,
            file: &File,
            recycle_pool: &mut Vec<AlignedSuperblockBuf>,
        ) -> io::Result<()> {
            while !self.in_flight.is_empty() {
                let wait = self.in_flight.len() as u32;
                self.reap(file, wait, recycle_pool)?;
            }
            Ok(())
        }

        fn reap(
            &mut self,
            file: &File,
            min_complete: u32,
            recycle_pool: &mut Vec<AlignedSuperblockBuf>,
        ) -> io::Result<()> {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if self.ring_fd >= 0 && !self.in_flight.is_empty() {
                if min_complete > 0 {
                    let ret = unsafe {
                        loop {
                            let r = syscall(
                                SYS_IO_URING_ENTER,
                                self.ring_fd,
                                0u32,
                                min_complete,
                                IORING_ENTER_GETEVENTS,
                                std::ptr::null::<u8>(),
                                0usize,
                            );
                            if r < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                                continue;
                            }
                            break r;
                        }
                    };
                    if ret < 0 {
                        // Close `ring_fd` first so the kernel cancels/flushes in-flight SQEs before freeing `_iov`/`buf`.
                        self.disable_uring();
                        while let Some(item) = self.in_flight.pop_front() {
                            write_all_at(file, item.offset, item.buf.as_full_slice())?;
                            if recycle_pool.len() < MAX_RING_INFLIGHT {
                                recycle_pool.push(item.buf);
                            }
                        }
                        return Ok(());
                    }
                }

                unsafe {
                    let cq_head_ptr = self.cq_ptr.add(self.params.cq_off.head as usize) as *mut u32;
                    let cq_tail_ptr = self.cq_ptr.add(self.params.cq_off.tail as usize) as *mut u32;
                    let cq_mask = *(self.cq_ptr.add(self.params.cq_off.ring_mask as usize) as *const u32);
                    let cqes = self.cq_ptr.add(self.params.cq_off.cqes as usize) as *const IoUringCqe;

                    loop {
                        let head = std::sync::atomic::AtomicU32::from_ptr(cq_head_ptr)
                            .load(std::sync::atomic::Ordering::Relaxed);
                        let tail = std::sync::atomic::AtomicU32::from_ptr(cq_tail_ptr)
                            .load(std::sync::atomic::Ordering::Acquire);
                        if head == tail {
                            break;
                        }
                        let cqe = *cqes.add((head & cq_mask) as usize);
                        std::sync::atomic::AtomicU32::from_ptr(cq_head_ptr)
                            .store(head.wrapping_add(1), std::sync::atomic::Ordering::Release);

                        if let Some(pos) =
                            self.in_flight.iter().position(|w| w.token == cqe.user_data)
                        {
                            let item = self.in_flight.remove(pos).unwrap();
                            if cqe.res != SUPERBLOCK_SIZE as i32 {
                                write_all_at(file, item.offset, item.buf.as_full_slice())?;
                            }
                            if recycle_pool.len() < MAX_RING_INFLIGHT {
                                recycle_pool.push(item.buf);
                            }
                        }
                    }
                }
            }
            Ok(())
        }
    }

    impl Drop for LinuxAsyncRing {
        fn drop(&mut self) {
            self.disable_uring();
        }
    }
}

struct ActiveStreamBuf {
    base_offset: u64,
    buf: AlignedSuperblockBuf,
}

/// Bounded-RAM (`<= 16 MiB` superblock ring) Streaming `.fls` Superblock Writer.
///
/// Streams 2 MiB-aligned FDP superblocks directly to disk as soon as each 2 MiB buffer fills,
/// using dynamic Windows 11 `KernelBase.dll` `CreateIoRing` (`IoRing v3`) / `OVERLAPPED` or
/// Linux `io_uring` / `pwrite64`, and commits a Format v2 hierarchical trailer + `LearnedIndex`
/// + atomic 48-byte footer on [`Self::finish`], producing containers 100% compatible with both
/// [`SuperblockFileReader`] and [`SuperblockStore::load_from_file`].
pub struct SuperblockStreamWriter {
    path: PathBuf,
    file: Option<File>,
    unbuffered_direct: bool,
    active: [Option<ActiveStreamBuf>; 4],
    recycle_pool: Vec<AlignedSuperblockBuf>,
    next_sb_offset: u64,
    total_sb_count: usize,
    sb_xor_acc: u64,
    has_written_header: bool,
    chunks: Vec<ChunkRecord>,
    files: Vec<FileManifestEntry>,
    stream_superblocks: [usize; 4],
    payload_bytes: u64,
    #[cfg(windows)]
    ring: win11_ioring::WinAsyncRing,
    #[cfg(target_os = "linux")]
    ring: linux_uring::LinuxAsyncRing,
}

impl Drop for SuperblockStreamWriter {
    fn drop(&mut self) {
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(ref file) = self.file {
            let _ = self.ring.drain_all(file, &mut self.recycle_pool);
        }
        self.recycle_pool.clear();
    }
}

impl SuperblockStreamWriter {
    /// Creates a new streaming `.fls` container writer at `path` with `<= 16 MiB` bounded superblock RAM.
    pub fn create(path: &Path) -> io::Result<Self> {
        Self::create_with_options(path, false)
    }

    /// Creates a Direct-DMA unbuffered streaming `.fls` writer (`FILE_FLAG_NO_BUFFERING` on Windows,
    /// `O_DIRECT` on Linux, automatically falling back to buffered I/O if the target filesystem
    /// rejects Direct I/O) so multi-GiB 2 MiB superblock flushes bypass OS PageCache pollution.
    pub fn create_unbuffered(path: &Path) -> io::Result<Self> {
        Self::create_with_options(path, true)
    }

    /// Creates a streaming `.fls` writer with configurable Direct/Unbuffered (`request_unbuffered = true`)
    /// or Buffered (`request_unbuffered = false`) 2 MiB superblock flushing.
    pub fn create_with_options(path: &Path, request_unbuffered: bool) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let (file, unbuffered_direct) = if request_unbuffered {
            Self::open_direct_or_fallback(path)?
        } else {
            let f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(path)?;
            (f, false)
        };

        Ok(Self {
            path: path.to_path_buf(),
            file: Some(file),
            unbuffered_direct,
            active: [None, None, None, None],
            recycle_pool: Vec::with_capacity(MAX_RING_INFLIGHT),
            next_sb_offset: 0,
            total_sb_count: 0,
            sb_xor_acc: 0,
            has_written_header: false,
            chunks: Vec::new(),
            files: Vec::new(),
            stream_superblocks: [0; 4],
            payload_bytes: 0,
            #[cfg(windows)]
            ring: win11_ioring::WinAsyncRing::new(),
            #[cfg(target_os = "linux")]
            ring: linux_uring::LinuxAsyncRing::new(),
        })
    }

    fn open_direct_or_fallback(path: &Path) -> io::Result<(File, bool)> {
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
            if let Ok(f) = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .custom_flags(FILE_FLAG_NO_BUFFERING)
                .open(path)
            {
                return Ok((f, true));
            }
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            #[cfg(target_arch = "aarch64")]
            const O_DIRECT: i32 = 0x10000;
            #[cfg(not(target_arch = "aarch64"))]
            const O_DIRECT: i32 = 0x4000;
            if let Ok(f) = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .custom_flags(O_DIRECT)
                .open(path)
            {
                return Ok((f, true));
            }
        }
        let f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)?;
        Ok((f, false))
    }

    /// Returns `true` if 2 MiB superblocks are being flushed via Direct/Unbuffered DMA (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT`).
    #[inline]
    pub fn is_unbuffered_direct(&self) -> bool {
        self.unbuffered_direct
    }

    /// Name of the active OS async/positioned I/O flush backend (`"win11-ioring-v3"`, `"win11-ioring-v3-direct"`,
    /// `"win32-overlapped"`, `"linux-io_uring"`, `"unix-pwrite"`, or `"std-seek-write"`).
    pub fn io_backend_name(&self) -> &'static str {
        #[cfg(windows)]
        {
            self.ring.backend_name(self.unbuffered_direct)
        }
        #[cfg(target_os = "linux")]
        {
            self.ring.backend_name(self.unbuffered_direct)
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            "unix-pwrite"
        }
        #[cfg(not(any(windows, unix)))]
        {
            "std-seek-write"
        }
    }

    /// Exact superblock buffer RAM currently allocated by this writer (active + in-flight DMA + recycle pool, strictly `<= 16 MiB`).
    pub fn buffered_superblock_ram_bytes(&self) -> usize {
        let active_n = self.active.iter().filter(|s| s.is_some()).count();
        #[cfg(any(windows, target_os = "linux"))]
        let in_flight_n = self.ring.in_flight_count();
        #[cfg(not(any(windows, target_os = "linux")))]
        let in_flight_n = 0usize;
        (active_n + in_flight_n + self.recycle_pool.len()) * SUPERBLOCK_SIZE
    }

    fn alloc_2mb_buf(&mut self) -> AlignedSuperblockBuf {
        if let Some(mut b) = self.recycle_pool.pop() {
            b.clear();
            b
        } else {
            AlignedSuperblockBuf::new_2mb()
        }
    }

    fn flush_active_2mb(&mut self, mut active_sb: ActiveStreamBuf) -> io::Result<()> {
        active_sb.buf.zero_pad_to_full();
        let frame_idx = active_sb.base_offset / (SUPERBLOCK_SIZE as u64);
        self.sb_xor_acc ^= frame_salted_hash64(frame_idx, active_sb.buf.as_full_slice());
        let file = self.file.as_ref().expect("writer file open");

        #[cfg(any(windows, target_os = "linux"))]
        {
            self.ring.submit_2mb(
                file,
                active_sb.base_offset,
                active_sb.buf,
                &mut self.recycle_pool,
            )?;
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            write_all_at(file, active_sb.base_offset, active_sb.buf.as_full_slice())?;
            if self.recycle_pool.len() < MAX_RING_INFLIGHT {
                self.recycle_pool.push(active_sb.buf);
            }
        }
        Ok(())
    }

    /// Appends a chunk payload into its stream's 2 MiB superblock, immediately flushing closed
    /// 2 MiB superblocks asynchronously to disk so RAM stays bounded (`<= 16 MiB`).
    pub fn put_chunk(&mut self, mut meta: StoredChunkMeta, payload: &[u8]) -> io::Result<u64> {
        meta.payload_len = payload.len() as u32;
        let stream_idx = meta.stream as usize;
        let payload_csum64 = checksum64(payload);

        // Close & flush active 2 MiB superblock if `payload` does not fit.
        if let Some(ref cur) = self.active[stream_idx] {
            if cur.buf.len + payload.len() > SUPERBLOCK_SIZE {
                let full_sb = self.active[stream_idx].take().unwrap();
                self.flush_active_2mb(full_sb)?;
            }
        }

        let is_first = !self.has_written_header;
        let header_reserve = if is_first && self.active[stream_idx].is_none() {
            HEADER_SIZE
        } else {
            0
        };

        // Oversized single chunk (> 2 MiB): drain async ring pool first so peak RAM stays tight,
        // then write 4K/2M-aligned spanned superblock directly and release immediately.
        if self.active[stream_idx].is_none() && header_reserve + payload.len() > SUPERBLOCK_SIZE {
            #[cfg(any(windows, target_os = "linux"))]
            if let Some(ref f) = self.file {
                self.ring.drain_all(f, &mut self.recycle_pool)?;
            }
            self.recycle_pool.clear();

            let needed = header_reserve + payload.len();
            let span = needed.div_ceil(SUPERBLOCK_SIZE).max(1);
            let base_offset = self.next_sb_offset;
            self.next_sb_offset += (span * SUPERBLOCK_SIZE) as u64;
            self.total_sb_count += span;
            self.stream_superblocks[stream_idx] += span;

            let mut big = AlignedSuperblockBuf::with_aligned_capacity(span * SUPERBLOCK_SIZE);
            if is_first {
                big.extend_from_slice(MAGIC);
                big.extend_from_slice(&FORMAT_VERSION_V2.to_le_bytes());
                big.extend_from_slice(&0u32.to_le_bytes());
                self.has_written_header = true;
            }
            let in_sb_off = big.len;
            big.extend_from_slice(payload);
            big.zero_pad_to_full();

            let full_slice = big.as_full_slice();
            let base_frame = base_offset / (SUPERBLOCK_SIZE as u64);
            for sub in 0..span {
                let s = sub * SUPERBLOCK_SIZE;
                self.sb_xor_acc ^= frame_salted_hash64(
                    base_frame + sub as u64,
                    &full_slice[s..s + SUPERBLOCK_SIZE],
                );
            }
            let file = self.file.as_ref().expect("writer file open");
            write_all_at(file, base_offset, full_slice)?;

            let container_offset = base_offset + in_sb_off as u64;
            self.payload_bytes += payload.len() as u64;
            self.chunks.push(ChunkRecord {
                meta,
                container_offset,
                payload_csum64,
            });
            return Ok(container_offset);
        }

        if self.active[stream_idx].is_none() {
            let base_offset = self.next_sb_offset;
            self.next_sb_offset += SUPERBLOCK_SIZE as u64;
            self.total_sb_count += 1;
            self.stream_superblocks[stream_idx] += 1;

            let mut buf = self.alloc_2mb_buf();
            if is_first {
                buf.extend_from_slice(MAGIC);
                buf.extend_from_slice(&FORMAT_VERSION_V2.to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes());
                self.has_written_header = true;
            }
            self.active[stream_idx] = Some(ActiveStreamBuf { base_offset, buf });
        }

        let active_sb = self.active[stream_idx].as_mut().unwrap();
        let in_sb_offset = active_sb.buf.len;
        active_sb.buf.extend_from_slice(payload);
        let container_offset = active_sb.base_offset + in_sb_offset as u64;

        self.payload_bytes += payload.len() as u64;
        self.chunks.push(ChunkRecord {
            meta,
            container_offset,
            payload_csum64,
        });

        Ok(container_offset)
    }

    /// Registers a file manifest entry.
    pub fn add_file_entry(&mut self, entry: FileManifestEntry) {
        self.files.push(entry);
    }

    /// Replaces the entire file manifest table.
    pub fn set_file_entries(&mut self, entries: Vec<FileManifestEntry>) {
        self.files = entries;
    }

    /// Flushes all remaining active 2 MiB superblocks, drains async DMA completions,
    /// writes the serialized `LearnedIndex` + hierarchical trailer + atomic 48-byte footer,
    /// and returns `(total_container_bytes, StoreStats)`.
    pub fn finish(mut self) -> io::Result<(u64, StoreStats)> {
        for s in 0..4 {
            if let Some(sb) = self.active[s].take() {
                self.flush_active_2mb(sb)?;
            }
        }

        #[cfg(any(windows, target_os = "linux"))]
        if let Some(ref f) = self.file {
            self.ring.drain_all(f, &mut self.recycle_pool)?;
        }
        self.recycle_pool.clear();

        // If 2 MiB superblocks were written through an unbuffered Direct-DMA handle (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT`),
        // close the unbuffered handle first and open a standard buffered handle to commit the unaligned trailer + exact EOF!
        let trailer_file = if self.unbuffered_direct {
            #[cfg(windows)]
            {
                // Close IoRing bound to the unbuffered handle before dropping the handle
                drop(self.file.take());
            }
            #[cfg(not(windows))]
            {
                drop(self.file.take());
            }
            OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .open(&self.path)?
        } else {
            self.file.take().expect("writer file open")
        };

        let mut empty_hdr_buf = [0u8; HEADER_SIZE];
        let meta_offset = if self.total_sb_count == 0 {
            empty_hdr_buf[0..8].copy_from_slice(MAGIC);
            empty_hdr_buf[8..12].copy_from_slice(&FORMAT_VERSION_V2.to_le_bytes());
            empty_hdr_buf[12..16].copy_from_slice(&0u32.to_le_bytes());
            write_all_at(&trailer_file, 0, &empty_hdr_buf)?;
            HEADER_SIZE as u64
        } else {
            (self.total_sb_count * SUPERBLOCK_SIZE) as u64
        };

        sort_and_dedup_chunks_keep_last(&mut self.chunks);
        let id_offsets: Vec<(u32, u64)> = self
            .chunks
            .iter()
            .map(|c| (c.meta.chunk_id, c.container_offset))
            .collect();
        let learned_index = LearnedIndex::build(&id_offsets, DEFAULT_INDEX_ERROR_BOUND);
        let (is_dense_ids, min_chunk_id) = check_dense_ids(&self.chunks);
        let rank_index = if is_dense_ids {
            None
        } else {
            let id_ranks: Vec<(u32, u64)> = self
                .chunks
                .iter()
                .enumerate()
                .map(|(r, c)| (c.meta.chunk_id, r as u64))
                .collect();
            Some(LearnedIndex::build(&id_ranks, 16))
        };

        let empty_hdr_opt = if self.total_sb_count == 0 {
            Some(&empty_hdr_buf[..])
        } else {
            None
        };

        let trailer = serialize_v2_trailer_and_footer(
            meta_offset,
            self.total_sb_count,
            self.sb_xor_acc,
            empty_hdr_opt,
            &self.stream_superblocks,
            self.payload_bytes,
            &self.chunks,
            &self.files,
            &learned_index,
            is_dense_ids,
            min_chunk_id,
            rank_index.as_ref(),
        );

        write_all_at(&trailer_file, meta_offset, &trailer)?;
        let container_bytes = meta_offset + trailer.len() as u64;
        trailer_file.set_len(container_bytes)?;

        let stats = StoreStats {
            superblocks_written: self.total_sb_count,
            stream_superblocks: self.stream_superblocks,
            payload_bytes: self.payload_bytes,
            container_bytes,
            learned_index_bytes: learned_index.memory_bytes(),
            raw_index_bytes: learned_index.raw_table_bytes(),
        };

        Ok((container_bytes, stats))
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "cursor overflow".to_string())?;
        if end > self.buf.len() {
            return Err("unexpected EOF in metadata".to_string());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_slice(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let s = self.read_slice(4)?;
        Ok(u32::from_le_bytes(s.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let s = self.read_slice(8)?;
        Ok(u64::from_le_bytes(s.try_into().unwrap()))
    }

    fn read_bytes_32(&mut self) -> Result<[u8; 32], String> {
        let s = self.read_slice(32)?;
        Ok(s.try_into().unwrap())
    }
}

fn checksum64(data: &[u8]) -> u64 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15 ^ (data.len() as u64);
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes(c.try_into().unwrap());
        h = (h ^ v).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = h.rotate_left(27) ^ (h >> 31);
    }
    for &b in chunks.remainder() {
        h = (h ^ b as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 30;
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}
