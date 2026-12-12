// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::collections::HashMap;
use std::io;
use std::path::Path;

use crate::classifier::StreamTemp;
use crate::learned_index::LearnedIndex;

/// 2 MB aligned superblock size for FlashStream FDP stream coalescing.
pub const SUPERBLOCK_SIZE: usize = 2 * 1024 * 1024;

const MAGIC: &[u8; 8] = b"FLSHSTRM";
const FORMAT_VERSION: u32 = 1;
const HEADER_SIZE: usize = 16;
const FOOTER_SIZE: usize = 48;
const DEFAULT_INDEX_ERROR_BOUND: u32 = 64;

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

/// Container and index statistics for `SuperblockStore`.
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
    sb_idx: usize,
    in_sb_offset: usize,
    container_offset: u64,
}

/// 2 MB Aligned Superblock Packer & Zero-Journal Atomic Footer Commit Store.
#[derive(Debug, Clone)]
pub struct SuperblockStore {
    superblocks: Vec<SuperblockBuf>,
    active_sb: [Option<usize>; 4],
    next_sb_offset: u64,
    chunks: Vec<ChunkRecord>,
    chunk_map: HashMap<u32, usize>,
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
            chunk_map: HashMap::new(),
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
                data.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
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

        self.payload_bytes += payload.len() as u64;
        let rec_idx = self.chunks.len();
        self.chunk_map.insert(meta.chunk_id, rec_idx);
        self.chunks.push(ChunkRecord {
            meta,
            sb_idx,
            in_sb_offset,
            container_offset,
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

    /// Finalizes the 2 MB-aligned superblocks, builds the LeaFTL `LearnedIndex`,
    /// serializes metadata, and appends the zero-journal atomic footer.
    pub fn finalize_to_bytes(&mut self) -> Vec<u8> {
        let total_sb_count: usize = self.superblocks.iter().map(|s| s.span_superblocks).sum();
        let sb_region_len = total_sb_count * SUPERBLOCK_SIZE;

        // Build sorted (chunk_id, container_offset) for LearnedIndex
        let mut id_offsets: Vec<(u32, u64)> = self
            .chunks
            .iter()
            .map(|c| (c.meta.chunk_id, c.container_offset))
            .collect();
        id_offsets.sort_unstable_by_key(|&(id, _)| id);
        self.learned_index = LearnedIndex::build(&id_offsets, DEFAULT_INDEX_ERROR_BOUND);

        // Estimate metadata size to avoid reallocations
        let mut out = Vec::with_capacity(sb_region_len + 4096 + self.chunks.len() * 64);

        if self.superblocks.is_empty() {
            // Even an empty store has a valid header
            out.extend_from_slice(MAGIC);
            out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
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

        // Serialize stream_superblocks
        for &cnt in &self.stream_superblocks {
            out.extend_from_slice(&(cnt as u64).to_le_bytes());
        }
        out.extend_from_slice(&self.payload_bytes.to_le_bytes());

        // Serialize chunks
        out.extend_from_slice(&(self.chunks.len() as u32).to_le_bytes());
        for rec in &self.chunks {
            let m = &rec.meta;
            out.extend_from_slice(&m.chunk_id.to_le_bytes());
            out.extend_from_slice(&m.sha256);
            out.push(m.kind_tag);
            out.extend_from_slice(&m.base_id.to_le_bytes());
            out.extend_from_slice(&m.original_len.to_le_bytes());
            out.extend_from_slice(&m.payload_len.to_le_bytes());
            out.push(m.stream as u8);
            out.extend_from_slice(&rec.container_offset.to_le_bytes());
        }

        // Serialize file manifest
        out.extend_from_slice(&(self.files.len() as u32).to_le_bytes());
        for f in &self.files {
            let path_bytes = f.relative_path.as_bytes();
            out.extend_from_slice(&(path_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(path_bytes);
            out.extend_from_slice(&f.size.to_le_bytes());
            out.extend_from_slice(&(f.chunk_ids.len() as u32).to_le_bytes());
            for &cid in &f.chunk_ids {
                out.extend_from_slice(&cid.to_le_bytes());
            }
        }

        let meta_len = (out.len() as u64) - meta_offset;

        // Zero-journal atomic footer (48 bytes)
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(total_sb_count as u32).to_le_bytes());
        out.extend_from_slice(&meta_offset.to_le_bytes());
        out.extend_from_slice(&meta_len.to_le_bytes());

        let csum = checksum64(&out);
        out.extend_from_slice(&csum.to_le_bytes());
        out.extend_from_slice(MAGIC);

        self.container_bytes = out.len() as u64;
        out
    }

    /// Saves the finalized container to `path` and returns total bytes written.
    pub fn save_to_file(&mut self, path: &Path) -> io::Result<u64> {
        let bytes = self.finalize_to_bytes();
        std::fs::write(path, &bytes)?;
        Ok(bytes.len() as u64)
    }

    /// Loads and verifies a `SuperblockStore` from an in-memory container slice.
    pub fn load_from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_SIZE + FOOTER_SIZE {
            return Err("container too small".to_string());
        }

        // Verify header magic & version
        if &bytes[0..8] != MAGIC {
            return Err("invalid header magic".to_string());
        }
        let hdr_ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if hdr_ver != FORMAT_VERSION {
            return Err(format!("unsupported header version: {hdr_ver}"));
        }

        // Verify footer magic & checksum
        let footer_start = bytes.len() - FOOTER_SIZE;
        let footer = &bytes[footer_start..];
        if &footer[0..8] != MAGIC || &footer[40..48] != MAGIC {
            return Err("invalid footer magic".to_string());
        }
        let ftr_ver = u32::from_le_bytes(footer[8..12].try_into().unwrap());
        if ftr_ver != FORMAT_VERSION {
            return Err(format!("unsupported footer version: {ftr_ver}"));
        }
        let sb_count = u32::from_le_bytes(footer[12..16].try_into().unwrap()) as usize;
        let meta_offset = u64::from_le_bytes(footer[16..24].try_into().unwrap()) as usize;
        let meta_len = u64::from_le_bytes(footer[24..32].try_into().unwrap()) as usize;
        let expected_csum = u64::from_le_bytes(footer[32..40].try_into().unwrap());

        let actual_csum = checksum64(&bytes[..bytes.len() - 16]);
        if actual_csum != expected_csum {
            return Err(format!(
                "checksum mismatch: expected {expected_csum:#018x}, got {actual_csum:#018x}"
            ));
        }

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

        let mut cursor = Cursor::new(&bytes[meta_offset..footer_start]);

        let mut stream_superblocks = [0usize; 4];
        for slot in &mut stream_superblocks {
            *slot = cursor.read_u64()? as usize;
        }
        let payload_bytes = cursor.read_u64()?;

        let chunk_count = cursor.read_u32()? as usize;
        let mut chunks = Vec::with_capacity(chunk_count);
        let mut chunk_map = HashMap::with_capacity(chunk_count);
        let mut id_offsets = Vec::with_capacity(chunk_count);

        for idx in 0..chunk_count {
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

            let meta = StoredChunkMeta {
                chunk_id,
                sha256,
                kind_tag,
                base_id,
                original_len,
                payload_len,
                stream,
            };
            chunk_map.insert(chunk_id, idx);
            id_offsets.push((chunk_id, container_offset));
            chunks.push(ChunkRecord {
                meta,
                sb_idx: 0,
                in_sb_offset: container_offset as usize,
                container_offset,
            });
        }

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
            return Err("trailing bytes in metadata section".to_string());
        }

        id_offsets.sort_unstable_by_key(|&(id, _)| id);
        let learned_index = LearnedIndex::build(&id_offsets, DEFAULT_INDEX_ERROR_BOUND);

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
            chunks,
            chunk_map,
            files,
            learned_index,
            stream_superblocks,
            payload_bytes,
            container_bytes: bytes.len() as u64,
        })
    }

    /// Loads and verifies a `SuperblockStore` from a file on disk.
    pub fn load_from_file(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::load_from_bytes(&bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Retrieves a stored chunk's metadata and payload slice by `chunk_id`.
    pub fn get_chunk(&self, chunk_id: u32) -> Option<(&StoredChunkMeta, &[u8])> {
        let &rec_idx = self.chunk_map.get(&chunk_id)?;
        let rec = &self.chunks[rec_idx];
        let len = rec.meta.payload_len as usize;
        let sb = self.superblocks.get(rec.sb_idx)?;
        let slice = sb.data.get(rec.in_sb_offset..rec.in_sb_offset + len)?;
        Some((&rec.meta, slice))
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
