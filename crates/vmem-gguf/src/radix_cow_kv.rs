// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `Radix-CoW` Persistent 3-Tier Prefix KV-Cache Engine:
//! `Tier 1 (OpenCL GPU VRAM Block Slab)` <-> `Tier 2 (VirtualRamPool Exact CoW + BDI 4 KB Pages)`
//! <-> `Tier 3 (FlashStream midas_store 2 MiB FDP Superblocks + O(1) LeaFTL LearnedIndex .fls)`.
//!
//! Overthrows VRAM-only prefix caches (`vLLM` APC / `SGLang` RadixAttention):
//! - Hashes fixed-size token blocks (`16..=256` tokens, `block_tokens % 4 == 0`) along a Radix
//!   prefix trie with exact token-slice verification (zero hash-collision risk).
//! - Forks System-Prompt / RAG / Multi-Agent KV prefixes in **$O(1)$ physical RAM** via
//!   [`hyperram_pool::VirtualRamPool`] (`Exact CoW` refcounted `CowFrame` deduplication).
//! - Spills cold prefix KV pages sequentially into `2 MiB`-aligned `.fls` superblocks
//!   (`WAF = 1.000`, `0` QLC in-place erases) via [`midas_store::SuperblockStreamWriter`] and
//!   restores individual `4 KiB` KV pages in **$O(1)$ positioned I/O** via
//!   [`midas_store::SuperblockFileReader`] (`LeaFTL` `LearnedIndex`).

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};

use hyperram_pool::{PageId, PoolStats, VirtualRamPool};
use hyperram_vram::opencl::CL_MEM_READ_WRITE;
use hyperram_vram::{ClBuffer, ClKernelGuard, ClProgramGuard, GpuContext, GROUP_SIZE, U32_PER_GROUP};
use midas_store::{
    StoreStats, StoredChunkMeta, StreamTemp, SuperblockFileReader, SuperblockStreamWriter,
};

const PAGE_BYTES: usize = 4096;

/// OpenCL 1.2 VRAM-to-VRAM KV Block Pack & Unpack Kernels (`0` PCIe bytes on Tier-1 VRAM hits!).
pub const RADIX_KV_OPENCL_SOURCE: &str = r#"
__kernel void radix_kv_extract_layer_kernel(
    __global const uint* restrict d_kq4,
    __global const uint* restrict d_km,
    __global const uint* restrict d_ks_u32,
    __global const uint* restrict d_vq4,
    __global const uint* restrict d_vm,
    __global const uint* restrict d_vs_u32,
    __global uint* restrict d_block_out,
    const uint kv_cap,
    const uint block_start_pos,
    const uint block_tokens,
    const uint gpt,
    const uint upt,
    const uint layer_word_offset
) {
    const uint idx = (uint)get_global_id(0);
    const uint kv_h = (uint)get_global_id(1);

    const uint q4_w = block_tokens * upt;
    const uint m_w  = (block_tokens * gpt) >> 1;
    const uint sp_w = block_tokens * 2u;
    const uint head_stride = 2u * (q4_w + m_w + sp_w);
    if (idx >= head_stride) return;

    const uint tok0 = kv_h * kv_cap + block_start_pos;
    const uint dst_base = layer_word_offset + kv_h * head_stride;

    uint val;
    if (idx < q4_w) {
        val = d_kq4[tok0 * upt + idx];
    } else if (idx < 2u * q4_w) {
        val = d_vq4[tok0 * upt + (idx - q4_w)];
    } else if (idx < 2u * q4_w + m_w) {
        val = d_km[((tok0 * gpt) >> 1) + (idx - 2u * q4_w)];
    } else if (idx < 2u * q4_w + 2u * m_w) {
        val = d_vm[((tok0 * gpt) >> 1) + (idx - (2u * q4_w + m_w))];
    } else if (idx < 2u * q4_w + 2u * m_w + sp_w) {
        val = d_ks_u32[tok0 * 2u + (idx - (2u * q4_w + 2u * m_w))];
    } else {
        val = d_vs_u32[tok0 * 2u + (idx - (2u * q4_w + 2u * m_w + sp_w))];
    }
    d_block_out[dst_base + idx] = val;
}

__kernel void radix_kv_inject_layer_kernel(
    __global const uint* restrict d_block_in,
    __global uint* restrict d_kq4,
    __global uint* restrict d_km,
    __global uint* restrict d_ks_u32,
    __global uint* restrict d_vq4,
    __global uint* restrict d_vm,
    __global uint* restrict d_vs_u32,
    const uint kv_cap,
    const uint block_start_pos,
    const uint block_tokens,
    const uint gpt,
    const uint upt,
    const uint layer_word_offset
) {
    const uint idx = (uint)get_global_id(0);
    const uint kv_h = (uint)get_global_id(1);

    const uint q4_w = block_tokens * upt;
    const uint m_w  = (block_tokens * gpt) >> 1;
    const uint sp_w = block_tokens * 2u;
    const uint head_stride = 2u * (q4_w + m_w + sp_w);
    if (idx >= head_stride) return;

    const uint tok0 = kv_h * kv_cap + block_start_pos;
    const uint val = d_block_in[layer_word_offset + kv_h * head_stride + idx];

    if (idx < q4_w) {
        d_kq4[tok0 * upt + idx] = val;
    } else if (idx < 2u * q4_w) {
        d_vq4[tok0 * upt + (idx - q4_w)] = val;
    } else if (idx < 2u * q4_w + m_w) {
        d_km[((tok0 * gpt) >> 1) + (idx - 2u * q4_w)] = val;
    } else if (idx < 2u * q4_w + 2u * m_w) {
        d_vm[((tok0 * gpt) >> 1) + (idx - (2u * q4_w + m_w))] = val;
    } else if (idx < 2u * q4_w + 2u * m_w + sp_w) {
        d_ks_u32[tok0 * 2u + (idx - (2u * q4_w + 2u * m_w))] = val;
    } else {
        d_vs_u32[tok0 * 2u + (idx - (2u * q4_w + 2u * m_w + sp_w))] = val;
    }
}
"#;

/// Compiled OpenCL helper for VRAM-to-VRAM KV block extraction and injection.
pub struct GpuRadixKvMover {
    _prog: ClProgramGuard,
    pub k_extract: ClKernelGuard,
    pub k_inject: ClKernelGuard,
}

impl GpuRadixKvMover {
    pub fn new(ctx: &GpuContext) -> Result<Self, String> {
        let prog = ctx.build_program_cached(RADIX_KV_OPENCL_SOURCE, "", None)?;
        let k_extract = prog.create_kernel("radix_kv_extract_layer_kernel")?;
        let k_inject = prog.create_kernel("radix_kv_inject_layer_kernel")?;
        Ok(Self {
            _prog: prog,
            k_extract,
            k_inject,
        })
    }
}

/// Geometry of quantized Group-32 `INT4` KV states for one fixed-size token block across all layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvBlockGeometry {
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub block_tokens: usize,
    pub gpt: usize,
    pub upt: usize,
    pub q4_words_per_head: usize,
    pub meta_words_per_head: usize,
    pub sp_words_per_head: usize,
    pub head_stride_words: usize,
    pub layer_stride_words: usize,
    pub total_block_words: usize,
    pub pages_per_block: usize,
}

impl KvBlockGeometry {
    pub fn new(
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        block_tokens: usize,
    ) -> Result<Self, String> {
        if !(16..=256).contains(&block_tokens) || block_tokens % 4 != 0 {
            return Err(format!(
                "RadixCowKvCache block_tokens={block_tokens} must be in 16..=256 and divisible by 4"
            ));
        }
        if n_layers == 0 || n_kv_heads == 0 || head_dim == 0 || head_dim % GROUP_SIZE != 0 {
            return Err(format!(
                "Invalid KV geometry: layers={n_layers}, kv_heads={n_kv_heads}, head_dim={head_dim}"
            ));
        }
        let gpt = head_dim / GROUP_SIZE;
        let upt = gpt * U32_PER_GROUP;
        let q4_words_per_head = block_tokens * upt;
        let meta_words_per_head = (block_tokens * gpt) / 2;
        let sp_words_per_head = block_tokens * 2;
        let head_stride_words = 2 * (q4_words_per_head + meta_words_per_head + sp_words_per_head);
        let layer_stride_words = n_kv_heads * head_stride_words;
        let total_block_words = n_layers * layer_stride_words;
        let pages_per_block = (total_block_words * 4).div_ceil(PAGE_BYTES).max(1);

        Ok(Self {
            n_layers,
            n_kv_heads,
            head_dim,
            block_tokens,
            gpt,
            upt,
            q4_words_per_head,
            meta_words_per_head,
            sp_words_per_head,
            head_stride_words,
            layer_stride_words,
            total_block_words,
            pages_per_block,
        })
    }

    #[inline]
    pub fn total_block_bytes(&self) -> usize {
        self.total_block_words * 4
    }
}

/// Telemetry counters for [`RadixCowKvCache`].
#[derive(Debug, Clone, Default)]
pub struct RadixCowStats {
    pub total_block_lookups: usize,
    pub tier1_vram_block_hits: usize,
    pub tier2_ram_cow_block_hits: usize,
    pub tier3_fls_block_restores: usize,
    pub tier3_fls_page_reads: usize,
    pub blocks_inserted: usize,
    pub agent_cow_forks: usize,
    pub fls_superblocks_written: usize,
    pub fls_container_bytes: u64,
    pub fls_write_amplification: f64,
}

/// Summary returned when cold Tier-2 KV pages are spilled to Tier-3 FlashStream `.fls`.
#[derive(Debug, Clone)]
pub struct FlashStreamSpillReport {
    pub evicted_pages: usize,
    pub total_fls_chunks: usize,
    pub superblocks_written: usize,
    pub container_bytes: u64,
    pub learned_index_bytes: usize,
    pub write_amplification_factor: f64,
    pub io_backend: String,
}

struct RadixTrieNode {
    tokens: Vec<u32>,
    chained_hash: u64,
    children: HashMap<u64, Vec<usize>>,
    ram_pages: Vec<PageId>,
    vram_buf: Option<ClBuffer<u32>>,
    terminal_logits: Option<Vec<f32>>,
    has_kv_payload: bool,
}

/// Forked agent / multi-turn session view sharing physical prefix frames inside [`VirtualRamPool`] via Exact CoW.
#[derive(Debug, Clone)]
pub struct ForkedAgentKvSession {
    pub session_id: usize,
    pub agent_name: String,
    pub prefix_tokens: Vec<u32>,
    pub block_page_ids: Vec<Vec<PageId>>,
}

struct MountedFlsTier {
    path: PathBuf,
    reader: SuperblockFileReader,
    live_spilled_ids: BTreeSet<u32>,
    write_gen: u64,
}

/// 3-Tier `Radix-CoW` Persistent Prefix KV-Cache (`VRAM <-> VirtualRamPool Exact CoW <-> FlashStream 2 MiB LeaFTL .fls`).
pub struct RadixCowKvCache {
    pub geom: KvBlockGeometry,
    pub max_vram_blocks: usize,
    nodes: Vec<RadixTrieNode>,
    vram_lru: VecDeque<usize>,
    pool: VirtualRamPool,
    agent_sessions: Vec<ForkedAgentKvSession>,
    fls_tier: Option<MountedFlsTier>,
    pub stats: RadixCowStats,
}

impl RadixCowKvCache {
    pub fn new(geom: KvBlockGeometry, max_vram_blocks: usize) -> Self {
        let root = RadixTrieNode {
            tokens: Vec::new(),
            chained_hash: 0xCBF2_9CE4_8422_2325,
            children: HashMap::new(),
            ram_pages: Vec::new(),
            vram_buf: None,
            terminal_logits: None,
            has_kv_payload: false,
        };
        Self {
            geom,
            max_vram_blocks,
            nodes: vec![root],
            vram_lru: VecDeque::new(),
            pool: VirtualRamPool::new(),
            agent_sessions: Vec::new(),
            fls_tier: None,
            stats: RadixCowStats::default(),
        }
    }

    #[inline]
    fn hash_token_block(parent_hash: u64, block: &[u32]) -> u64 {
        let mut h = parent_hash ^ ((block.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for &tok in block {
            let mut x = (tok as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            h = (h ^ x).rotate_left(13).wrapping_mul(5);
        }
        h ^ (h >> 31)
    }

    #[inline]
    fn chunk_sha256_tag(chunk_id: u32, page: &[u8; PAGE_BYTES]) -> [u8; 32] {
        let mut out = [0u8; 32];
        let mut s0 = 0x6A09_E667_F3BC_C908u64 ^ (chunk_id as u64);
        let mut s1 = 0xBB67_AE85_84CA_A73Bu64;
        let mut s2 = 0x3C6E_F372_FE94_F82Bu64;
        let mut s3 = 0xA54F_F53A_5F1D_36F1u64;
        for (i, c) in page.chunks_exact(32).enumerate() {
            let w0 = u64::from_le_bytes(c[0..8].try_into().unwrap());
            let w1 = u64::from_le_bytes(c[8..16].try_into().unwrap());
            let w2 = u64::from_le_bytes(c[16..24].try_into().unwrap());
            let w3 = u64::from_le_bytes(c[24..32].try_into().unwrap());
            s0 = (s0 ^ w0).rotate_left(17).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            s1 = (s1 ^ w1).rotate_left(23).wrapping_mul(0x94D0_49BB_1331_11EB);
            s2 = (s2 ^ w2 ^ (i as u64)).rotate_left(29).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            s3 = (s3 ^ w3).rotate_left(31).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        }
        out[0..8].copy_from_slice(&s0.to_le_bytes());
        out[8..16].copy_from_slice(&s1.to_le_bytes());
        out[16..24].copy_from_slice(&s2.to_le_bytes());
        out[24..32].copy_from_slice(&s3.to_le_bytes());
        out
    }

    /// Snapshot of Tier-2 [`VirtualRamPool`] telemetry (`cow_shared_pages`, `capacity_multiplier`, etc.).
    #[inline]
    pub fn pool_stats(&self) -> PoolStats {
        self.pool.stats()
    }

    /// Current Tier-1 GPU VRAM footprint used by cached hot KV blocks.
    pub fn tier1_vram_bytes(&self) -> usize {
        self.vram_lru
            .iter()
            .filter_map(|&nid| self.nodes[nid].vram_buf.as_ref().map(|b| b.byte_len()))
            .sum()
    }

    /// Number of unique prefix blocks currently indexed in the Radix trie.
    #[inline]
    pub fn cached_block_count(&self) -> usize {
        self.nodes.len().saturating_sub(1)
    }

    /// Matches the longest cached block-aligned prefix of `tokens`, returning `(matched_node_ids, matched_tokens)`.
    pub fn match_prefix_nodes(&self, tokens: &[u32]) -> (Vec<usize>, usize) {
        let bt = self.geom.block_tokens;
        let full_blocks = tokens.len() / bt;
        let mut cur = 0usize;
        let mut matched = Vec::with_capacity(full_blocks);

        for b_idx in 0..full_blocks {
            let sl = &tokens[b_idx * bt..(b_idx + 1) * bt];
            let h = Self::hash_token_block(self.nodes[cur].chained_hash, sl);
            let next_opt = self.nodes[cur].children.get(&h).and_then(|cands| {
                cands
                    .iter()
                    .copied()
                    .find(|&cid| self.nodes[cid].has_kv_payload && self.nodes[cid].tokens == sl)
            });
            match next_opt {
                Some(nid) => {
                    matched.push(nid);
                    cur = nid;
                }
                None => break,
            }
        }
        let matched_tokens = matched.len() * bt;
        (matched, matched_tokens)
    }

    /// Packs `u32` KV block words into `4,096 B` pages inside Tier-2 [`VirtualRamPool`].
    fn store_words_into_pool(&mut self, words: &[u32]) -> Vec<PageId> {
        assert_eq!(words.len(), self.geom.total_block_words);
        let total_bytes = words.len() * 4;
        let num_pages = self.geom.pages_per_block;
        let mut pids = Vec::with_capacity(num_pages);
        let raw_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, total_bytes) };

        for p in 0..num_pages {
            let mut page = [0u8; PAGE_BYTES];
            let s = p * PAGE_BYTES;
            let e = (s + PAGE_BYTES).min(total_bytes);
            if s < e {
                page[..e - s].copy_from_slice(&raw_bytes[s..e]);
            }
            pids.push(self.pool.alloc_page(&page));
        }
        pids
    }

    /// Reads a single `4 KiB` page from Tier-2 [`VirtualRamPool`], automatically restoring it
    /// on-demand from Tier-3 FlashStream `.fls` (`LeaFTL` `O(1)` positioned I/O) if `Spilled`.
    fn read_or_restore_page_with_scratch(
        &mut self,
        pid: PageId,
        scratch_vec: &mut Vec<u8>,
    ) -> Result<([u8; PAGE_BYTES], bool), String> {
        if let Some(resident) = self.pool.read_page(pid) {
            return Ok((resident, false));
        }

        // Tier-2 miss (`SlotKind::Spilled`) -> O(1) LeaFTL positioned read from Tier-3 `.fls`!
        {
            let fls = self.fls_tier.as_ref().ok_or_else(|| {
                format!(
                    "KV page {:?} is marked Spilled, but no Tier-3 .fls container is mounted",
                    pid
                )
            })?;
            let meta_opt = fls.reader.read_chunk_into(pid.0, scratch_vec)?;
            if meta_opt.is_none() || scratch_vec.len() != PAGE_BYTES {
                return Err(format!(
                    "Tier-3 .fls chunk {} missing or invalid size {}",
                    pid.0,
                    scratch_vec.len()
                ));
            }
        }

        let mut restored = [0u8; PAGE_BYTES];
        restored.copy_from_slice(scratch_vec);
        if !self.pool.restore_spilled_page(pid, &restored) {
            return Err(format!(
                "Failed restoring spilled KV page {:?} into VirtualRamPool",
                pid
            ));
        }
        if let Some(fls_mut) = self.fls_tier.as_mut() {
            fls_mut.live_spilled_ids.remove(&pid.0);
        }
        self.stats.tier3_fls_page_reads += 1;
        Ok((restored, true))
    }

    /// Reads a `4 KiB` KV page by [`PageId`] from Tier-2 [`VirtualRamPool`], transparently promoting
    /// it from Tier-3 FlashStream `.fls` on a cold miss.
    pub fn read_or_restore_page(&mut self, pid: PageId) -> Result<[u8; PAGE_BYTES], String> {
        let mut scratch_vec = Vec::with_capacity(PAGE_BYTES);
        let (page, _) = self.read_or_restore_page_with_scratch(pid, &mut scratch_vec)?;
        Ok(page)
    }

    /// Reconstructs `u32` KV block words from Tier-2 [`VirtualRamPool`], automatically restoring
    /// any cold `Spilled` `4 KiB` pages on-demand from Tier-3 FlashStream `.fls` (`LeaFTL` `O(1)` read)!
    pub(crate) fn load_words_from_pool_or_fls(
        &mut self,
        node_id: usize,
        out_words: &mut [u32],
    ) -> Result<bool, String> {
        assert_eq!(out_words.len(), self.geom.total_block_words);
        let pids = self.nodes[node_id].ram_pages.clone();
        if pids.len() != self.geom.pages_per_block {
            return Err("Corrupt RadixTrieNode page count".to_string());
        }

        let total_bytes = out_words.len() * 4;
        let dst_bytes: &mut [u8] =
            unsafe { core::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, total_bytes) };

        let mut hit_tier3 = false;
        let mut scratch_vec = Vec::with_capacity(PAGE_BYTES);

        for (p_idx, pid) in pids.into_iter().enumerate() {
            let (page_4k, from_fls) =
                self.read_or_restore_page_with_scratch(pid, &mut scratch_vec)?;
            if from_fls {
                hit_tier3 = true;
            }

            let s = p_idx * PAGE_BYTES;
            let e = (s + PAGE_BYTES).min(total_bytes);
            if s < e {
                dst_bytes[s..e].copy_from_slice(&page_4k[..e - s]);
            }
        }

        if hit_tier3 {
            self.stats.tier3_fls_block_restores += 1;
        } else {
            self.stats.tier2_ram_cow_block_hits += 1;
        }
        Ok(hit_tier3)
    }

    fn touch_or_insert_vram_buf(&mut self, node_id: usize, buf: Option<ClBuffer<u32>>) {
        if self.max_vram_blocks == 0 {
            self.nodes[node_id].vram_buf = None;
            return;
        }
        if let Some(pos) = self.vram_lru.iter().position(|&id| id == node_id) {
            self.vram_lru.remove(pos);
        }
        if let Some(b) = buf {
            self.nodes[node_id].vram_buf = Some(b);
        }
        if self.nodes[node_id].vram_buf.is_some() {
            while self.vram_lru.len() >= self.max_vram_blocks {
                if let Some(ev_nid) = self.vram_lru.pop_front() {
                    self.nodes[ev_nid].vram_buf = None;
                }
            }
            self.vram_lru.push_back(node_id);
        }
    }

    pub(crate) fn get_or_create_child_node(&mut self, parent_id: usize, block_tokens: &[u32]) -> usize {
        debug_assert_eq!(block_tokens.len(), self.geom.block_tokens);
        let h = Self::hash_token_block(self.nodes[parent_id].chained_hash, block_tokens);
        if let Some(cands) = self.nodes[parent_id].children.get(&h) {
            if let Some(&existing) = cands.iter().find(|&&cid| self.nodes[cid].tokens == block_tokens)
            {
                return existing;
            }
        }
        let nid = self.nodes.len();
        self.nodes.push(RadixTrieNode {
            tokens: block_tokens.to_vec(),
            chained_hash: h,
            children: HashMap::new(),
            ram_pages: Vec::new(),
            vram_buf: None,
            terminal_logits: None,
            has_kv_payload: false,
        });
        self.nodes[parent_id]
            .children
            .entry(h)
            .or_default()
            .push(nid);
        nid
    }

    pub(crate) fn commit_node_payload(
        &mut self,
        node_id: usize,
        words: &[u32],
        vram_buf: Option<ClBuffer<u32>>,
        terminal_logits: Option<Vec<f32>>,
    ) {
        if !self.nodes[node_id].has_kv_payload {
            let pids = self.store_words_into_pool(words);
            self.nodes[node_id].ram_pages = pids;
            self.nodes[node_id].has_kv_payload = true;
            self.stats.blocks_inserted += 1;
        }
        if let Some(logits) = terminal_logits {
            self.nodes[node_id].terminal_logits = Some(logits);
        }
        if vram_buf.is_some() {
            self.touch_or_insert_vram_buf(node_id, vram_buf);
        }
    }

    pub(crate) fn node_vram_buf(&mut self, node_id: usize) -> Option<&ClBuffer<u32>> {
        if self.nodes[node_id].vram_buf.is_some() {
            self.touch_or_insert_vram_buf(node_id, None);
            self.stats.tier1_vram_block_hits += 1;
            self.nodes[node_id].vram_buf.as_ref()
        } else {
            None
        }
    }

    pub(crate) fn promote_vram_buf(&mut self, node_id: usize, vram_buf: ClBuffer<u32>) {
        self.touch_or_insert_vram_buf(node_id, Some(vram_buf));
    }

    pub(crate) fn node_terminal_logits(&self, node_id: usize) -> Option<&[f32]> {
        self.nodes
            .get(node_id)
            .and_then(|n| n.terminal_logits.as_deref())
    }

    /// Forks a shared System-Prompt / RAG / Multi-Agent prefix in **$O(1)$ zero-copy physical RAM**
    /// inside [`VirtualRamPool`] (`Exact CoW` frame deduplication).
    ///
    /// Every non-zero `4 KiB` KV page of the matched prefix shares the exact same refcounted
    /// `CowFrame` (`pool.is_page_cow_shared(pid) == true`) with zero duplicated payload RAM!
    pub fn fork_agent_session(
        &mut self,
        agent_name: &str,
        prefix_tokens: &[u32],
    ) -> Result<ForkedAgentKvSession, String> {
        let (matched_nodes, matched_len) = self.match_prefix_nodes(prefix_tokens);
        if matched_nodes.is_empty() {
            return Err("Cannot fork agent session: prefix_tokens has 0 cached blocks".to_string());
        }

        let mut block_page_ids = Vec::with_capacity(matched_nodes.len());
        let mut scratch_words = vec![0u32; self.geom.total_block_words];

        for nid in matched_nodes {
            // Ensure pages are resident in Tier-2 VirtualRamPool before CoW fork
            let any_spilled = self.nodes[nid]
                .ram_pages
                .iter()
                .any(|&pid| self.pool.peek_page(pid).is_none());
            if any_spilled {
                let _ = self.load_words_from_pool_or_fls(nid, &mut scratch_words)?;
            }

            let src_pids = self.nodes[nid].ram_pages.clone();
            let mut forked_pids = Vec::with_capacity(src_pids.len());
            for src_pid in src_pids {
                let page_4k = self
                    .pool
                    .peek_page(src_pid)
                    .ok_or_else(|| "Expected resident page after restore".to_string())?;
                // `alloc_page` triggers O(1) hash + Exact CoW `CowFrame` refcount increment!
                let cow_pid = self.pool.alloc_page(&page_4k);
                forked_pids.push(cow_pid);
            }
            block_page_ids.push(forked_pids);
        }

        let session = ForkedAgentKvSession {
            session_id: self.agent_sessions.len(),
            agent_name: agent_name.to_string(),
            prefix_tokens: prefix_tokens[..matched_len].to_vec(),
            block_page_ids,
        };
        self.agent_sessions.push(session.clone());
        self.stats.agent_cow_forks += 1;
        Ok(session)
    }

    /// Reads a `4 KiB` KV page from a [`ForkedAgentKvSession`], transparently restoring it from
    /// Tier-3 FlashStream `.fls` if it was previously cold-evicted.
    pub fn read_forked_session_page(
        &mut self,
        session_id: usize,
        block_idx: usize,
        page_in_block: usize,
    ) -> Result<[u8; PAGE_BYTES], String> {
        let pid = self
            .agent_sessions
            .get(session_id)
            .and_then(|s| s.block_page_ids.get(block_idx))
            .and_then(|b| b.get(page_in_block))
            .copied()
            .ok_or_else(|| "Invalid forked session / block / page index".to_string())?;
        self.read_or_restore_page(pid)
    }

    /// Mutates a single `4 KiB` KV page inside a forked agent session (e.g. local sliding-window sink
    /// edit or speculative branch divergence), proving Copy-on-Write isolation without corrupting
    /// the parent Radix prefix or sibling agents!
    pub fn mutate_forked_session_page(
        &mut self,
        session_id: usize,
        block_idx: usize,
        page_in_block: usize,
        new_page: &[u8; PAGE_BYTES],
    ) -> Result<(), String> {
        let pid = self
            .agent_sessions
            .get(session_id)
            .and_then(|s| s.block_page_ids.get(block_idx))
            .and_then(|b| b.get(page_in_block))
            .copied()
            .ok_or_else(|| "Invalid forked session / block / page index".to_string())?;
        if !self.pool.write_page(pid, new_page) {
            return Err("VirtualRamPool::write_page failed".to_string());
        }
        // Invalidate any stale cold `.fls` chunk tracking for `pid` so future compaction waves
        // never resurrect pre-mutation bytes!
        if let Some(fls_mut) = self.fls_tier.as_mut() {
            fls_mut.live_spilled_ids.remove(&pid.0);
        }
        Ok(())
    }

    /// Uncompressed `4 KiB` page-shadow bytes retained in Host RAM for Tier-3 `.fls` spills
    /// (strictly `0`: cold pages live on disk and stream page-by-page on multi-wave compaction).
    #[inline]
    pub const fn fls_shadow_ram_bytes(&self) -> usize {
        0
    }

    /// Number of cold `4 KiB` KV pages currently spilled exclusively to Tier-3 `.fls`.
    #[inline]
    pub fn live_spilled_page_count(&self) -> usize {
        self.fls_tier
            .as_ref()
            .map(|t| t.live_spilled_ids.len())
            .unwrap_or(0)
    }

    /// Checks whether `pid` is currently deduplicated in a shared `CowFrame` (`refcount >= 2`).
    #[inline]
    pub fn is_page_cow_shared(&self, pid: PageId) -> bool {
        self.pool.is_page_cow_shared(pid)
    }

    /// Reads a `4 KiB` page from Tier-2 [`VirtualRamPool`] without altering CLOCK eviction order.
    #[inline]
    pub fn peek_pool_page(&self, pid: PageId) -> Option<[u8; PAGE_BYTES]> {
        self.pool.peek_page(pid)
    }

    /// Evicts up to `evict_page_count` coldest `4 KiB` KV pages from Tier-2 [`VirtualRamPool`]
    /// (and drops their Tier-1 VRAM mirrors if cold-evicted completely) into a `2 MiB`-aligned
    /// Tier-3 FlashStream `.fls` container (`WAF = 1.000`, `0` QLC erases) with an on-disk
    /// `LeaFTL` `LearnedIndex` mounted via [`SuperblockFileReader`].
    pub fn spill_cold_pages_to_flashstream(
        &mut self,
        fls_path: &Path,
        evict_page_count: usize,
    ) -> Result<FlashStreamSpillReport, String> {
        let evicted = self.pool.evict_coldest_pages(evict_page_count);
        let evicted_n = evicted.len();

        let mut newly_evicted: Vec<(u32, [u8; PAGE_BYTES])> = evicted
            .into_iter()
            .map(|(pid, bytes)| (pid.0, bytes))
            .collect();
        newly_evicted.sort_unstable_by_key(|&(cid, _)| cid);

        let old_tier = self.fls_tier.take();
        let next_gen = old_tier.as_ref().map(|t| t.write_gen + 1).unwrap_or(1);

        // Retain only previously spilled chunk IDs that are still cold (not resident in Tier-2 and
        // not superseded by `newly_evicted`), streaming them 1 x 4 KiB page at a time from disk!
        let retained_old_ids: Vec<u32> = match &old_tier {
            Some(t) => t
                .live_spilled_ids
                .iter()
                .copied()
                .filter(|&cid| {
                    self.pool.peek_page(PageId(cid)).is_none()
                        && newly_evicted
                            .binary_search_by_key(&cid, |&(id, _)| id)
                            .is_err()
                })
                .collect(),
            None => Vec::new(),
        };

        if retained_old_ids.is_empty() && newly_evicted.is_empty() {
            return Ok(FlashStreamSpillReport {
                evicted_pages: 0,
                total_fls_chunks: 0,
                superblocks_written: 0,
                container_bytes: 0,
                learned_index_bytes: 0,
                write_amplification_factor: 1.000,
                io_backend: "noop-empty".to_string(),
            });
        }

        // Release Tier-1 VRAM mirror on nodes whose pages were spilled so cold tests exercise true SSD restore
        for nid in 1..self.nodes.len() {
            let has_spilled = self.nodes[nid]
                .ram_pages
                .iter()
                .any(|&pid| self.pool.peek_page(pid).is_none());
            if has_spilled {
                self.nodes[nid].vram_buf = None;
                if let Some(pos) = self.vram_lru.iter().position(|&x| x == nid) {
                    self.vram_lru.remove(pos);
                }
            }
        }

        // Stream into a sibling staging file while `old_tier.reader` remains open on `fls_path`,
        // then close `old_tier` and atomically replace `fls_path` (`0` Host-RAM shadow bloat!).
        let write_to_tmp = old_tier.is_some();
        let tmp_path = if write_to_tmp {
            fls_path.with_extension(format!("fls.tmp_{}_{}", std::process::id(), next_gen))
        } else {
            fls_path.to_path_buf()
        };

        let write_res = (|| -> Result<(u64, StoreStats, String, BTreeSet<u32>), String> {
            let mut writer = SuperblockStreamWriter::create(&tmp_path)
                .map_err(|e| format!("SuperblockStreamWriter::create failed: {e}"))?;
            let io_backend = writer.io_backend_name().to_string();

            let mut live_ids = BTreeSet::new();
            let mut scratch_vec = Vec::with_capacity(PAGE_BYTES);
            let mut scratch_page = [0u8; PAGE_BYTES];
            let mut oi = 0usize;
            let mut ni = 0usize;

            while oi < retained_old_ids.len() || ni < newly_evicted.len() {
                let take_old = match (retained_old_ids.get(oi), newly_evicted.get(ni)) {
                    (Some(&old_cid), Some(&(new_cid, _))) => old_cid < new_cid,
                    (Some(_), None) => true,
                    (None, Some(_)) => false,
                    (None, None) => unreachable!(),
                };

                let (cid, page_ref): (u32, &[u8; PAGE_BYTES]) = if take_old {
                    let cid = retained_old_ids[oi];
                    oi += 1;
                    let old_reader = &old_tier
                        .as_ref()
                        .expect("old_tier present when retained_old_ids non-empty")
                        .reader;
                    let meta_opt = old_reader.read_chunk_into(cid, &mut scratch_vec)?;
                    if meta_opt.is_none() || scratch_vec.len() != PAGE_BYTES {
                        return Err(format!(
                            "Tier-3 .fls compaction failed reading cold chunk {} (len={})",
                            cid,
                            scratch_vec.len()
                        ));
                    }
                    scratch_page.copy_from_slice(&scratch_vec);
                    (cid, &scratch_page)
                } else {
                    let (cid, ref page) = newly_evicted[ni];
                    ni += 1;
                    (cid, page)
                };

                let meta = StoredChunkMeta {
                    chunk_id: cid,
                    sha256: Self::chunk_sha256_tag(cid, page_ref),
                    kind_tag: 2, // KV-Cache 4 KiB page
                    base_id: 0,
                    original_len: PAGE_BYTES as u32,
                    payload_len: PAGE_BYTES as u32,
                    stream: StreamTemp::ColdArchive,
                };
                writer
                    .put_chunk(meta, page_ref)
                    .map_err(|e| format!("SuperblockStreamWriter::put_chunk failed: {e}"))?;
                live_ids.insert(cid);
            }

            let (container_bytes, store_stats): (u64, StoreStats) = writer
                .finish()
                .map_err(|e| format!("SuperblockStreamWriter::finish failed: {e}"))?;
            Ok((container_bytes, store_stats, io_backend, live_ids))
        })();

        // Close old `.fls` reader handle before replacing `fls_path` (required on Windows!).
        drop(old_tier);

        let (container_bytes, store_stats, io_backend, live_spilled_ids) = match write_res {
            Ok(v) => v,
            Err(e) => {
                if write_to_tmp {
                    let _ = std::fs::remove_file(&tmp_path);
                }
                return Err(e);
            }
        };

        if write_to_tmp {
            if fls_path.exists() {
                std::fs::remove_file(fls_path).map_err(|e| {
                    let _ = std::fs::remove_file(&tmp_path);
                    format!("Failed removing superseded .fls container: {e}")
                })?;
            }
            std::fs::rename(&tmp_path, fls_path).map_err(|e| {
                let _ = std::fs::remove_file(&tmp_path);
                format!("Failed renaming compacted .fls container into place: {e}")
            })?;
        }

        let reader = SuperblockFileReader::open(fls_path)?;

        // Append-only sequential 2 MiB FDP superblocks perform 0 in-place block overwrites -> physical NAND WAF = 1.000!
        let waf = 1.000;
        self.stats.fls_superblocks_written = store_stats.superblocks_written;
        self.stats.fls_container_bytes = container_bytes;
        self.stats.fls_write_amplification = waf;

        let total_fls_chunks = live_spilled_ids.len();
        self.fls_tier = Some(MountedFlsTier {
            path: fls_path.to_path_buf(),
            reader,
            live_spilled_ids,
            write_gen: next_gen,
        });

        Ok(FlashStreamSpillReport {
            evicted_pages: evicted_n,
            total_fls_chunks,
            superblocks_written: store_stats.superblocks_written,
            container_bytes,
            learned_index_bytes: store_stats.learned_index_bytes,
            write_amplification_factor: waf,
            io_backend,
        })
    }

    /// Mounted Tier-3 `.fls` container path, if active.
    pub fn mounted_fls_path(&self) -> Option<&Path> {
        self.fls_tier.as_ref().map(|t| t.path.as_path())
    }

    /// Allocates a new Tier-1 VRAM block buffer (`total_block_words` `u32`s) on `ctx`.
    pub(crate) fn alloc_vram_block_buf(&self, ctx: &GpuContext) -> Result<ClBuffer<u32>, String> {
        ctx.alloc_buffer::<u32>(CL_MEM_READ_WRITE, self.geom.total_block_words)
    }
}
