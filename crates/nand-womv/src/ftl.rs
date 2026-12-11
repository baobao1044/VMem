// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! QLC NAND + FDP Multi-Stream FTL Emulator with Greedy Garbage Collection and WOM-v.

use std::collections::{HashMap, VecDeque};

use crate::wom_v::WomVPage;

/// Configuration for the QLC NAND + FDP + WOM-v simulator.
#[derive(Debug, Clone)]
pub struct NandConfig {
    pub page_size: usize,
    pub pages_per_block: usize,
    pub total_blocks: usize,
    pub enable_fdp_streams: bool,
    pub enable_wom_v: bool,
}

/// Endurance and write-amplification telemetry reported by [`QlcNandSimulator`].
#[derive(Debug, Clone)]
pub struct EnduranceReport {
    pub host_bytes_written: u64,
    pub nand_bytes_written: u64,
    pub waf: f64,
    pub block_erases: u64,
    pub inplace_wom_rewrites: u64,
    pub gc_pages_copied: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PageState {
    Free,
    Valid {
        lba: usize,
        stream_id: u8,
        logical_len: usize,
    },
    Invalid,
}

#[derive(Debug, Clone)]
struct PhysicalPage {
    state: PageState,
    wom: WomVPage,
}

#[derive(Debug, Clone)]
struct PhysicalBlock {
    pages: Vec<PhysicalPage>,
    valid_count: usize,
    invalid_count: usize,
    next_free_page: usize,
    is_free: bool,
}

impl PhysicalBlock {
    fn new(page_size: usize, pages_per_block: usize) -> Self {
        let pages = (0..pages_per_block)
            .map(|_| PhysicalPage {
                state: PageState::Free,
                wom: WomVPage::new(page_size),
            })
            .collect();
        Self {
            pages,
            valid_count: 0,
            invalid_count: 0,
            next_free_page: 0,
            is_free: true,
        }
    }

    fn erase(&mut self) {
        for p in &mut self.pages {
            p.state = PageState::Free;
            p.wom.erase();
        }
        self.valid_count = 0;
        self.invalid_count = 0;
        self.next_free_page = 0;
        self.is_free = true;
    }
}

/// QLC NAND Flash Translation Layer (FTL) simulator supporting FDP stream isolation,
/// Greedy Garbage Collection, and in-place WOM-v rewrites.
pub struct QlcNandSimulator {
    cfg: NandConfig,
    blocks: Vec<PhysicalBlock>,
    free_blocks: VecDeque<usize>,
    /// Active open block index per effective stream ID.
    open_blocks: HashMap<u8, usize>,
    /// LBA page -> (block_idx, page_idx).
    lba_map: HashMap<usize, (usize, usize)>,
    host_bytes_written: u64,
    nand_bytes_written: u64,
    block_erases: u64,
    inplace_wom_rewrites: u64,
    gc_pages_copied: u64,
}

impl QlcNandSimulator {
    /// Creates a new QLC NAND simulator with all blocks freshly erased.
    pub fn new(cfg: NandConfig) -> Self {
        assert!(cfg.page_size > 0, "page_size must be > 0");
        assert!(cfg.pages_per_block > 0, "pages_per_block must be > 0");
        assert!(cfg.total_blocks >= 2, "total_blocks must be >= 2");

        let blocks = (0..cfg.total_blocks)
            .map(|_| PhysicalBlock::new(cfg.page_size, cfg.pages_per_block))
            .collect();
        let free_blocks = (0..cfg.total_blocks).collect();

        Self {
            cfg,
            blocks,
            free_blocks,
            open_blocks: HashMap::new(),
            lba_map: HashMap::new(),
            host_bytes_written: 0,
            nand_bytes_written: 0,
            block_erases: 0,
            inplace_wom_rewrites: 0,
            gc_pages_copied: 0,
        }
    }

    fn effective_stream(&self, stream_id: u8) -> u8 {
        if self.cfg.enable_fdp_streams {
            stream_id
        } else {
            0
        }
    }

    fn pad_to_page(&self, data: &[u8]) -> (Vec<u8>, usize) {
        let logical_len = data.len().min(self.cfg.page_size);
        let mut buf = vec![0u8; self.cfg.page_size];
        buf[..logical_len].copy_from_slice(&data[..logical_len]);
        (buf, logical_len)
    }

    /// Writes `data` to `lba_page` under `stream_id`.
    pub fn write_stream(&mut self, lba_page: usize, stream_id: u8, data: &[u8]) {
        let (buf, logical_len) = self.pad_to_page(data);
        self.host_bytes_written += logical_len as u64;

        // Try in-place WOM-v rewrite if already mapped and WOM-v is enabled.
        if self.cfg.enable_wom_v {
            if let Some(&(old_blk, old_pg)) = self.lba_map.get(&lba_page) {
                if self.blocks[old_blk].pages[old_pg].wom.write_in_place(&buf) {
                    self.blocks[old_blk].pages[old_pg].state = PageState::Valid {
                        lba: lba_page,
                        stream_id,
                        logical_len,
                    };
                    self.inplace_wom_rewrites += 1;
                    self.nand_bytes_written += self.cfg.page_size as u64;
                    return;
                }
            }
        }

        // Invalidate old physical location if mapped.
        if let Some((old_blk, old_pg)) = self.lba_map.remove(&lba_page) {
            self.invalidate_page(old_blk, old_pg);
        }

        // Allocate a new physical page on the stream's open block (running GC if needed).
        let eff_stream = self.effective_stream(stream_id);
        let (new_blk, new_pg) = self.allocate_page(eff_stream);
        let ok = self.blocks[new_blk].pages[new_pg].wom.write_in_place(&buf);
        debug_assert!(ok, "freshly erased page must accept initial write");
        self.blocks[new_blk].pages[new_pg].state = PageState::Valid {
            lba: lba_page,
            stream_id,
            logical_len,
        };
        self.blocks[new_blk].valid_count += 1;
        self.lba_map.insert(lba_page, (new_blk, new_pg));
        self.nand_bytes_written += self.cfg.page_size as u64;
    }

    /// Trims (unmaps) `lba_page`, marking its physical page invalid for future GC.
    pub fn trim_page(&mut self, lba_page: usize) {
        if let Some((blk, pg)) = self.lba_map.remove(&lba_page) {
            self.invalidate_page(blk, pg);
        }
    }

    /// Reads the current data of `lba_page`, or `None` if unmapped/trimmed.
    pub fn read_page(&self, lba_page: usize) -> Option<Vec<u8>> {
        let &(blk, pg) = self.lba_map.get(&lba_page)?;
        let page = &self.blocks[blk].pages[pg];
        match page.state {
            PageState::Valid { logical_len, .. } => {
                let mut data = page.wom.read();
                data.truncate(logical_len);
                Some(data)
            }
            _ => None,
        }
    }

    /// Returns a snapshot of endurance and write-amplification metrics.
    pub fn report(&self) -> EnduranceReport {
        let waf = if self.host_bytes_written > 0 {
            self.nand_bytes_written as f64 / self.host_bytes_written as f64
        } else {
            0.0
        };
        EnduranceReport {
            host_bytes_written: self.host_bytes_written,
            nand_bytes_written: self.nand_bytes_written,
            waf,
            block_erases: self.block_erases,
            inplace_wom_rewrites: self.inplace_wom_rewrites,
            gc_pages_copied: self.gc_pages_copied,
        }
    }

    fn invalidate_page(&mut self, blk: usize, pg: usize) {
        if matches!(self.blocks[blk].pages[pg].state, PageState::Valid { .. }) {
            self.blocks[blk].pages[pg].state = PageState::Invalid;
            self.blocks[blk].valid_count -= 1;
            self.blocks[blk].invalid_count += 1;
        }
    }

    fn is_open_block(&self, blk: usize) -> bool {
        self.open_blocks.values().any(|&b| b == blk)
    }

    fn allocate_page(&mut self, eff_stream: u8) -> (usize, usize) {
        loop {
            if let Some(&blk) = self.open_blocks.get(&eff_stream) {
                if self.blocks[blk].next_free_page < self.cfg.pages_per_block {
                    let pg = self.blocks[blk].next_free_page;
                    self.blocks[blk].next_free_page += 1;
                    return (blk, pg);
                }
            }

            // Keep >= 1 free block reserved for GC destination after popping 1 for this stream.
            if self.free_blocks.len() >= 2 {
                let new_blk = self.free_blocks.pop_front().unwrap();
                self.blocks[new_blk].is_free = false;
                self.open_blocks.insert(eff_stream, new_blk);
                let pg = self.blocks[new_blk].next_free_page;
                self.blocks[new_blk].next_free_page += 1;
                return (new_blk, pg);
            }

            let prev_erases = self.block_erases;
            self.run_greedy_gc();
            if self.block_erases == prev_erases {
                // No more invalid pages to reclaim; use the last free block if any.
                let new_blk = self
                    .free_blocks
                    .pop_front()
                    .expect("QLC NAND out of physical blocks (capacity exhausted)");
                self.blocks[new_blk].is_free = false;
                self.open_blocks.insert(eff_stream, new_blk);
                let pg = self.blocks[new_blk].next_free_page;
                self.blocks[new_blk].next_free_page += 1;
                return (new_blk, pg);
            }
        }
    }

    /// Allocates a page during GC without triggering recursive GC.
    fn allocate_page_for_gc(&mut self, eff_stream: u8, victim_blk: usize) -> (usize, usize) {
        if let Some(&blk) = self.open_blocks.get(&eff_stream) {
            if blk != victim_blk && self.blocks[blk].next_free_page < self.cfg.pages_per_block {
                let pg = self.blocks[blk].next_free_page;
                self.blocks[blk].next_free_page += 1;
                return (blk, pg);
            }
        }

        let new_blk = self
            .free_blocks
            .pop_front()
            .expect("No reserved free block available during GC");
        self.blocks[new_blk].is_free = false;
        self.open_blocks.insert(eff_stream, new_blk);
        let pg = self.blocks[new_blk].next_free_page;
        self.blocks[new_blk].next_free_page += 1;
        (new_blk, pg)
    }

    fn run_greedy_gc(&mut self) {
        // Prefer closed blocks with invalid pages and minimum valid_count.
        let mut best_victim: Option<(usize, usize)> = None;
        for (idx, blk) in self.blocks.iter().enumerate() {
            if blk.is_free || self.is_open_block(idx) || blk.invalid_count == 0 {
                continue;
            }
            if best_victim.map_or(true, |(_, v)| blk.valid_count < v) {
                best_victim = Some((idx, blk.valid_count));
            }
        }

        // Fallback: if no closed block has invalid pages, inspect open blocks with invalid pages.
        if best_victim.is_none() {
            for (idx, blk) in self.blocks.iter().enumerate() {
                if blk.is_free || blk.invalid_count == 0 {
                    continue;
                }
                if best_victim.map_or(true, |(_, v)| blk.valid_count < v) {
                    best_victim = Some((idx, blk.valid_count));
                }
            }
        }

        let Some((victim_idx, _)) = best_victim else {
            return;
        };

        // Detach victim if it happened to be an open block.
        self.open_blocks.retain(|_, &mut b| b != victim_idx);

        // Migrate all remaining valid pages out of the victim block.
        for pg_idx in 0..self.cfg.pages_per_block {
            let page_state = self.blocks[victim_idx].pages[pg_idx].state;
            if let PageState::Valid {
                lba,
                stream_id,
                logical_len,
            } = page_state
            {
                let data = self.blocks[victim_idx].pages[pg_idx].wom.read();
                let eff_stream = self.effective_stream(stream_id);
                let (dst_blk, dst_pg) = self.allocate_page_for_gc(eff_stream, victim_idx);
                let ok = self.blocks[dst_blk].pages[dst_pg].wom.write_in_place(&data);
                debug_assert!(ok, "freshly allocated GC destination page must succeed");
                self.blocks[dst_blk].pages[dst_pg].state = PageState::Valid {
                    lba,
                    stream_id,
                    logical_len,
                };
                self.blocks[dst_blk].valid_count += 1;
                self.lba_map.insert(lba, (dst_blk, dst_pg));
                self.gc_pages_copied += 1;
                self.nand_bytes_written += self.cfg.page_size as u64;
            }
        }

        self.blocks[victim_idx].erase();
        self.free_blocks.push_back(victim_idx);
        self.block_erases += 1;
    }
}
