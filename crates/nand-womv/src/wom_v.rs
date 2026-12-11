// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Non-Binary Voltage-Based Write-Once Memory (WOM-v) Coding for 16-Level QLC NAND.
//!
//! Models physical QLC flash cells with 16 discrete voltage states `0..=15`.
//! Programming can ONLY raise cell voltage levels (`new_level >= old_level`);
//! lowering any cell requires erasing the entire block (resetting all cells to `0`).
//!
//! Uses 4-coset modular coding (`symbol = level & 0x03`, 2 bits per QLC cell):
//! To program 2-bit symbol `s in 0..=3` into a cell at `old_v in 0..=15`:
//!   `delta = (s.wrapping_sub(old_v)) & 0x03`  (in `0..=3`)
//!   `new_v = old_v + delta`
//! Because `delta <= 3` and `old_v` starts at `0`, every cell is mathematically
//! guaranteed to support at least 5 consecutive arbitrary 2-bit overwrites
//! (`0 -> <=3 -> <=6 -> <=9 -> <=12 -> <=15`) without any erase, and often more
//! when `s == (old_v & 3)`.

/// Physical QLC NAND page using 16-level WOM-v coset coding (4 cells per byte).
#[derive(Debug, Clone)]
pub struct WomVPage {
    byte_len: usize,
    /// Physical QLC cell voltage levels, each in `0..=15`.
    cells: Vec<u8>,
    /// Number of successful writes since the last erase.
    write_count: usize,
}

impl WomVPage {
    /// Creates a freshly erased QLC page of `byte_len` logical bytes (`4 * byte_len` cells at level 0).
    pub fn new(byte_len: usize) -> Self {
        Self {
            byte_len,
            cells: vec![0u8; byte_len * 4],
            write_count: 0,
        }
    }

    /// Logical capacity of this page in bytes.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Number of writes performed on this page since the last erase.
    pub fn write_count(&self) -> usize {
        self.write_count
    }

    /// Read-only view of the underlying physical QLC cell voltage levels (`0..=15`).
    pub fn cells(&self) -> &[u8] {
        &self.cells
    }

    /// Maximum voltage level currently present across all cells in this page.
    pub fn max_voltage(&self) -> u8 {
        self.cells.iter().copied().max().unwrap_or(0)
    }

    /// Resets all physical QLC cells in this page to voltage level `0` (block erase).
    pub fn erase(&mut self) {
        self.cells.fill(0);
        self.write_count = 0;
    }

    /// Attempts to overwrite the page in-place using monotonic voltage increments (`new_v >= old_v`).
    ///
    /// Returns `true` if all cells could be programmed within `0..=15`.
    /// Returns `false` if any cell would exceed level `15` (saturation) or if `data.len() != self.byte_len`,
    /// leaving the previous page contents completely intact.
    pub fn write_in_place(&mut self, data: &[u8]) -> bool {
        if data.len() != self.byte_len {
            return false;
        }

        // Phase 1: Verify all cells can reach their target 2-bit coset within 0..=15.
        for (byte_idx, &byte) in data.iter().enumerate() {
            let base = byte_idx * 4;
            for sub in 0..4 {
                let sym = (byte >> (sub * 2)) & 0x03;
                let old_v = self.cells[base + sub];
                let delta = sym.wrapping_sub(old_v) & 0x03;
                if old_v + delta > 15 {
                    return false;
                }
            }
        }

        // Phase 2: Commit monotonic voltage increments.
        for (byte_idx, &byte) in data.iter().enumerate() {
            let base = byte_idx * 4;
            for sub in 0..4 {
                let sym = (byte >> (sub * 2)) & 0x03;
                let old_v = self.cells[base + sub];
                let delta = sym.wrapping_sub(old_v) & 0x03;
                let new_v = old_v + delta;
                debug_assert!(new_v >= old_v && new_v <= 15);
                self.cells[base + sub] = new_v;
            }
        }

        self.write_count += 1;
        true
    }

    /// Reads and decodes the current logical bytes from the physical QLC cell voltage levels.
    pub fn read(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len);
        for chunk in self.cells.chunks_exact(4) {
            let b = (chunk[0] & 0x03)
                | ((chunk[1] & 0x03) << 2)
                | ((chunk[2] & 0x03) << 4)
                | ((chunk[3] & 0x03) << 6);
            out.push(b);
        }
        out
    }
}
