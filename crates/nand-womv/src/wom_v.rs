// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Non-Binary Voltage-Based Write-Once Memory (`WOM-v`) Coding for 16-Level QLC NAND (`0..=15`).
//!
//! Models physical QLC flash cells with 16 discrete voltage states `0..=15`.
//! Programming can ONLY raise cell voltage levels (`new_level >= old_level`);
//! lowering any cell requires erasing the entire block (resetting all cells to `0`).
//!
//! Modes:
//! - [`WomCodingMode::Classic4Coset`]: 4-coset modular coding (`4` cells/byte, `5.0` guaranteed generations).
//! - [`WomCodingMode::SubWordCoset4c1mOob`]: Min-max water-leveled `4c+1m` sub-word coset-leader coding
//!   plus monotonic physical QLC OOB Spare-Redirect slots (`9.0` guaranteed adversarial whole-4KB-page
//!   generations; `11.0–11.5+` random whole-4KB-page generations).
//! - [`WomCodingMode::SubWordCoset8c1mOob`]: Compact `8c+1m` (`4.5` cells/byte) sub-word coset-leader
//!   plus monotonic OOB Spare-Redirect slots (`~9.5–10.2` random whole-4KB-page generations).
//! - [`WomCodingMode::Native16LevelCold`]: Rate-matched `16-level` native QLC (`2` cells/byte, `4.0` b/cell)
//!   for cold append-only streams (`Stream 2–3`).

const EPOCH_CELLS: usize = 4; // Max 4 * 15 = 60 monotonic generations

/// QLC NAND page coding mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WomCodingMode {
    /// Classic 4-coset modular coding (`4` cells/byte, `5.0` guaranteed overwrites).
    Classic4Coset,
    /// `4` data cells + `1` min-max water-leveled coset-leader cell + OOB Spare-Redirect (`9.0–11.38+` gens).
    SubWordCoset4c1mOob,
    /// `8` data cells + `1` min-max water-leveled coset-leader cell (`4.5` cells/byte) + OOB Spare-Redirect.
    SubWordCoset8c1mOob,
    /// Full-density `16-level` native QLC (`2` cells/byte, `4.0` bits/cell) for cold append-only streams.
    Native16LevelCold,
}

#[inline]
fn oob_layout_4c1m(byte_len: usize) -> (usize, usize, usize) {
    // (main_cells, oob_slot_count, cells_per_oob_slot)
    let main_cells = byte_len * 5;
    if byte_len == 0 {
        return (0, 0, 8);
    }
    let slot_cells = if byte_len <= 65536 { 8 } else { 10 };
    let oob_slots = (byte_len / 8).clamp(16, 2048); // 512 slots for 4096 B page
    (main_cells, oob_slots, slot_cells)
}

#[inline]
fn oob_layout_8c1m(byte_len: usize) -> (usize, usize, usize, usize) {
    // (pair_count, has_odd_tail_cells, oob_slot_count, cells_per_oob_slot)
    if byte_len == 0 {
        return (0, 0, 0, 10);
    }
    let pairs = byte_len / 2;
    let tail_cells = if byte_len % 2 == 1 { 5 } else { 0 };
    // Odd tail redirect uses `pair_idx == pairs`, so 16-bit index (`0..=65535`) holds iff `byte_len <= 131_072`.
    let slot_cells = if byte_len <= 131_072 { 10 } else { 12 };
    let oob_slots = (byte_len / 12).clamp(16, 1024); // ~341 slots for 4096 B page
    (pairs, tail_cells, oob_slots, slot_cells)
}

#[inline]
fn total_cells_for_mode(byte_len: usize, mode: WomCodingMode) -> usize {
    if byte_len == 0 {
        return 0;
    }
    match mode {
        WomCodingMode::Classic4Coset => byte_len * 4,
        WomCodingMode::Native16LevelCold => byte_len * 2,
        WomCodingMode::SubWordCoset4c1mOob => {
            let (main, slots, sc) = oob_layout_4c1m(byte_len);
            main + EPOCH_CELLS + slots * sc
        }
        WomCodingMode::SubWordCoset8c1mOob => {
            let (pairs, tail, slots, sc) = oob_layout_8c1m(byte_len);
            pairs * 9 + tail + EPOCH_CELLS + slots * sc
        }
    }
}

#[inline(always)]
fn pack_nibbles_u64(cells: &[u8]) -> u64 {
    let mut v = 0u64;
    for (i, &c) in cells.iter().enumerate() {
        v |= ((c & 0x0F) as u64) << (i * 4);
    }
    v
}

#[inline(always)]
fn unpack_nibbles_u64(mut val: u64, dst: &mut [u8]) {
    for slot in dst.iter_mut() {
        let nib = (val & 0x0F) as u8;
        debug_assert!(nib >= *slot && nib <= 15);
        *slot = nib;
        val >>= 4;
    }
}

/// Find optimal min-max water-leveled coset increment `dm in 0..4` for `4c + 1m`.
/// `c_k' = c_k + ((s_k + m' - c_k) & 3)` so `(c_k' - m') & 3 == s_k`.
#[inline(always)]
fn choose_best_4c1m(old: &[u8; 5], byte: u8) -> Option<[u8; 5]> {
    let s0 = byte & 0x03;
    let s1 = (byte >> 2) & 0x03;
    let s2 = (byte >> 4) & 0x03;
    let s3 = (byte >> 6) & 0x03;
    let old_m = old[4];

    let mut best: Option<([u8; 5], u8, u16)> = None; // (new_cells, peak_v, sum_v)
    for dm in 0..4u8 {
        let nm = old_m + dm;
        if nm > 15 {
            continue;
        }
        let nc0 = old[0] + (s0.wrapping_add(nm).wrapping_sub(old[0]) & 0x03);
        let nc1 = old[1] + (s1.wrapping_add(nm).wrapping_sub(old[1]) & 0x03);
        let nc2 = old[2] + (s2.wrapping_add(nm).wrapping_sub(old[2]) & 0x03);
        let nc3 = old[3] + (s3.wrapping_add(nm).wrapping_sub(old[3]) & 0x03);
        let peak = nc0.max(nc1).max(nc2).max(nc3).max(nm);
        if peak > 15 {
            continue;
        }
        let sum = (nc0 as u16) + (nc1 as u16) + (nc2 as u16) + (nc3 as u16) + (nm as u16);
        let cand = [nc0, nc1, nc2, nc3, nm];
        if best.map_or(true, |(_, bp, bs)| (peak, sum) < (bp, bs)) {
            best = Some((cand, peak, sum));
        }
    }
    best.map(|(c, _, _)| c)
}

#[inline(always)]
fn decode_4c1m(cells: &[u8]) -> u8 {
    let m = cells[4];
    (cells[0].wrapping_sub(m) & 0x03)
        | ((cells[1].wrapping_sub(m) & 0x03) << 2)
        | ((cells[2].wrapping_sub(m) & 0x03) << 4)
        | ((cells[3].wrapping_sub(m) & 0x03) << 6)
}

#[inline(always)]
fn choose_best_8c1m(old: &[u8; 9], b0: u8, b1: u8) -> Option<[u8; 9]> {
    let syms = [
        b0 & 0x03,
        (b0 >> 2) & 0x03,
        (b0 >> 4) & 0x03,
        (b0 >> 6) & 0x03,
        b1 & 0x03,
        (b1 >> 2) & 0x03,
        (b1 >> 4) & 0x03,
        (b1 >> 6) & 0x03,
    ];
    let old_m = old[8];

    let mut best: Option<([u8; 9], u8, u16)> = None;
    for dm in 0..4u8 {
        let nm = old_m + dm;
        if nm > 15 {
            continue;
        }
        let mut cand = [0u8; 9];
        cand[8] = nm;
        let mut peak = nm;
        let mut sum = nm as u16;
        let mut ok = true;
        for k in 0..8 {
            let nc = old[k] + (syms[k].wrapping_add(nm).wrapping_sub(old[k]) & 0x03);
            if nc > 15 {
                ok = false;
                break;
            }
            cand[k] = nc;
            if nc > peak {
                peak = nc;
            }
            sum += nc as u16;
        }
        if ok && best.map_or(true, |(_, bp, bs)| (peak, sum) < (bp, bs)) {
            best = Some((cand, peak, sum));
        }
    }
    best.map(|(c, _, _)| c)
}

#[inline(always)]
fn decode_8c1m(cells: &[u8]) -> (u8, u8) {
    let m = cells[8];
    let b0 = (cells[0].wrapping_sub(m) & 0x03)
        | ((cells[1].wrapping_sub(m) & 0x03) << 2)
        | ((cells[2].wrapping_sub(m) & 0x03) << 4)
        | ((cells[3].wrapping_sub(m) & 0x03) << 6);
    let b1 = (cells[4].wrapping_sub(m) & 0x03)
        | ((cells[5].wrapping_sub(m) & 0x03) << 2)
        | ((cells[6].wrapping_sub(m) & 0x03) << 4)
        | ((cells[7].wrapping_sub(m) & 0x03) << 6);
    (b0, b1)
}

/// Physical QLC NAND page using 16-level WOM-v coset coding or native 16-level QLC coding.
///
/// All data AND any OOB epoch/redirect metadata reside strictly inside `cells` (`0..=15`),
/// obeying monotonic flash physics (`new_v >= old_v`) on every in-place write.
#[derive(Debug, Clone)]
pub struct WomVPage {
    byte_len: usize,
    mode: WomCodingMode,
    /// Physical QLC cell voltage levels (main area + physical OOB spare area), each in `0..=15`.
    cells: Vec<u8>,
    /// Number of successful writes since the last erase.
    write_count: usize,
}

impl WomVPage {
    /// Creates a freshly erased QLC page of `byte_len` logical bytes using classic 4-coset WOM-v (`5.0` guaranteed gens).
    pub fn new(byte_len: usize) -> Self {
        Self::with_mode(byte_len, WomCodingMode::Classic4Coset)
    }

    /// Creates a freshly erased QLC page of `byte_len` logical bytes with the specified [`WomCodingMode`].
    pub fn with_mode(byte_len: usize, mode: WomCodingMode) -> Self {
        Self {
            byte_len,
            mode,
            cells: vec![0u8; total_cells_for_mode(byte_len, mode)],
            write_count: 0,
        }
    }

    /// Creates a `4c+1m` water-leveled sub-word coset + OOB Spare-Redirect QLC WOM-v page (`9.0–11.38+` gens).
    pub fn new_oob_coset_4c1m(byte_len: usize) -> Self {
        Self::with_mode(byte_len, WomCodingMode::SubWordCoset4c1mOob)
    }

    /// Creates a compact `8c+1m` (`4.5` cells/byte) sub-word coset + OOB Spare-Redirect QLC WOM-v page.
    pub fn new_oob_coset_8c1m(byte_len: usize) -> Self {
        Self::with_mode(byte_len, WomCodingMode::SubWordCoset8c1mOob)
    }

    /// Creates a rate-matched `16-level` native QLC (`4.0` bits/cell) page for cold append-only streams.
    pub fn new_native_qlc(byte_len: usize) -> Self {
        Self::with_mode(byte_len, WomCodingMode::Native16LevelCold)
    }

    /// Active QLC coding mode for this page.
    #[inline]
    pub fn mode(&self) -> WomCodingMode {
        self.mode
    }

    /// Reconfigures coding mode on a freshly erased (`write_count == 0`) page, resizing physical cells if needed.
    pub fn set_mode_on_erased(&mut self, mode: WomCodingMode) {
        assert_eq!(self.write_count, 0, "cannot switch QLC coding mode without block erase");
        if self.mode != mode {
            self.mode = mode;
            self.cells.clear();
            self.cells.resize(total_cells_for_mode(self.byte_len, mode), 0);
        } else {
            self.cells.fill(0);
        }
        self.write_count = 0;
    }

    /// Logical capacity of this page in bytes.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Number of writes performed on this page since the last erase.
    pub fn write_count(&self) -> usize {
        self.write_count
    }

    /// Read-only view of ALL underlying physical QLC cell voltage levels (`0..=15`, main + OOB).
    pub fn cells(&self) -> &[u8] {
        &self.cells
    }

    /// Maximum voltage level currently present across all physical cells in this page.
    pub fn max_voltage(&self) -> u8 {
        self.cells.iter().copied().max().unwrap_or(0)
    }

    /// Number of physical OOB Spare-Redirect slots consumed across generations since the last erase.
    pub fn oob_redirects_used(&self) -> usize {
        if self.byte_len == 0 {
            return 0;
        }
        match self.mode {
            WomCodingMode::Classic4Coset | WomCodingMode::Native16LevelCold => 0,
            WomCodingMode::SubWordCoset4c1mOob => {
                let (main, slots, sc) = oob_layout_4c1m(self.byte_len);
                let oob_base = main + EPOCH_CELLS;
                self.find_first_free_oob_slot(oob_base, slots, sc)
            }
            WomCodingMode::SubWordCoset8c1mOob => {
                let (pairs, tail, slots, sc) = oob_layout_8c1m(self.byte_len);
                let oob_base = pairs * 9 + tail + EPOCH_CELLS;
                self.find_first_free_oob_slot(oob_base, slots, sc)
            }
        }
    }

    #[inline]
    fn find_first_free_oob_slot(&self, oob_base: usize, slots: usize, sc: usize) -> usize {
        for s in 0..slots {
            let off = oob_base + s * sc;
            let gen_tag = (self.cells[off] & 0x0F) | ((self.cells[off + 1] & 0x0F) << 4);
            if gen_tag == 0 {
                return s;
            }
        }
        slots
    }

    /// Resets all physical QLC cells (main + OOB) in this page to voltage level `0` (block erase).
    pub fn erase(&mut self) {
        self.cells.fill(0);
        self.write_count = 0;
    }

    /// Attempts to overwrite the page in-place using monotonic voltage increments (`new_v >= old_v`).
    ///
    /// Returns `true` if all cells could be programmed within `0..=15`.
    /// Returns `false` if saturation occurs or if `data.len() != self.byte_len`,
    /// leaving the previous page contents completely intact.
    pub fn write_in_place(&mut self, data: &[u8]) -> bool {
        if data.len() != self.byte_len {
            return false;
        }
        if self.byte_len == 0 {
            self.write_count += 1;
            return true;
        }

        match self.mode {
            WomCodingMode::Classic4Coset => self.write_classic_4coset(data),
            WomCodingMode::Native16LevelCold => self.write_native_16level(data),
            WomCodingMode::SubWordCoset4c1mOob => self.write_4c1m_oob(data),
            WomCodingMode::SubWordCoset8c1mOob => self.write_8c1m_oob(data),
        }
    }

    fn write_classic_4coset(&mut self, data: &[u8]) -> bool {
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

        for (byte_idx, &byte) in data.iter().enumerate() {
            let base = byte_idx * 4;
            for sub in 0..4 {
                let sym = (byte >> (sub * 2)) & 0x03;
                let old_v = self.cells[base + sub];
                let delta = sym.wrapping_sub(old_v) & 0x03;
                self.cells[base + sub] = old_v + delta;
            }
        }

        self.write_count += 1;
        true
    }

    fn write_native_16level(&mut self, data: &[u8]) -> bool {
        for (byte_idx, &byte) in data.iter().enumerate() {
            let c0 = byte & 0x0F;
            let c1 = (byte >> 4) & 0x0F;
            let base = byte_idx * 2;
            if c0 < self.cells[base] || c1 < self.cells[base + 1] {
                return false;
            }
        }

        for (byte_idx, &byte) in data.iter().enumerate() {
            let base = byte_idx * 2;
            self.cells[base] = byte & 0x0F;
            self.cells[base + 1] = (byte >> 4) & 0x0F;
        }

        self.write_count += 1;
        true
    }

    fn write_4c1m_oob(&mut self, data: &[u8]) -> bool {
        let (main_cells, oob_slots, sc) = oob_layout_4c1m(self.byte_len);
        let epoch_off = main_cells;
        let oob_base = epoch_off + EPOCH_CELLS;

        let cur_gen: usize = self.cells[epoch_off..epoch_off + EPOCH_CELLS]
            .iter()
            .map(|&v| v as usize)
            .sum();
        let new_gen = cur_gen + 1;
        if new_gen > EPOCH_CELLS * 15 {
            return false;
        }

        let free_start = self.find_first_free_oob_slot(oob_base, oob_slots, sc);
        let free_avail = oob_slots - free_start;

        // Phase 1: Verify & stage water-leveled decisions without mutating `self.cells`.
        let mut updates: Vec<Option<[u8; 5]>> = Vec::with_capacity(self.byte_len);
        let mut redirects: Vec<(usize, u8)> = Vec::new();

        for (byte_idx, &byte) in data.iter().enumerate() {
            let off = byte_idx * 5;
            let old: [u8; 5] = self.cells[off..off + 5].try_into().unwrap();
            if let Some(next_cells) = choose_best_4c1m(&old, byte) {
                updates.push(Some(next_cells));
            } else {
                // If already decoded to `byte` and no OOB override existed? Even safer: write an OOB redirect
                // unless leaving `old` intact ALREADY decodes to `byte`!
                if decode_4c1m(&old) == byte {
                    updates.push(None);
                } else {
                    if redirects.len() >= free_avail {
                        return false;
                    }
                    updates.push(None);
                    redirects.push((byte_idx, byte));
                }
            }
        }

        // Phase 2: Commit monotonic voltage increments to main cells, epoch counter, and fresh OOB slots.
        for slot in &mut self.cells[epoch_off..epoch_off + EPOCH_CELLS] {
            if *slot < 15 {
                *slot += 1;
                break;
            }
        }

        for (byte_idx, opt_cells) in updates.into_iter().enumerate() {
            if let Some(nc) = opt_cells {
                let off = byte_idx * 5;
                self.cells[off..off + 5].copy_from_slice(&nc);
            }
        }

        for (k, (byte_idx, byte_val)) in redirects.into_iter().enumerate() {
            let slot_idx = free_start + k;
            let off = oob_base + slot_idx * sc;
            let packed: u64 = if sc == 8 {
                (new_gen as u64) | ((byte_idx as u64) << 8) | ((byte_val as u64) << 24)
            } else {
                (new_gen as u64) | ((byte_idx as u64) << 8) | ((byte_val as u64) << 32)
            };
            unpack_nibbles_u64(packed, &mut self.cells[off..off + sc]);
        }

        self.write_count += 1;
        true
    }

    fn write_8c1m_oob(&mut self, data: &[u8]) -> bool {
        let (pairs, tail_cells, oob_slots, sc) = oob_layout_8c1m(self.byte_len);
        let tail_off = pairs * 9;
        let epoch_off = tail_off + tail_cells;
        let oob_base = epoch_off + EPOCH_CELLS;

        let cur_gen: usize = self.cells[epoch_off..epoch_off + EPOCH_CELLS]
            .iter()
            .map(|&v| v as usize)
            .sum();
        let new_gen = cur_gen + 1;
        if new_gen > EPOCH_CELLS * 15 {
            return false;
        }

        let free_start = self.find_first_free_oob_slot(oob_base, oob_slots, sc);
        let free_avail = oob_slots - free_start;

        let mut pair_updates: Vec<Option<[u8; 9]>> = Vec::with_capacity(pairs);
        let mut redirects: Vec<(usize, u8, u8)> = Vec::new();

        for p in 0..pairs {
            let off = p * 9;
            let old: [u8; 9] = self.cells[off..off + 9].try_into().unwrap();
            let b0 = data[p * 2];
            let b1 = data[p * 2 + 1];
            if let Some(nc) = choose_best_8c1m(&old, b0, b1) {
                pair_updates.push(Some(nc));
            } else if decode_8c1m(&old) == (b0, b1) {
                pair_updates.push(None);
            } else {
                if redirects.len() >= free_avail {
                    return false;
                }
                pair_updates.push(None);
                redirects.push((p, b0, b1));
            }
        }

        let mut tail_update: Option<[u8; 5]> = None;
        if tail_cells == 5 {
            let last_b = data[self.byte_len - 1];
            let old_t: [u8; 5] = self.cells[tail_off..tail_off + 5].try_into().unwrap();
            if let Some(nc) = choose_best_4c1m(&old_t, last_b) {
                tail_update = Some(nc);
            } else if decode_4c1m(&old_t) != last_b {
                if redirects.len() >= free_avail {
                    return false;
                }
                redirects.push((pairs, last_b, 0));
            }
        }

        for slot in &mut self.cells[epoch_off..epoch_off + EPOCH_CELLS] {
            if *slot < 15 {
                *slot += 1;
                break;
            }
        }

        for (p, opt_nc) in pair_updates.into_iter().enumerate() {
            if let Some(nc) = opt_nc {
                let off = p * 9;
                self.cells[off..off + 9].copy_from_slice(&nc);
            }
        }
        if let Some(nc) = tail_update {
            self.cells[tail_off..tail_off + 5].copy_from_slice(&nc);
        }

        for (k, (pair_idx, b0, b1)) in redirects.into_iter().enumerate() {
            let slot_idx = free_start + k;
            let off = oob_base + slot_idx * sc;
            let packed: u64 = if sc == 10 {
                (new_gen as u64)
                    | ((pair_idx as u64) << 8)
                    | ((b0 as u64) << 24)
                    | ((b1 as u64) << 32)
            } else {
                (new_gen as u64)
                    | ((pair_idx as u64) << 8)
                    | ((b0 as u64) << 32)
                    | ((b1 as u64) << 40)
            };
            unpack_nibbles_u64(packed, &mut self.cells[off..off + sc]);
        }

        self.write_count += 1;
        true
    }

    /// Reads and decodes the current logical bytes purely from the physical QLC cell voltage levels (`self.cells`).
    pub fn read(&self) -> Vec<u8> {
        if self.byte_len == 0 {
            return Vec::new();
        }
        match self.mode {
            WomCodingMode::Classic4Coset => {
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
            WomCodingMode::Native16LevelCold => {
                let mut out = Vec::with_capacity(self.byte_len);
                for chunk in self.cells.chunks_exact(2) {
                    out.push((chunk[0] & 0x0F) | ((chunk[1] & 0x0F) << 4));
                }
                out
            }
            WomCodingMode::SubWordCoset4c1mOob => {
                let (main_cells, oob_slots, sc) = oob_layout_4c1m(self.byte_len);
                let epoch_off = main_cells;
                let oob_base = epoch_off + EPOCH_CELLS;

                let mut out = Vec::with_capacity(self.byte_len);
                for i in 0..self.byte_len {
                    out.push(decode_4c1m(&self.cells[i * 5..i * 5 + 5]));
                }

                let cur_gen: usize = self.cells[epoch_off..epoch_off + EPOCH_CELLS]
                    .iter()
                    .map(|&v| v as usize)
                    .sum();
                if cur_gen > 0 {
                    for s in 0..oob_slots {
                        let off = oob_base + s * sc;
                        let word = pack_nibbles_u64(&self.cells[off..off + sc]);
                        let slot_gen = (word & 0xFF) as usize;
                        if slot_gen == 0 {
                            break;
                        }
                        if slot_gen == cur_gen {
                            let (idx, val) = if sc == 8 {
                                (((word >> 8) & 0xFFFF) as usize, ((word >> 24) & 0xFF) as u8)
                            } else {
                                (((word >> 8) & 0xFF_FFFF) as usize, ((word >> 32) & 0xFF) as u8)
                            };
                            if idx < out.len() {
                                out[idx] = val;
                            }
                        }
                    }
                }
                out
            }
            WomCodingMode::SubWordCoset8c1mOob => {
                let (pairs, tail_cells, oob_slots, sc) = oob_layout_8c1m(self.byte_len);
                let tail_off = pairs * 9;
                let epoch_off = tail_off + tail_cells;
                let oob_base = epoch_off + EPOCH_CELLS;

                let mut out = Vec::with_capacity(self.byte_len);
                for p in 0..pairs {
                    let (b0, b1) = decode_8c1m(&self.cells[p * 9..p * 9 + 9]);
                    out.push(b0);
                    out.push(b1);
                }
                if tail_cells == 5 {
                    out.push(decode_4c1m(&self.cells[tail_off..tail_off + 5]));
                }

                let cur_gen: usize = self.cells[epoch_off..epoch_off + EPOCH_CELLS]
                    .iter()
                    .map(|&v| v as usize)
                    .sum();
                if cur_gen > 0 {
                    for s in 0..oob_slots {
                        let off = oob_base + s * sc;
                        let word = pack_nibbles_u64(&self.cells[off..off + sc]);
                        let slot_gen = (word & 0xFF) as usize;
                        if slot_gen == 0 {
                            break;
                        }
                        if slot_gen == cur_gen {
                            let (pair_idx, b0, b1) = if sc == 10 {
                                (
                                    ((word >> 8) & 0xFFFF) as usize,
                                    ((word >> 24) & 0xFF) as u8,
                                    ((word >> 32) & 0xFF) as u8,
                                )
                            } else {
                                (
                                    ((word >> 8) & 0xFF_FFFF) as usize,
                                    ((word >> 32) & 0xFF) as u8,
                                    ((word >> 40) & 0xFF) as u8,
                                )
                            };
                            if pair_idx < pairs {
                                out[pair_idx * 2] = b0;
                                out[pair_idx * 2 + 1] = b1;
                            } else if pair_idx == pairs && tail_cells == 5 {
                                out[self.byte_len - 1] = b0;
                            }
                        }
                    }
                }
                out
            }
        }
    }
}
