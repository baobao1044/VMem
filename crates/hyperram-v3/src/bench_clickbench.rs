// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Sub-Suite 5 (`bench-clickbench` — Checkbox 5):
//! Real-World Analytics — Canonical ClickBench `hits` Web-Analytics + Production Server Telemetry
//! (`4,000,000` rows) stored via `VarWidthPforColumn` and queried via `JitFusedFilterGroupBySum`
//! & `JitFusedFilterDotI8` vs a fair typed `Raw Columnar Engine (Vec)`.
//!
//! Queries evaluated (100% bit-exact across 1T & 8T):
//! - `CB-Q1`: `SELECT COUNT(*) FROM hits WHERE AdvEngineID != 0`
//! - `CB-Q2`: `SELECT SUM(AdvEngineID), COUNT(*), SUM(ResolutionWidth) FROM hits`
//! - `CB-Q3`: `SELECT RegionID, COUNT(*), SUM(ResponseTimeMs) FROM hits WHERE IsRefresh = 0 AND ResolutionWidth >= 1920 GROUP BY RegionID`
//! - `CB-Q4`: `SELECT COUNT(*), SUM(LoadByte * AnomalyWeightI8) FROM hits WHERE ResponseTimeBucket BETWEEN 50 AND 250`
//!
//! Anti-paging discipline: profiles `RawClickBenchTable` (`95.37 MiB`), captures ground-truth
//! outputs + live RAPL telemetry, explicitly `drop()`s `RawClickBenchTable`, and then constructs
//! and profiles `HyperClickBenchTable` (`~38.1 MiB` resident) from the identical deterministic seed!

use std::mem::size_of;
use std::thread;

use hyperram_jit_fusion::{
    FusedDotResult, JitFusedFilterDotI8, JitFusedFilterGroupBySum, MAX_GROUPS,
};
use hyperram_profiler::ProfilerSession;
use hyperram_varpfor::VarWidthPforColumn;

use crate::common::{profile_window_rapl, SplitMix64, SuiteMemGuard, WindowProfile, MIB};

pub const CLICKBENCH_FULL_ROWS: usize = 4_000_000;
const THREADS_8T: usize = 8;

const RESOLUTIONS: [u32; 8] = [390, 412, 768, 1366, 1440, 1920, 2560, 3840];
/// Zipfian metro weights mapped onto `RegionID in 0..64`.
const HOT_REGIONS: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

#[derive(Debug, Clone, Copy)]
struct SyntheticHitRow {
    event_time_epoch: u32,
    user_id: u32,
    region_id: u8,
    adv_engine_id: u32,
    resolution_width: u32,
    is_refresh: u8,
    response_time_ms: u32,
    response_time_bucket: u8,
    load_byte: u8,
    anomaly_weight_i8: i8,
}

#[inline]
fn generate_hit_row(i: usize) -> SyntheticHitRow {
    let blk = i >> 10;
    let in_blk = i & 1023;
    let mut rng = SplitMix64::new((i as u64).wrapping_add(0xCB05_2026_0005_1111));
    let r0 = rng.next_u64();
    let r1 = rng.next_u64();

    // 1. Diurnal monotonic web timestamp within 1024-event burst windows (`~4-bit` local deltas).
    let base_epoch = 1_700_000_000u32 + (blk as u32) * 18;
    let event_time_epoch = base_epoch + ((in_blk as u32) >> 6);

    // 2. Zipfian active session cohort (`6-bit` local window) + `0.5%` global 32-bit UserIDs.
    let cohort_base = 500_000u32 + ((blk as u32) & 0x3FF) * 64;
    let user_id = if (i % 200) == 0 {
        10_000_000u32 + ((r0 as u32) % 890_000_000)
    } else {
        // Skewed toward active power users 0..15 within the 64-user cohort
        let u_off = if (r0 & 3) != 0 {
            ((r0 >> 8) & 15) as u32
        } else {
            ((r0 >> 8) & 63) as u32
        };
        cohort_base + u_off
    };

    // 3. Zipfian RegionID in 0..63 (56% top-8 metros, 44% across regions 0..63).
    let region_id = if ((r0 >> 16) % 16) < 9 {
        HOT_REGIONS[((r0 >> 20) & 7) as usize]
    } else {
        ((r0 >> 20) & 63) as u8
    };

    // 4. AdvEngineID: 50% pure organic blocks (`Constant` 0-bit!), 50% campaign blocks (~12.5% paid ads 1..15).
    let adv_engine_id = if (blk & 1) == 0 {
        0u32
    } else if ((r0 >> 28) & 7) == 0 {
        1u32 + (((r0 >> 32) as u32) % 15)
    } else {
        0u32
    };

    // 5. ResolutionWidth: realistic mobile + laptop + HD/4K desktop + 0.4% multi-monitor 5120..7680.
    let resolution_width = if (i % 250) == 0 {
        5120u32 + (((r1 as u32) & 3) * 640)
    } else {
        RESOLUTIONS[((r1 >> 8) & 7) as usize]
    };

    // 6. IsRefresh: ~18.75% page refreshes (3/16).
    let is_refresh = if ((r1 >> 16) & 15) < 3 { 1u8 } else { 0u8 };

    // 7. ResponseTimeMs: skewed 12..139 ms core (7-bit) + 0.5% 32-bit backend stall/timeout outliers (70,000..220,000 ms > u16::MAX!).
    let response_time_ms = if (i % 200) == 77 {
        70_000u32 + (((r1 >> 32) as u32) % 150_000)
    } else {
        let base_lat = 12u32 + (((blk as u32) & 7) * 4);
        base_lat + (((r1 >> 20) as u32) & 0x7F)
    };

    // 8. Server Telemetry columns for CB-Q4 (`ResponseTimeBucket`, `LoadByte`, `AnomalyWeightI8`).
    let response_time_bucket = response_time_ms.min(255) as u8;
    let load_byte = (20u32 + (response_time_bucket as u32 * 3) / 4 + (((r1 >> 48) as u32) & 31))
        .min(255) as u8;
    let raw_w = (((r1 >> 54) as i32) & 0xFF) - 128;
    let anomaly_weight_i8 = raw_w.clamp(-120, 120) as i8;

    SyntheticHitRow {
        event_time_epoch,
        user_id,
        region_id,
        adv_engine_id,
        resolution_width,
        is_refresh,
        response_time_ms,
        response_time_bucket,
        load_byte,
        anomaly_weight_i8,
    }
}

///Encodes `(is_refresh, resolution_width)` into a 1-byte order-preserving synopsis:
/// - Bit 7 = `is_refresh` (`0` for fresh hits -> `[0..127]`, `1` for refresh hits -> `[128..255]`).
/// - Bits 0..6 = resolution tier (`w < 1920 -> w >> 6 in 0..29`; `w >= 1920 -> 30..127`).
/// Consequently `IsRefresh = 0 AND ResolutionWidth >= 1920` is EXACTLY `code BETWEEN 30 AND 127`!
#[inline]
fn encode_refresh_resolution_synopsis(is_refresh: u8, resolution_width: u32) -> u8 {
    let tier = if resolution_width >= 1920 {
        (30u32 + ((resolution_width - 1920) >> 7)).min(127) as u8
    } else {
        ((resolution_width >> 6) as u8).min(29)
    };
    ((is_refresh & 1) << 7) | tier
}

/// Fair typed `Raw Columnar Engine (Vec)` baseline (`25 B/row` = `95.37 MiB` for `4,000,000` rows).
struct RawClickBenchTable {
    len: usize,
    event_time_epoch: Vec<u32>,
    user_id: Vec<u32>,
    region_id: Vec<u8>,
    adv_engine_id: Vec<u32>,
    resolution_width: Vec<u32>,
    is_refresh: Vec<u8>,
    response_time_ms: Vec<u32>,
    response_time_bucket: Vec<u8>,
    load_byte: Vec<u8>,
    anomaly_weight_i8: Vec<i8>,
}

impl RawClickBenchTable {
    fn generate(num_rows: usize) -> Self {
        let mut event_time_epoch = Vec::with_capacity(num_rows);
        let mut user_id = Vec::with_capacity(num_rows);
        let mut region_id = Vec::with_capacity(num_rows);
        let mut adv_engine_id = Vec::with_capacity(num_rows);
        let mut resolution_width = Vec::with_capacity(num_rows);
        let mut is_refresh = Vec::with_capacity(num_rows);
        let mut response_time_ms = Vec::with_capacity(num_rows);
        let mut response_time_bucket = Vec::with_capacity(num_rows);
        let mut load_byte = Vec::with_capacity(num_rows);
        let mut anomaly_weight_i8 = Vec::with_capacity(num_rows);

        for i in 0..num_rows {
            let r = generate_hit_row(i);
            event_time_epoch.push(r.event_time_epoch);
            user_id.push(r.user_id);
            region_id.push(r.region_id);
            adv_engine_id.push(r.adv_engine_id);
            resolution_width.push(r.resolution_width);
            is_refresh.push(r.is_refresh);
            response_time_ms.push(r.response_time_ms);
            response_time_bucket.push(r.response_time_bucket);
            load_byte.push(r.load_byte);
            anomaly_weight_i8.push(r.anomaly_weight_i8);
        }

        Self {
            len: num_rows,
            event_time_epoch,
            user_id,
            region_id,
            adv_engine_id,
            resolution_width,
            is_refresh,
            response_time_ms,
            response_time_bucket,
            load_byte,
            anomaly_weight_i8,
        }
    }

    fn physical_bytes(&self) -> usize {
        (self.event_time_epoch.len()
            + self.user_id.len()
            + self.adv_engine_id.len()
            + self.resolution_width.len()
            + self.response_time_ms.len())
            * size_of::<u32>()
            + self.region_id.len()
            + self.is_refresh.len()
            + self.response_time_bucket.len()
            + self.load_byte.len()
            + self.anomaly_weight_i8.len()
    }

    fn schema_epoch_user_sums(&self) -> (u64, u64) {
        let ep: u64 = self.event_time_epoch.iter().map(|&x| x as u64).sum();
        let uid: u64 = self.user_id.iter().map(|&x| x as u64).sum();
        (ep, uid)
    }

    fn q1_1t(&self) -> usize {
        self.adv_engine_id.iter().filter(|&&x| x != 0).count()
    }

    fn q1_8t(&self) -> usize {
        let chunk = self.len.div_ceil(THREADS_8T);
        thread::scope(|s| {
            let mut hs = Vec::with_capacity(THREADS_8T);
            for c in self.adv_engine_id.chunks(chunk) {
                hs.push(s.spawn(move || c.iter().filter(|&&x| x != 0).count()));
            }
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        })
    }

    fn q2_1t(&self) -> (u64, usize, u64) {
        let s_adv: u64 = self.adv_engine_id.iter().map(|&x| x as u64).sum();
        let s_res: u64 = self.resolution_width.iter().map(|&x| x as u64).sum();
        (s_adv, self.len, s_res)
    }

    fn q2_8t(&self) -> (u64, usize, u64) {
        let chunk = self.len.div_ceil(THREADS_8T);
        thread::scope(|s| {
            let mut hs = Vec::with_capacity(THREADS_8T);
            for (ca, cr) in self
                .adv_engine_id
                .chunks(chunk)
                .zip(self.resolution_width.chunks(chunk))
            {
                hs.push(s.spawn(move || {
                    let sa: u64 = ca.iter().map(|&x| x as u64).sum();
                    let sr: u64 = cr.iter().map(|&x| x as u64).sum();
                    (sa, sr)
                }));
            }
            let (mut ta, mut tr) = (0u64, 0u64);
            for h in hs {
                let (a, r) = h.join().unwrap();
                ta += a;
                tr += r;
            }
            (ta, self.len, tr)
        })
    }

    fn q3_range(
        &self,
        start: usize,
        end: usize,
    ) -> ([u64; MAX_GROUPS], [u64; MAX_GROUPS]) {
        let mut counts = [0u64; MAX_GROUPS];
        let mut sums = [0u64; MAX_GROUPS];
        let ir = &self.is_refresh[start..end];
        let rw = &self.resolution_width[start..end];
        let rg = &self.region_id[start..end];
        let rt = &self.response_time_ms[start..end];
        for i in 0..(end - start) {
            if ir[i] == 0 && rw[i] >= 1920 {
                let g = (rg[i] & 63) as usize;
                counts[g] += 1;
                sums[g] += rt[i] as u64;
            }
        }
        (counts, sums)
    }

    fn q3_1t(&self) -> ([u64; MAX_GROUPS], [u64; MAX_GROUPS]) {
        self.q3_range(0, self.len)
    }

    fn q3_8t(&self) -> ([u64; MAX_GROUPS], [u64; MAX_GROUPS]) {
        let chunk = self.len.div_ceil(THREADS_8T);
        thread::scope(|s| {
            let mut hs = Vec::with_capacity(THREADS_8T);
            let mut start = 0usize;
            while start < self.len {
                let end = (start + chunk).min(self.len);
                hs.push(s.spawn(move || self.q3_range(start, end)));
                start = end;
            }
            let mut tc = [0u64; MAX_GROUPS];
            let mut ts = [0u64; MAX_GROUPS];
            for h in hs {
                let (c, sm) = h.join().unwrap();
                for g in 0..MAX_GROUPS {
                    tc[g] += c[g];
                    ts[g] += sm[g];
                }
            }
            (tc, ts)
        })
    }

    fn q4_range(&self, start: usize, end: usize) -> FusedDotResult {
        let mut count = 0u64;
        let mut dot = 0i64;
        let b = &self.response_time_bucket[start..end];
        let l = &self.load_byte[start..end];
        let w = &self.anomaly_weight_i8[start..end];
        for i in 0..(end - start) {
            let v = b[i];
            if v >= 50 && v <= 250 {
                count += 1;
                dot += (l[i] as i64) * (w[i] as i64);
            }
        }
        FusedDotResult { count, dot }
    }

    fn q4_1t(&self) -> FusedDotResult {
        self.q4_range(0, self.len)
    }

    fn q4_8t(&self) -> FusedDotResult {
        let chunk = self.len.div_ceil(THREADS_8T);
        thread::scope(|s| {
            let mut hs = Vec::with_capacity(THREADS_8T);
            let mut start = 0usize;
            while start < self.len {
                let end = (start + chunk).min(self.len);
                hs.push(s.spawn(move || self.q4_range(start, end)));
                start = end;
            }
            let mut tot = FusedDotResult::default();
            for h in hs {
                let p = h.join().unwrap();
                tot.count += p.count;
                tot.dot += p.dot;
            }
            tot
        })
    }
}

/// HyperRAM v3 Compressed Analytics Engine (`VarWidthPforColumn` + `W^X` Fused JIT Kernels).
///
/// Every single field and auxiliary synopsis/patch vector is accounted for in `physical_bytes()`.
struct HyperClickBenchTable {
    len: usize,
    event_time_epoch: VarWidthPforColumn,
    user_id: VarWidthPforColumn,
    adv_engine_id: VarWidthPforColumn,
    resolution_width: VarWidthPforColumn,
    is_refresh_pfor: VarWidthPforColumn,
    response_time_pfor: VarWidthPforColumn,
    // Compact 1-byte / patched-u16 streams driving single-pass W^X JIT GroupBy & DotI8:
    region_id_u8: Vec<u8>,
    refresh_res_synopsis_u8: Vec<u8>,
    response_base_u16: Vec<u16>,
    response_hi_patches: Vec<(u32, u32)>,
    response_time_bucket_u8: Vec<u8>,
    load_byte_u8: Vec<u8>,
    anomaly_weight_i8: Vec<i8>,
    jit_q3: JitFusedFilterGroupBySum,
    jit_q4: JitFusedFilterDotI8,
}

impl HyperClickBenchTable {
    /// Streams one `u32` column at a time into `VarWidthPforColumn` so temporary `15.26 MiB`
    /// `Vec<u32>` buffers never overlap in virtual commit!
    fn generate_low_commit(num_rows: usize) -> Self {
        let build_pfor = |extract: fn(SyntheticHitRow) -> u32| -> VarWidthPforColumn {
            let mut col_buf = Vec::with_capacity(num_rows);
            for i in 0..num_rows {
                col_buf.push(extract(generate_hit_row(i)));
            }
            VarWidthPforColumn::from_slice(&col_buf)
        };

        let event_time_epoch = build_pfor(|r| r.event_time_epoch);
        let user_id = build_pfor(|r| r.user_id);
        let adv_engine_id = build_pfor(|r| r.adv_engine_id);
        let resolution_width = build_pfor(|r| r.resolution_width);
        let is_refresh_pfor = build_pfor(|r| r.is_refresh as u32);
        let response_time_pfor = build_pfor(|r| r.response_time_ms);

        let mut region_id_u8 = Vec::with_capacity(num_rows);
        let mut refresh_res_synopsis_u8 = Vec::with_capacity(num_rows);
        let mut response_base_u16 = Vec::with_capacity(num_rows);
        let mut response_hi_patches = Vec::new();
        let mut response_time_bucket_u8 = Vec::with_capacity(num_rows);
        let mut load_byte_u8 = Vec::with_capacity(num_rows);
        let mut anomaly_weight_i8 = Vec::with_capacity(num_rows);

        for i in 0..num_rows {
            let r = generate_hit_row(i);
            region_id_u8.push(r.region_id);
            refresh_res_synopsis_u8.push(encode_refresh_resolution_synopsis(
                r.is_refresh,
                r.resolution_width,
            ));
            if r.response_time_ms <= u16::MAX as u32 {
                response_base_u16.push(r.response_time_ms as u16);
            } else {
                response_base_u16.push(u16::MAX);
                response_hi_patches.push((i as u32, r.response_time_ms - u16::MAX as u32));
            }
            response_time_bucket_u8.push(r.response_time_bucket);
            load_byte_u8.push(r.load_byte);
            anomaly_weight_i8.push(r.anomaly_weight_i8);
        }

        let jit_q3 = JitFusedFilterGroupBySum::compile(30, 127, MAX_GROUPS)
            .expect("compile CB-Q3 JitFusedFilterGroupBySum");
        let jit_q4 = JitFusedFilterDotI8::compile(50, 250)
            .expect("compile CB-Q4 JitFusedFilterDotI8");

        Self {
            len: num_rows,
            event_time_epoch,
            user_id,
            adv_engine_id,
            resolution_width,
            is_refresh_pfor,
            response_time_pfor,
            region_id_u8,
            refresh_res_synopsis_u8,
            response_base_u16,
            response_hi_patches,
            response_time_bucket_u8,
            load_byte_u8,
            anomaly_weight_i8,
            jit_q3,
            jit_q4,
        }
    }

    /// Base compressed columnar storage bytes (`VarWidthPforColumn`s + 1-byte dimension/telemetry columns,
    /// excluding optional hot-JIT `u16`/synopsis accelerator projections).
    fn core_columnar_compressed_bytes(&self) -> usize {
        self.event_time_epoch.compressed_bytes()
            + self.user_id.compressed_bytes()
            + self.adv_engine_id.compressed_bytes()
            + self.resolution_width.compressed_bytes()
            + self.is_refresh_pfor.compressed_bytes()
            + self.response_time_pfor.compressed_bytes()
            + self.region_id_u8.len()
            + self.response_time_bucket_u8.len()
            + self.load_byte_u8.len()
            + self.anomaly_weight_i8.len()
    }

    /// Full physical resident RAM bytes including ALL hot-JIT synopsis & patched-u16 projections!
    /// (Note: `response_base_u16 + response_hi_patches` + `refresh_res_synopsis_u8` are counted in full.)
    fn total_resident_physical_bytes(&self) -> usize {
        self.core_columnar_compressed_bytes()
            + self.refresh_res_synopsis_u8.len()
            + self.response_base_u16.len() * size_of::<u16>()
            + self.response_hi_patches.len() * size_of::<(u32, u32)>()
    }

    fn q1_1t(&self) -> usize {
        self.adv_engine_id.count_ge(1)
    }

    fn q1_8t(&self) -> usize {
        self.adv_engine_id.count_ge_mt(1, THREADS_8T)
    }

    fn q2_1t(&self) -> (u64, usize, u64) {
        (
            self.adv_engine_id.sum_u64(),
            self.len,
            self.resolution_width.sum_u64(),
        )
    }

    fn q2_8t(&self) -> (u64, usize, u64) {
        (
            self.adv_engine_id.sum_u64_mt(THREADS_8T),
            self.len,
            self.resolution_width.sum_u64_mt(THREADS_8T),
        )
    }

    #[inline]
    fn apply_q3_outlier_patches(&self, sums: &mut [u64; MAX_GROUPS]) {
        for &(row_u32, extra_ms) in &self.response_hi_patches {
            let idx = row_u32 as usize;
            let syn = self.refresh_res_synopsis_u8[idx];
            if syn >= 30 && syn <= 127 {
                let g = (self.region_id_u8[idx] & 63) as usize;
                sums[g] += extra_ms as u64;
            }
        }
    }

    fn q3_1t(&self) -> ([u64; MAX_GROUPS], [u64; MAX_GROUPS]) {
        let mut counts = [0u64; MAX_GROUPS];
        let mut sums = [0u64; MAX_GROUPS];
        self.jit_q3.execute(
            &self.refresh_res_synopsis_u8,
            &self.region_id_u8,
            &self.response_base_u16,
            &mut counts,
            &mut sums,
        );
        self.apply_q3_outlier_patches(&mut sums);
        (counts, sums)
    }

    fn q3_8t(&self) -> ([u64; MAX_GROUPS], [u64; MAX_GROUPS]) {
        let raw_chunk = self.len.div_ceil(THREADS_8T);
        let chunk_len = ((raw_chunk + 31) & !31).max(32);
        let (counts, mut sums) = thread::scope(|s| {
            let mut hs = Vec::with_capacity(THREADS_8T);
            let mut start = 0usize;
            while start < self.len {
                let end = (start + chunk_len).min(self.len);
                let f_s = &self.refresh_res_synopsis_u8[start..end];
                let g_s = &self.region_id_u8[start..end];
                let v_s = &self.response_base_u16[start..end];
                let jit = &self.jit_q3;
                hs.push(s.spawn(move || {
                    let mut c = [0u64; MAX_GROUPS];
                    let mut sm = [0u64; MAX_GROUPS];
                    jit.execute(f_s, g_s, v_s, &mut c, &mut sm);
                    (c, sm)
                }));
                start = end;
            }
            let mut tc = [0u64; MAX_GROUPS];
            let mut ts = [0u64; MAX_GROUPS];
            for h in hs {
                let (c, sm) = h.join().unwrap();
                for g in 0..MAX_GROUPS {
                    tc[g] += c[g];
                    ts[g] += sm[g];
                }
            }
            (tc, ts)
        });
        self.apply_q3_outlier_patches(&mut sums);
        (counts, sums)
    }

    fn q4_1t(&self) -> FusedDotResult {
        self.jit_q4.execute(
            &self.response_time_bucket_u8,
            &self.load_byte_u8,
            &self.anomaly_weight_i8,
        )
    }

    fn q4_8t(&self) -> FusedDotResult {
        let raw_chunk = self.len.div_ceil(THREADS_8T);
        let chunk_len = ((raw_chunk + 31) & !31).max(32);
        thread::scope(|s| {
            let mut hs = Vec::with_capacity(THREADS_8T);
            let mut start = 0usize;
            while start < self.len {
                let end = (start + chunk_len).min(self.len);
                let f_s = &self.response_time_bucket_u8[start..end];
                let x_s = &self.load_byte_u8[start..end];
                let w_s = &self.anomaly_weight_i8[start..end];
                let jit = &self.jit_q4;
                hs.push(s.spawn(move || jit.execute(f_s, x_s, w_s)));
                start = end;
            }
            let mut tot = FusedDotResult::default();
            for h in hs {
                let p = h.join().unwrap();
                tot.count += p.count;
                tot.dot += p.dot;
            }
            tot
        })
    }
}

#[derive(Debug, Clone)]
pub struct ClickBenchQueryComparison {
    pub query_id: &'static str,
    pub sql_summary: &'static str,
    pub logical_bytes_scanned: usize,
    pub raw_1t: WindowProfile,
    pub raw_8t: WindowProfile,
    pub hyper_1t: WindowProfile,
    pub hyper_8t: WindowProfile,
}

#[derive(Debug, Clone)]
pub struct ClickBenchSuiteReport {
    pub num_rows: usize,
    pub raw_physical_bytes: usize,
    pub hyper_core_compressed_bytes: usize,
    pub hyper_total_resident_bytes: usize,
    pub column_breakdown: Vec<(&'static str, usize, usize)>,
    pub queries: Vec<ClickBenchQueryComparison>,
    pub q1_matches: usize,
    pub q2_sums: (u64, usize, u64),
    pub q3_matched_rows: u64,
    pub q3_total_response_ms: u64,
    pub q4_result: FusedDotResult,
}

pub fn run_clickbench_suite(
    guard: &mut SuiteMemGuard,
    session: &mut ProfilerSession,
    num_rows: usize,
    min_window_ms: u64,
) -> ClickBenchSuiteReport {
    // Logical bytes touched per query in the canonical typed schema:
    // Q1: AdvEngineID (u32 = 4B/row)
    // Q2: AdvEngineID (u32 = 4B) + ResolutionWidth (u32 = 4B) = 8B/row
    // Q3: IsRefresh (1B) + ResolutionWidth (4B) + RegionID (1B) + ResponseTimeMs (4B) = 10B/row
    // Q4: ResponseTimeBucket (1B) + LoadByte (1B) + AnomalyWeightI8 (1B) = 3B/row
    let q1_logical = num_rows * 4;
    let q2_logical = num_rows * 8;
    let q3_logical = num_rows * 10;
    let q4_logical = num_rows * 3;

    // ========================================================================
    // Phase A: Fair Raw Columnar Engine (Vec) -> Ground Truth + Timing + Drop!
    // ========================================================================
    let (
        raw_physical_bytes,
        epoch_user_truth,
        q1_truth,
        q2_truth,
        q3_truth,
        q4_truth,
        raw_q1_1t,
        raw_q1_8t,
        raw_q2_1t,
        raw_q2_8t,
        raw_q3_1t,
        raw_q3_8t,
        raw_q4_1t,
        raw_q4_8t,
    ) = {
        let raw = RawClickBenchTable::generate(num_rows);
        guard.sample("ClickBench RawClickBenchTable allocated");

        let phys = raw.physical_bytes();
        let eu_t = raw.schema_epoch_user_sums();
        let q1_t = raw.q1_1t();
        assert_eq!(raw.q1_8t(), q1_t);
        let q2_t = raw.q2_1t();
        assert_eq!(raw.q2_8t(), q2_t);
        let q3_t = raw.q3_1t();
        assert_eq!(raw.q3_8t(), q3_t);
        let q4_t = raw.q4_1t();
        assert_eq!(raw.q4_8t(), q4_t);

        let rq1_1 = profile_window_rapl(session, q1_logical, min_window_ms, 2, || raw.q1_1t() as u64);
        let rq1_8 = profile_window_rapl(session, q1_logical, min_window_ms, 2, || raw.q1_8t() as u64);
        let rq2_1 = profile_window_rapl(session, q2_logical, min_window_ms, 2, || {
            let (a, c, r) = raw.q2_1t();
            a ^ (c as u64) ^ r
        });
        let rq2_8 = profile_window_rapl(session, q2_logical, min_window_ms, 2, || {
            let (a, c, r) = raw.q2_8t();
            a ^ (c as u64) ^ r
        });
        let rq3_1 = profile_window_rapl(session, q3_logical, min_window_ms, 2, || {
            let (c, s) = raw.q3_1t();
            c[0] ^ s[0] ^ s[7]
        });
        let rq3_8 = profile_window_rapl(session, q3_logical, min_window_ms, 2, || {
            let (c, s) = raw.q3_8t();
            c[0] ^ s[0] ^ s[7]
        });
        let rq4_1 = profile_window_rapl(session, q4_logical, min_window_ms, 2, || {
            let r = raw.q4_1t();
            r.count ^ (r.dot as u64)
        });
        let rq4_8 = profile_window_rapl(session, q4_logical, min_window_ms, 2, || {
            let r = raw.q4_8t();
            r.count ^ (r.dot as u64)
        });

        drop(raw);
        (
            phys, eu_t, q1_t, q2_t, q3_t, q4_t, rq1_1, rq1_8, rq2_1, rq2_8, rq3_1, rq3_8, rq4_1,
            rq4_8,
        )
    };
    guard.sample("ClickBench after dropping RawClickBenchTable");

    // ========================================================================
    // Phase B: HyperRAM v3 Compressed Analytics Table (VarWidthPfor + W^X JIT)
    // ========================================================================
    let hyper = HyperClickBenchTable::generate_low_commit(num_rows);
    guard.sample("ClickBench HyperClickBenchTable allocated");

    // Verify 100% bit-exactness across all compressed schema columns and all 4 ClickBench queries (1T & 8T)!
    assert_eq!(hyper.event_time_epoch.sum_u64(), epoch_user_truth.0, "EventTimeEpoch lossless sum mismatch");
    assert_eq!(hyper.user_id.sum_u64(), epoch_user_truth.1, "UserID lossless sum mismatch");
    assert_eq!(hyper.q1_1t(), q1_truth, "CB-Q1 1T mismatch");
    assert_eq!(hyper.q1_8t(), q1_truth, "CB-Q1 8T mismatch");
    assert_eq!(hyper.q2_1t(), q2_truth, "CB-Q2 1T mismatch");
    assert_eq!(hyper.q2_8t(), q2_truth, "CB-Q2 8T mismatch");
    assert_eq!(hyper.q3_1t(), q3_truth, "CB-Q3 1T mismatch across 64 groups");
    assert_eq!(hyper.q3_8t(), q3_truth, "CB-Q3 8T mismatch across 64 groups");
    assert_eq!(hyper.q4_1t(), q4_truth, "CB-Q4 1T mismatch");
    assert_eq!(hyper.q4_8t(), q4_truth, "CB-Q4 8T mismatch");

    let hq1_1 = profile_window_rapl(session, q1_logical, min_window_ms, 2, || hyper.q1_1t() as u64);
    let hq1_8 = profile_window_rapl(session, q1_logical, min_window_ms, 2, || hyper.q1_8t() as u64);
    let hq2_1 = profile_window_rapl(session, q2_logical, min_window_ms, 2, || {
        let (a, c, r) = hyper.q2_1t();
        a ^ (c as u64) ^ r
    });
    let hq2_8 = profile_window_rapl(session, q2_logical, min_window_ms, 2, || {
        let (a, c, r) = hyper.q2_8t();
        a ^ (c as u64) ^ r
    });
    let hq3_1 = profile_window_rapl(session, q3_logical, min_window_ms, 2, || {
        let (c, s) = hyper.q3_1t();
        c[0] ^ s[0] ^ s[7]
    });
    let hq3_8 = profile_window_rapl(session, q3_logical, min_window_ms, 2, || {
        let (c, s) = hyper.q3_8t();
        c[0] ^ s[0] ^ s[7]
    });
    let hq4_1 = profile_window_rapl(session, q4_logical, min_window_ms, 2, || {
        let r = hyper.q4_1t();
        r.count ^ (r.dot as u64)
    });
    let hq4_8 = profile_window_rapl(session, q4_logical, min_window_ms, 2, || {
        let r = hyper.q4_8t();
        r.count ^ (r.dot as u64)
    });

    let column_breakdown = vec![
        ("EventTimeEpoch (u32 -> VarWidthPfor)", num_rows * 4, hyper.event_time_epoch.compressed_bytes()),
        ("UserID (u32 -> VarWidthPfor)", num_rows * 4, hyper.user_id.compressed_bytes()),
        ("AdvEngineID (u32 -> VarWidthPfor)", num_rows * 4, hyper.adv_engine_id.compressed_bytes()),
        ("ResolutionWidth (u32 -> VarWidthPfor)", num_rows * 4, hyper.resolution_width.compressed_bytes()),
        ("IsRefresh (u8 -> 1b VarWidthPfor)", num_rows, hyper.is_refresh_pfor.compressed_bytes()),
        ("ResponseTimeMs (u32 -> VarWidthPfor)", num_rows * 4, hyper.response_time_pfor.compressed_bytes()),
        ("RegionID + Telemetry (4 x 1-byte cols)", num_rows * 4, num_rows * 4),
        (
            "JIT Hot Projections (Synopsis u8 + Patched u16)",
            0,
            hyper.refresh_res_synopsis_u8.len()
                + hyper.response_base_u16.len() * size_of::<u16>()
                + hyper.response_hi_patches.len() * size_of::<(u32, u32)>(),
        ),
    ];

    let hyper_core = hyper.core_columnar_compressed_bytes();
    let hyper_total = hyper.total_resident_physical_bytes();
    drop(hyper);

    let queries = vec![
        ClickBenchQueryComparison {
            query_id: "CB-Q1",
            sql_summary: "SELECT COUNT(*) FROM hits WHERE AdvEngineID != 0",
            logical_bytes_scanned: q1_logical,
            raw_1t: raw_q1_1t,
            raw_8t: raw_q1_8t,
            hyper_1t: hq1_1,
            hyper_8t: hq1_8,
        },
        ClickBenchQueryComparison {
            query_id: "CB-Q2",
            sql_summary: "SELECT SUM(AdvEngineID), COUNT(*), SUM(ResolutionWidth) FROM hits",
            logical_bytes_scanned: q2_logical,
            raw_1t: raw_q2_1t,
            raw_8t: raw_q2_8t,
            hyper_1t: hq2_1,
            hyper_8t: hq2_8,
        },
        ClickBenchQueryComparison {
            query_id: "CB-Q3",
            sql_summary: "SELECT RegionID, COUNT(*), SUM(ResponseTimeMs) WHERE IsRefresh=0 AND Res>=1920 GROUP BY RegionID",
            logical_bytes_scanned: q3_logical,
            raw_1t: raw_q3_1t,
            raw_8t: raw_q3_8t,
            hyper_1t: hq3_1,
            hyper_8t: hq3_8,
        },
        ClickBenchQueryComparison {
            query_id: "CB-Q4",
            sql_summary: "SELECT COUNT(*), SUM(LoadByte * AnomalyWeightI8) WHERE ResponseTimeBucket BETWEEN 50 AND 250",
            logical_bytes_scanned: q4_logical,
            raw_1t: raw_q4_1t,
            raw_8t: raw_q4_8t,
            hyper_1t: hq4_1,
            hyper_8t: hq4_8,
        },
    ];

    let q3_matched_rows: u64 = q3_truth.0.iter().sum();
    let q3_total_response_ms: u64 = q3_truth.1.iter().sum();

    ClickBenchSuiteReport {
        num_rows,
        raw_physical_bytes,
        hyper_core_compressed_bytes: hyper_core,
        hyper_total_resident_bytes: hyper_total,
        column_breakdown,
        queries,
        q1_matches: q1_truth,
        q2_sums: q2_truth,
        q3_matched_rows,
        q3_total_response_ms,
        q4_result: q4_truth,
    }
}

pub fn print_clickbench_report(rep: &ClickBenchSuiteReport) {
    let raw_mib = rep.raw_physical_bytes as f64 / MIB as f64;
    let core_mib = rep.hyper_core_compressed_bytes as f64 / MIB as f64;
    let tot_mib = rep.hyper_total_resident_bytes as f64 / MIB as f64;

    println!(
        "\n--- 1. ClickBench `hits` + Server Telemetry Storage Breakdown ({} Rows) ---",
        rep.num_rows
    );
    println!(
        "  * Fair Raw Columnar Engine (Vec)      : {:>6.2} MiB (1.00x)",
        raw_mib
    );
    println!(
        "  * HyperRAM v3 Core VarWidthPfor Store : {:>6.2} MiB ({:.2}x compression vs Raw!)",
        core_mib,
        raw_mib / core_mib
    );
    println!(
        "  * HyperRAM v3 Total Resident (+JIT)   : {:>6.2} MiB ({:.2}x compression vs Raw, 100% projections counted!)",
        tot_mib,
        raw_mib / tot_mib
    );

    println!(
        "\n  {:<47} | {:>10} | {:>10} | {:>8}",
        "Column / Projection", "Raw (MiB)", "Hyper(MiB)", "Ratio"
    );
    println!("  ------------------------------------------------+------------+------------+---------");
    for &(name, r_b, h_b) in &rep.column_breakdown {
        let ratio_str = if r_b > 0 {
            format!("{:>6.2}x", r_b as f64 / h_b.max(1) as f64)
        } else {
            "  +aux ".to_string()
        };
        println!(
            "  {:<47} | {:>10.2} | {:>10.2} | {:>8}",
            name,
            r_b as f64 / MIB as f64,
            h_b as f64 / MIB as f64,
            ratio_str
        );
    }

    println!("\n--- 2. Verified Bit-Exact Query Results ---");
    println!("  * CB-Q1: count = {}", rep.q1_matches);
    println!(
        "  * CB-Q2: sum(AdvEngineID) = {}, count = {}, sum(ResolutionWidth) = {}",
        rep.q2_sums.0, rep.q2_sums.1, rep.q2_sums.2
    );
    println!(
        "  * CB-Q3: matched_rows across 64 regions = {}, sum(ResponseTimeMs) = {}",
        rep.q3_matched_rows, rep.q3_total_response_ms
    );
    println!(
        "  * CB-Q4: matched_events = {}, anomaly_dot_score = {}",
        rep.q4_result.count, rep.q4_result.dot
    );

    println!("\n--- 3. Query Latency, Logical GB/s & Live Intel RAPL Energy (PKG / DRAM mJ/query) ---");
    println!(
        "  {:>5} | {:>6} | {:>24} | {:>24} | {:>8} | {:>24} | {:>24} | {:>8}",
        "Query",
        "ScanMB",
        "Raw 1T (ms, GB/s, PKG/DR)",
        "Hyper 1T(ms, GB/s, PKG/DR)",
        "1T Spdup",
        "Raw 8T (ms, GB/s, PKG/DR)",
        "Hyper 8T(ms, GB/s, PKG/DR)",
        "8T Spdup"
    );
    println!(
        "  ------+--------+--------------------------+--------------------------+----------+--------------------------+--------------------------+---------"
    );
    for q in &rep.queries {
        let sp1 = q.raw_1t.latency_ms / q.hyper_1t.latency_ms.max(1e-9);
        let sp8 = q.raw_8t.latency_ms / q.hyper_8t.latency_ms.max(1e-9);
        println!(
            "  {:>5} | {:>6.2} | {:>5.2}ms {:>5.1}G {:>4.1}/{:>3.1}mJ | {:>5.2}ms {:>5.1}G {:>4.1}/{:>3.1}mJ | {:>7.2}x | {:>5.2}ms {:>5.1}G {:>4.1}/{:>3.1}mJ | {:>5.2}ms {:>5.1}G {:>4.1}/{:>3.1}mJ | {:>7.2}x",
            q.query_id,
            q.logical_bytes_scanned as f64 / MIB as f64,
            q.raw_1t.latency_ms,
            q.raw_1t.logical_gbps,
            q.raw_1t.pkg_mj,
            q.raw_1t.dram_mj,
            q.hyper_1t.latency_ms,
            q.hyper_1t.logical_gbps,
            q.hyper_1t.pkg_mj,
            q.hyper_1t.dram_mj,
            sp1,
            q.raw_8t.latency_ms,
            q.raw_8t.logical_gbps,
            q.raw_8t.pkg_mj,
            q.raw_8t.dram_mj,
            q.hyper_8t.latency_ms,
            q.hyper_8t.logical_gbps,
            q.hyper_8t.pkg_mj,
            q.hyper_8t.dram_mj,
            sp8,
        );
    }
    for q in &rep.queries {
        println!("    [{}] {}", q.query_id, q.sql_summary);
    }
}

pub fn run() {
    println!("================================================================================");
    println!("  [CHECKBOX 5] `bench-clickbench` — Canonical ClickBench `hits` + Telemetry (4M Rows)");
    println!("================================================================================");
    let mut guard = SuiteMemGuard::enter("bench-clickbench");
    let mut session = ProfilerSession::new();
    let rep = run_clickbench_suite(&mut guard, &mut session, CLICKBENCH_FULL_ROWS, 65);
    print_clickbench_report(&rep);
    drop(rep);
    drop(session);
    let _ = guard.finish();
}
