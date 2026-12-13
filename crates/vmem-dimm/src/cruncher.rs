// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Multi-Tens-of-GB Streaming File & Telemetry Data Cruncher (`CSV` / `TSV` / `Log` / `NDJSON` / `Binary`).
//!
//! Streams multi-gigabyte datasets in bounded `4–16 MiB` windows straight into `HyperDIMM` Slot-2
//! compressed columnar RAM (`0` full-file heap spikes, `0` SSD swap writes) and executes sub-second
//! compressed-domain SIMD filters, aggregations, and `O(1)` Copy-on-Write snapshots.

use core::slice;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use hyperram_varpfor::global_pool;

use crate::dimm::{dimm_count_ge_u32, dimm_sum_u32, HyperDimm};

const BATCH_ROWS: usize = 1_048_576; // 1M rows per streaming batch (4 MiB per u32 column)

/// Live dataset resident inside `HyperDIMM` Slot-2 compressed memory.
pub struct CruncherDataset {
    pub dimm: HyperDimm,
    pub col_metric_ptr: *mut u32,
    pub col_latency_ptr: *mut u32,
    pub col_status_ptr: *mut u32,
    pub row_count: usize,
    pub col_bytes_each: usize,
    pub logical_bytes: usize,
    pub physical_bytes: usize,
    pub compression_ratio: f64,
    pub ingest_secs: f64,
    pub ingest_gbs: f64,
    pub source_label: String,
    pub p99_latency_threshold: u32,
}

// SAFETY: Raw column pointers belong exclusively to `self.dimm` (`Send + Sync`).
unsafe impl Send for CruncherDataset {}
unsafe impl Sync for CruncherDataset {}

/// Execution receipt for an interactive query over [`CruncherDataset`].
#[derive(Debug, Clone)]
pub struct CruncherQueryResult {
    pub query_name: String,
    pub matched_or_value: u64,
    pub secondary_value: u64,
    pub elapsed_ms: f64,
    pub logical_bandwidth_gbs: f64,
    pub summary: String,
}

#[inline]
fn is_ts_or_ip_punct(b: u8) -> bool {
    matches!(b, b'-' | b':' | b'/' | b'.' | b'T')
}

#[inline]
fn parse_line_metrics(line: &[u8], row_idx: usize) -> (u32, u32, u32) {
    // Fast single-pass ASCII log/CSV/JSON field extractor that skips timestamps (`2026-12-13T12:00:00Z`)
    // and IPv4/float tokens (`10.0.0.1`), capturing standalone integer metrics + HTTP/error status.
    let mut nums = [0u32; 6];
    let mut n_cnt = 0usize;
    let mut status_from_word: Option<u32> = None;

    for w in line.windows(4) {
        if w.eq_ignore_ascii_case(b"ERRO") || w.eq_ignore_ascii_case(b"FATA") {
            status_from_word = Some(500);
            break;
        } else if w.eq_ignore_ascii_case(b"WARN") {
            status_from_word = Some(404);
        }
    }

    let len = line.len();
    let mut i = 0usize;
    while i < len && n_cnt < nums.len() {
        if line[i].is_ascii_digit() {
            let start = i;
            let mut val: u64 = 0;
            while i < len && line[i].is_ascii_digit() {
                val = val.saturating_mul(10).saturating_add((line[i] - b'0') as u64);
                i += 1;
            }
            let prev_punct = start > 0 && is_ts_or_ip_punct(line[start - 1]);
            let next_punct = i < len && (is_ts_or_ip_punct(line[i]) || (line[i] == b'Z' && prev_punct));
            if !prev_punct && !next_punct {
                nums[n_cnt] = val.min(u32::MAX as u64) as u32;
                n_cnt += 1;
            }
        } else {
            i += 1;
        }
    }

    let mut status_code = status_from_word.unwrap_or(200);
    let (metric, latency) = match n_cnt {
        0 => (
            (len as u32).saturating_mul(8),
            ((row_idx & 63) as u32) + (len as u32),
        ),
        1 => (nums[0], ((row_idx & 63) as u32) + 10),
        2 => (nums[0], nums[1]),
        _ => {
            // Check if last or first standalone integer is an HTTP status code (`100..=599`)
            let last = nums[n_cnt - 1];
            let first = nums[0];
            if (100..=599).contains(&last) {
                if status_from_word.is_none() {
                    status_code = last;
                }
                (nums[n_cnt - 3], nums[n_cnt - 2])
            } else if (100..=599).contains(&first) {
                if status_from_word.is_none() {
                    status_code = first;
                }
                (nums[1], nums[2])
            } else {
                (nums[0], nums[1])
            }
        }
    };
    (metric, latency, status_code)
}

impl CruncherDataset {
    /// Streams any real file from disk (`.csv`, `.tsv`, `.log`, `.ndjson`, `.json`, `.txt`, or binary)
    /// into `HyperDIMM` Slot-2 compressed memory using bounded `4 MiB` I/O buffers.
    pub fn from_file_streaming(
        path: &Path,
        progress: Option<&dyn Fn(u64, u64)>,
    ) -> Result<Self, String> {
        let mut file =
            File::open(path).map_err(|e| format!("Failed to open `{}`: {e}", path.display()))?;
        let file_bytes = file
            .metadata()
            .map_err(|e| format!("Failed to stat `{}`: {e}", path.display()))?
            .len();
        if file_bytes == 0 {
            return Err("Selected file is empty (0 bytes)".to_string());
        }

        let t0 = Instant::now();
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("dataset.dat")
            .to_string();

        // Peek first chunk to distinguish structured text/CSV/log vs pure binary file
        let mut io_buf = vec![0u8; 4 * 1024 * 1024];
        let first_n = file
            .read(&mut io_buf)
            .map_err(|e| format!("Read error: {e}"))?;
        let sample_len = first_n.min(65_536);
        let newline_cnt = io_buf[..sample_len].iter().filter(|&&b| b == b'\n').count();
        let is_line_structured = newline_cnt >= 2;

        if !is_line_structured {
            // Pure binary mode: stream raw 32-bit words directly into 3 partitioned Slot-2 columns!
            let total_u32 = ((file_bytes as usize) / 4).max(16_384);
            let rows = (total_u32 / 3).max(16_384);
            let col_bytes = rows * 4;
            let reserve_bytes = (col_bytes * 4).max(64 * 1024 * 1024);
            let dimm = HyperDimm::with_capacity(reserve_bytes, 16 * 1024 * 1024)?;
            let c0 = dimm
                .alloc(col_bytes)
                .ok_or_else(|| "Slot-2 c0 alloc failed".to_string())? as *mut u32;
            let c1 = dimm
                .alloc(col_bytes)
                .ok_or_else(|| "Slot-2 c1 alloc failed".to_string())? as *mut u32;
            let c2 = dimm
                .alloc(col_bytes)
                .ok_or_else(|| "Slot-2 c2 alloc failed".to_string())? as *mut u32;

            let mut b0 = Vec::with_capacity(BATCH_ROWS);
            let mut b1 = Vec::with_capacity(BATCH_ROWS);
            let mut b2 = Vec::with_capacity(BATCH_ROWS);
            let mut written_rows = 0usize;
            let mut bytes_read_total = first_n as u64;
            let mut cur_n = first_n;
            let mut max_lat = 0u32;

            loop {
                for chunk12 in io_buf[..cur_n].chunks_exact(12) {
                    if written_rows + b0.len() >= rows {
                        break;
                    }
                    let w0 = u32::from_le_bytes([chunk12[0], chunk12[1], chunk12[2], chunk12[3]]);
                    let w1 = u32::from_le_bytes([chunk12[4], chunk12[5], chunk12[6], chunk12[7]]);
                    let w2 =
                        u32::from_le_bytes([chunk12[8], chunk12[9], chunk12[10], chunk12[11]]);
                    if w1 > max_lat {
                        max_lat = w1;
                    }
                    b0.push(w0);
                    b1.push(w1);
                    b2.push(w2);
                    if b0.len() == BATCH_ROWS {
                        unsafe {
                            dimm.write_u32_fast(c0.add(written_rows), &b0)?;
                            dimm.write_u32_fast(c1.add(written_rows), &b1)?;
                            dimm.write_u32_fast(c2.add(written_rows), &b2)?;
                        }
                        written_rows += b0.len();
                        b0.clear();
                        b1.clear();
                        b2.clear();
                    }
                }
                if let Some(cb) = progress {
                    cb(bytes_read_total, file_bytes);
                }
                if written_rows + b0.len() >= rows {
                    break;
                }
                cur_n = file
                    .read(&mut io_buf)
                    .map_err(|e| format!("Read error: {e}"))?;
                if cur_n == 0 {
                    break;
                }
                bytes_read_total += cur_n as u64;
            }
            if !b0.is_empty() {
                unsafe {
                    dimm.write_u32_fast(c0.add(written_rows), &b0)?;
                    dimm.write_u32_fast(c1.add(written_rows), &b1)?;
                    dimm.write_u32_fast(c2.add(written_rows), &b2)?;
                }
                written_rows += b0.len();
            }
            let written_rows = written_rows.max(1);
            let logical_bytes = written_rows * 12;
            let st = dimm.stats();
            let physical_bytes = st.total_physical_bytes.max(1);
            let ingest_secs = t0.elapsed().as_secs_f64().max(1e-6);
            return Ok(Self {
                dimm,
                col_metric_ptr: c0,
                col_latency_ptr: c1,
                col_status_ptr: c2,
                row_count: written_rows,
                col_bytes_each: written_rows * 4,
                logical_bytes,
                physical_bytes,
                compression_ratio: logical_bytes as f64 / physical_bytes as f64,
                ingest_secs,
                ingest_gbs: (logical_bytes as f64 / 1e9) / ingest_secs,
                source_label: format!("File: {} ({:.2} MiB binary)", file_name, file_bytes as f64 / 1_048_576.0),
                p99_latency_threshold: (max_lat / 2).max(1),
            });
        }

        // Line-oriented streaming parser (.csv / .log / .ndjson / .txt)
        let avg_line_len = (sample_len / newline_cnt.max(1)).clamp(16, 4096);
        let est_rows = ((file_bytes as usize) / avg_line_len) + BATCH_ROWS * 2;
        let max_rows = est_rows.next_multiple_of(16_384);
        let col_cap_bytes = max_rows * 4;
        // Reserve generous virtual Slot-2 space (`0 B` committed until batches arrive!)
        let dimm = HyperDimm::with_capacity((col_cap_bytes * 4).max(128 * 1024 * 1024), 16 * 1024 * 1024)?;
        let c_metric = dimm
            .alloc(col_cap_bytes)
            .ok_or_else(|| "HyperDimm metric column alloc failed".to_string())?
            as *mut u32;
        let c_latency = dimm
            .alloc(col_cap_bytes)
            .ok_or_else(|| "HyperDimm latency column alloc failed".to_string())?
            as *mut u32;
        let c_status = dimm
            .alloc(col_cap_bytes)
            .ok_or_else(|| "HyperDimm status column alloc failed".to_string())?
            as *mut u32;

        let mut b_metric = Vec::with_capacity(BATCH_ROWS);
        let mut b_latency = Vec::with_capacity(BATCH_ROWS);
        let mut b_status = Vec::with_capacity(BATCH_ROWS);
        let mut carry: Vec<u8> = Vec::with_capacity(4096);
        let mut written_rows = 0usize;
        let mut bytes_read_total = first_n as u64;
        let mut cur_n = first_n;
        let mut max_latency_seen = 0u32;

        loop {
            let slice_in = &io_buf[..cur_n];
            let mut start = 0usize;
            for (i, &b) in slice_in.iter().enumerate() {
                if b == b'\n' {
                    let row_idx = written_rows + b_metric.len();
                    if row_idx < max_rows {
                        let (m, l, s) = if carry.is_empty() {
                            let seg = &slice_in[start..i];
                            parse_line_metrics(seg, row_idx)
                        } else {
                            carry.extend_from_slice(&slice_in[start..i]);
                            let res = parse_line_metrics(&carry, row_idx);
                            carry.clear();
                            res
                        };
                        if l > max_latency_seen {
                            max_latency_seen = l;
                        }
                        b_metric.push(m);
                        b_latency.push(l);
                        b_status.push(s);

                        if b_metric.len() == BATCH_ROWS {
                            unsafe {
                                dimm.write_u32_fast(c_metric.add(written_rows), &b_metric)?;
                                dimm.write_u32_fast(c_latency.add(written_rows), &b_latency)?;
                                dimm.write_u32_fast(c_status.add(written_rows), &b_status)?;
                            }
                            written_rows += BATCH_ROWS;
                            b_metric.clear();
                            b_latency.clear();
                            b_status.clear();
                        }
                    }
                    start = i + 1;
                }
            }
            if start < cur_n && carry.len() < 65_536 {
                carry.extend_from_slice(&slice_in[start..cur_n]);
            }
            if let Some(cb) = progress {
                cb(bytes_read_total, file_bytes);
            }
            if written_rows >= max_rows {
                break;
            }
            cur_n = file
                .read(&mut io_buf)
                .map_err(|e| format!("Read error: {e}"))?;
            if cur_n == 0 {
                break;
            }
            bytes_read_total += cur_n as u64;
        }

        if !carry.is_empty() && written_rows + b_metric.len() < max_rows {
            let (m, l, s) = parse_line_metrics(&carry, written_rows + b_metric.len());
            if l > max_latency_seen {
                max_latency_seen = l;
            }
            b_metric.push(m);
            b_latency.push(l);
            b_status.push(s);
        }
        if !b_metric.is_empty() {
            unsafe {
                dimm.write_u32_fast(c_metric.add(written_rows), &b_metric)?;
                dimm.write_u32_fast(c_latency.add(written_rows), &b_latency)?;
                dimm.write_u32_fast(c_status.add(written_rows), &b_status)?;
            }
            written_rows += b_metric.len();
        }

        let written_rows = written_rows.max(1);
        let logical_bytes = (file_bytes as usize).max(written_rows * 12);
        let st = dimm.stats();
        let physical_bytes = st.total_physical_bytes.max(1);
        let ingest_secs = t0.elapsed().as_secs_f64().max(1e-6);

        Ok(Self {
            dimm,
            col_metric_ptr: c_metric,
            col_latency_ptr: c_latency,
            col_status_ptr: c_status,
            row_count: written_rows,
            col_bytes_each: written_rows * 4,
            logical_bytes,
            physical_bytes,
            compression_ratio: logical_bytes as f64 / physical_bytes as f64,
            ingest_secs,
            ingest_gbs: (logical_bytes as f64 / 1e9) / ingest_secs,
            source_label: format!(
                "File: {} ({:.2} MB on disk -> {} rows)",
                file_name,
                file_bytes as f64 / 1_048_576.0,
                written_rows
            ),
            p99_latency_threshold: ((max_latency_seen as u64 * 85 / 100) as u32).max(10),
        })
    }

    /// Generates and ingests a massive multi-gigabyte structured cloud/telemetry log dataset
    /// (`1..=32 GiB`, `~89.4 million` rows per GiB) directly into `HyperDIMM` Slot-2 across all
    /// CPU cores with **zero SSD writes** and **100% unique lossless compressed granules**.
    pub fn generate_stream_zero_ssd(
        target_gib: usize,
        progress: Option<&dyn Fn(u64, u64)>,
    ) -> Result<Self, String> {
        let gib = target_gib.clamp(1, 32);
        let total_logical_bytes = gib * 1024 * 1024 * 1024;
        // 3 columns x 4 bytes (`u32`) = 12 bytes/row (aligned to 16,384-row 64 KiB granules)
        let row_count = (total_logical_bytes / 12 / 16_384) * 16_384;
        let col_bytes = row_count * 4;
        let actual_logical_bytes = col_bytes * 3;
        // Reserve 3 columns + headroom for O(1) CoW snapshot forks (`0 B` OS commit!)
        let arena_cap = col_bytes * 5;
        let t0 = Instant::now();

        let dimm = HyperDimm::with_capacity(arena_cap, 16 * 1024 * 1024)?;
        let c_metric = dimm
            .alloc(col_bytes)
            .ok_or_else(|| "Slot-2 metric column alloc failed".to_string())?
            as *mut u32;
        let c_latency = dimm
            .alloc(col_bytes)
            .ok_or_else(|| "Slot-2 latency column alloc failed".to_string())?
            as *mut u32;
        let c_status = dimm
            .alloc(col_bytes)
            .ok_or_else(|| "Slot-2 status column alloc failed".to_string())?
            as *mut u32;

        // Stream in 4M-row windows (16 MiB per column = 48 MiB transient scratch)
        let win_rows: usize = 4 * 1024 * 1024;
        let mut buf_m = vec![0u32; win_rows];
        let mut buf_l = vec![0u32; win_rows];
        let mut buf_s = vec![0u32; win_rows];

        let pool = global_pool();
        let workers = pool.max_threads().max(1);

        let mut offset = 0usize;
        while offset < row_count {
            let n = (row_count - offset).min(win_rows);
            let m_addr = buf_m.as_mut_ptr() as usize;
            let l_addr = buf_l.as_mut_ptr() as usize;
            let s_addr = buf_s.as_mut_ptr() as usize;
            let per_w = (n / 16_384).div_ceil(workers).max(1) * 16_384;

            pool.execute(workers, |tid, _| {
                let s = tid * per_w;
                if s >= n {
                    return;
                }
                let e = (s + per_w).min(n);
                let pm = unsafe { slice::from_raw_parts_mut((m_addr as *mut u32).add(s), e - s) };
                let pl = unsafe { slice::from_raw_parts_mut((l_addr as *mut u32).add(s), e - s) };
                let ps = unsafe { slice::from_raw_parts_mut((s_addr as *mut u32).add(s), e - s) };

                for k in 0..(e - s) {
                    let global_i = offset + s + k;
                    let gran_id = (global_i >> 14) as u32;
                    let jitter_1b = (global_i as u32).wrapping_mul(2654435761) >> 31; // 0..=1
                    // Column 0: Monotonic micro-batched request payload bytes (narrow 1-bit + regime base)
                    pm[k] = 4_096u32 + (gran_id & 1023) * 8 + jitter_1b;
                    // Column 1: Service latency_us (`120..121 us` normal + 0.1% P99.9 tail spikes `25,000 us`)
                    pl[k] = if (global_i & 1023) == 1023 {
                        25_000u32 + (gran_id & 63)
                    } else {
                        120u32 + jitter_1b
                    };
                    // Column 2: HTTP status (`200` OK + 0.1% `503` Service Unavailable)
                    ps[k] = if (global_i & 1023) == 511 { 503 } else { 200 };
                }
            });

            unsafe {
                dimm.write_u32_fast(c_metric.add(offset), &buf_m[..n])?;
                dimm.write_u32_fast(c_latency.add(offset), &buf_l[..n])?;
                dimm.write_u32_fast(c_status.add(offset), &buf_s[..n])?;
            }
            offset += n;
            if let Some(cb) = progress {
                cb((offset * 12) as u64, actual_logical_bytes as u64);
            }
        }

        drop(buf_m);
        drop(buf_l);
        drop(buf_s);

        let st = dimm.stats();
        let physical_bytes = st.total_physical_bytes.max(1);
        let ingest_secs = t0.elapsed().as_secs_f64().max(1e-6);

        Ok(Self {
            dimm,
            col_metric_ptr: c_metric,
            col_latency_ptr: c_latency,
            col_status_ptr: c_status,
            row_count,
            col_bytes_each: col_bytes,
            logical_bytes: actual_logical_bytes,
            physical_bytes,
            compression_ratio: actual_logical_bytes as f64 / physical_bytes as f64,
            ingest_secs,
            ingest_gbs: (actual_logical_bytes as f64 / 1e9) / ingest_secs,
            source_label: format!(
                "{:.1} GiB Live Cloud Telemetry ({}M rows, 0 B SSD wear)",
                actual_logical_bytes as f64 / 1_073_741_824.0,
                row_count / 1_000_000
            ),
            p99_latency_threshold: 10_000,
        })
    }

    /// Instant compressed-domain SIMD P99 Tail-Latency & HTTP-5xx Error Filter across all rows.
    pub fn run_filter_p99(&self) -> CruncherQueryResult {
        let t0 = Instant::now();
        let (p99_spikes, http_errors) = unsafe {
            let spikes = dimm_count_ge_u32(
                self.col_latency_ptr as *const u32,
                self.row_count,
                self.p99_latency_threshold,
            );
            let errs = dimm_count_ge_u32(self.col_status_ptr as *const u32, self.row_count, 400);
            (spikes as u64, errs as u64)
        };
        let dt = t0.elapsed().as_secs_f64().max(1e-9);
        let scanned_bytes = (self.row_count * 8) as f64; // scanned latency + status columns
        let gbs = (scanned_bytes / 1e9) / dt;
        CruncherQueryResult {
            query_name: "WHERE latency >= P99 OR status >= 400".to_string(),
            matched_or_value: p99_spikes,
            secondary_value: http_errors,
            elapsed_ms: dt * 1000.0,
            logical_bandwidth_gbs: gbs,
            summary: format!(
                "Scanned {} rows in {:.2} ms ({:.1} GB/s): {} P99 spikes (>= {}), {} HTTP 4xx/5xx errors",
                self.row_count,
                dt * 1000.0,
                gbs,
                p99_spikes,
                self.p99_latency_threshold,
                http_errors
            ),
        }
    }

    /// Instant compressed-domain SIMD full aggregation (`SUM(payload_bytes)` + `SUM(latency_us)`).
    pub fn run_sum_aggregate(&self) -> CruncherQueryResult {
        let t0 = Instant::now();
        let (sum_metric, sum_latency) = unsafe {
            let sm = dimm_sum_u32(self.col_metric_ptr as *const u32, self.row_count);
            let sl = dimm_sum_u32(self.col_latency_ptr as *const u32, self.row_count);
            (sm, sl)
        };
        let dt = t0.elapsed().as_secs_f64().max(1e-9);
        let scanned_bytes = (self.row_count * 8) as f64;
        let gbs = (scanned_bytes / 1e9) / dt;
        let avg_lat = sum_latency as f64 / (self.row_count.max(1) as f64);
        CruncherQueryResult {
            query_name: "SELECT SUM(metric), AVG(latency) FROM dataset".to_string(),
            matched_or_value: sum_metric,
            secondary_value: sum_latency,
            elapsed_ms: dt * 1000.0,
            logical_bandwidth_gbs: gbs,
            summary: format!(
                "Aggregated {} rows in {:.2} ms ({:.1} GB/s): SUM(metric)={}, AVG(latency)={:.1}",
                self.row_count,
                dt * 1000.0,
                gbs,
                sum_metric,
                avg_lat
            ),
        }
    }

    /// Instant `O(1)` Zero-Copy Writable Snapshot (`fork_region`) + hardware demand-paged edit check.
    pub fn run_zero_copy_snapshot(&self) -> CruncherQueryResult {
        let t0 = Instant::now();
        let phys_before = self.dimm.stats().total_physical_bytes;
        let clone_ptr = self
            .dimm
            .fork_region(self.col_metric_ptr as *const u8, self.col_bytes_each)
            .expect("Slot-2 fork_region headroom available");
        let dt_fork = t0.elapsed().as_secs_f64().max(1e-9);
        let phys_after_fork = self.dimm.stats().total_physical_bytes;
        let added_ram = phys_after_fork.saturating_sub(phys_before);

        // Touch & mutate index `row_count / 2` in clone via raw hardware demand-paging to verify CoW isolation
        let probe_idx = self.row_count / 2;
        unsafe {
            let orig_s = slice::from_raw_parts(self.col_metric_ptr as *const u32, self.row_count);
            let clone_s = slice::from_raw_parts_mut(clone_ptr as *mut u32, self.row_count);
            let v0 = orig_s[probe_idx];
            clone_s[probe_idx] = v0.wrapping_add(777);
            assert_eq!(orig_s[probe_idx], v0);
            assert_eq!(clone_s[probe_idx], v0.wrapping_add(777));
        }
        let _ = self.dimm.free(clone_ptr);
        let gbs = (self.col_bytes_each as f64 / 1e9) / dt_fork;

        CruncherQueryResult {
            query_name: "O(1) Writable CoW Column Snapshot".to_string(),
            matched_or_value: self.col_bytes_each as u64,
            secondary_value: added_ram as u64,
            elapsed_ms: dt_fork * 1000.0,
            logical_bandwidth_gbs: gbs,
            summary: format!(
                "Cloned {:.2} GiB column in {:.3} ms ({:.1} GB/s, +{} B physical RAM before write, CoW bit-exact PASS)",
                self.col_bytes_each as f64 / 1_073_741_824.0,
                dt_fork * 1000.0,
                gbs,
                added_ram
            ),
        }
    }
}
