// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Explicit 4-term physical + micro-architectural cost equation over all HyperRAM v2 codecs:
//!
//! $$T_{\text{total}}(c) = T_{\text{memory}}(c) + T_{\text{compute}}(c) + T_{\text{metadata}}(c) + T_{\text{migration}}(c_{\text{cur}} \to c)$$

use crate::calibrate::HardwareCostParams;

const BLOCK_TUPLES_256: usize = 256;
const PAGE_BYTES_4K: usize = 4096;

/// Supported storage/compute representations across HyperRAM v2 and FlashStream cold storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodecKind {
    RawU32,
    NarrowU8,
    NarrowU16,
    FastLanesBitPack(u8),
    SplitPlane8_4,
    BitSlice(u8),
    BdiRandom4K,
    FlashStreamCold,
}

/// Observed operation mix and system memory pressure during a single decision epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkloadWindow {
    pub full_scans: u32,
    pub selective_filters: u32,
    pub avg_selectivity: f32,
    pub random_point_reads: u32,
    pub random_writes: u32,
    pub ram_pressure_ratio: f32,
}

/// Statistical profile of a `u32` data block / column segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DataProfile {
    pub len: usize,
    pub min_val: u32,
    pub max_val: u32,
    pub p99_bit_width: u8,
    pub max_bit_width: u8,
    pub outlier_ratio: f32,
    pub zero_ratio: f32,
}

impl DataProfile {
    /// Profiles a `u32` slice in a single zero-allocation O(N) pass using an exact
    /// 33-bucket delta bit-width histogram.
    pub fn from_slice(data: &[u32]) -> Self {
        if data.is_empty() {
            return Self {
                len: 0,
                min_val: 0,
                max_val: 0,
                p99_bit_width: 0,
                max_bit_width: 0,
                outlier_ratio: 0.0,
                zero_ratio: 0.0,
            };
        }

        let mut min_val = u32::MAX;
        let mut max_val = 0u32;
        let mut zeros = 0usize;
        for &v in data {
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
            if v == 0 {
                zeros += 1;
            }
        }

        let mut hist = [0usize; 33];
        for &v in data {
            let delta = v - min_val;
            let bw = (32 - delta.leading_zeros()) as usize;
            hist[bw] += 1;
        }

        let max_delta = max_val - min_val;
        let max_bit_width = (32 - max_delta.leading_zeros()) as u8;

        let target_p99 = ((data.len() as f64) * 0.99).ceil() as usize;
        let mut cum = 0usize;
        let mut p99_bit_width = max_bit_width;
        for (bw, &cnt) in hist.iter().enumerate() {
            cum += cnt;
            if cum >= target_p99 {
                p99_bit_width = bw as u8;
                break;
            }
        }

        let outliers: usize = hist[(p99_bit_width as usize + 1).min(33)..].iter().sum();

        Self {
            len: data.len(),
            min_val,
            max_val,
            p99_bit_width,
            max_bit_width,
            outlier_ratio: (outliers as f32) / (data.len() as f32),
            zero_ratio: (zeros as f32) / (data.len() as f32),
        }
    }
}

/// Complete 4-term cost decomposition and physical RAM footprint for a candidate [`CodecKind`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostEstimate {
    pub codec: CodecKind,
    pub t_memory_ns: f64,
    pub t_compute_ns: f64,
    pub t_metadata_ns: f64,
    pub t_migration_ns: f64,
    pub t_total_ns: f64,
    pub physical_bytes: usize,
}

impl CostEstimate {
    /// Steady-state execution cost excluding one-time format migration:
    /// `T_exec(c) = T_memory(c) + T_compute(c) + T_metadata(c)`.
    #[inline]
    pub fn t_exec_ns(&self) -> f64 {
        self.t_memory_ns + self.t_compute_ns + self.t_metadata_ns
    }
}

/// Returns whether `codec` can losslessly represent `profile`.
#[inline]
pub fn is_codec_lossless(codec: CodecKind, profile: &DataProfile) -> bool {
    match codec {
        CodecKind::RawU32 => true,
        CodecKind::NarrowU8 => profile.max_bit_width <= 8,
        CodecKind::NarrowU16 => profile.max_bit_width <= 16,
        CodecKind::FastLanesBitPack(bw) => bw <= 32 && bw >= profile.p99_bit_width,
        CodecKind::SplitPlane8_4 => true, // Base + 4-bit High + 8-bit Low + sparse u32 exception patches
        CodecKind::BitSlice(bw) => bw <= 32 && bw >= profile.max_bit_width,
        CodecKind::BdiRandom4K => true,
        CodecKind::FlashStreamCold => true,
    }
}

/// Enumerates all lossless candidate codecs tailored to `profile`.
pub fn candidate_codecs_for_profile(profile: &DataProfile) -> Vec<CodecKind> {
    let mut out = Vec::with_capacity(8);
    out.push(CodecKind::RawU32);
    if profile.max_bit_width <= 8 {
        out.push(CodecKind::NarrowU8);
    }
    if profile.max_bit_width <= 16 {
        out.push(CodecKind::NarrowU16);
    }
    let pfor_bw = profile.p99_bit_width.clamp(1, 32);
    out.push(CodecKind::FastLanesBitPack(pfor_bw));
    out.push(CodecKind::SplitPlane8_4);
    let bsi_bw = profile.max_bit_width.clamp(1, 32);
    out.push(CodecKind::BitSlice(bsi_bw));
    out.push(CodecKind::BdiRandom4K);
    out.push(CodecKind::FlashStreamCold);
    out
}

/// Computes the physical in-RAM footprint (in bytes) of `codec` on `profile`.
pub fn estimate_physical_bytes(codec: CodecKind, profile: &DataProfile) -> usize {
    let n = profile.len;
    if n == 0 {
        return 0;
    }
    let blocks_256 = (n + BLOCK_TUPLES_256 - 1) / BLOCK_TUPLES_256;
    let pages_4k = (n * 4 + PAGE_BYTES_4K - 1) / PAGE_BYTES_4K;

    match codec {
        CodecKind::RawU32 => n * 4,
        CodecKind::NarrowU8 => {
            if profile.max_bit_width <= 8 {
                n + 16
            } else {
                // Fallback exception dictionary if evaluated outside lossless domain
                n + ((n as f64 * 0.5) as usize) * 5
            }
        }
        CodecKind::NarrowU16 => {
            if profile.max_bit_width <= 16 {
                n * 2 + 16
            } else {
                n * 2 + ((n as f64 * 0.5) as usize) * 5
            }
        }
        CodecKind::FastLanesBitPack(bw) => {
            let bw_clamped = bw.min(32) as usize;
            let bitpack_bytes = (n * bw_clamped + 7) / 8;
            let meta_bytes = ((n + 1023) / 1024) * 16;
            let patch_frac = if bw >= profile.max_bit_width {
                0.0
            } else if bw >= profile.p99_bit_width {
                profile.outlier_ratio.max(0.0) as f64
            } else {
                0.25_f64.max(profile.outlier_ratio as f64)
            };
            let patch_bytes = ((n as f64) * patch_frac).ceil() as usize * 6;
            bitpack_bytes + meta_bytes + patch_bytes
        }
        CodecKind::SplitPlane8_4 => {
            let low_bytes = n;
            let high_bytes = if profile.max_bit_width <= 8 {
                0 // all_high_zero plane elision
            } else {
                (n + 1) / 2
            };
            let meta_bytes = blocks_256 * 12;
            let patch_frac = if profile.max_bit_width <= 12 {
                0.0
            } else if profile.p99_bit_width <= 12 {
                (profile.outlier_ratio.max(0.0) as f64).min(0.05)
            } else {
                0.35_f64.max(profile.outlier_ratio as f64)
            };
            let patch_bytes = ((n as f64) * patch_frac).ceil() as usize * 5;
            low_bytes + high_bytes + meta_bytes + patch_bytes
        }
        CodecKind::BitSlice(bw) => {
            let planes = bw.clamp(1, 32) as usize;
            let plane_bytes = blocks_256 * 32 * planes;
            let meta_bytes = blocks_256 * 8;
            plane_bytes + meta_bytes
        }
        CodecKind::BdiRandom4K => {
            // 128B directory per 4KB page + compressed 64B cache lines modulated by zero_ratio & delta width
            let zero_frac = (profile.zero_ratio.clamp(0.0, 0.95)) as f64;
            let line_payload = if profile.p99_bit_width <= 8 {
                20.0 // Base4Delta1 (20B)
            } else if profile.p99_bit_width <= 16 {
                24.0 // Base8Delta2 (24B)
            } else {
                52.0 // mixed Raw64 / Base8Delta2
            };
            let per_page = 128.0 + 64.0 * (1.0 - zero_frac) * line_payload;
            let clamped_page = per_page.clamp(128.0, 4096.0);
            (pages_4k as f64 * clamped_page).ceil() as usize
        }
        CodecKind::FlashStreamCold => {
            // Resident RAM holds only compact LeaFTL piecewise-linear index + superblock descriptor
            (pages_4k * 16).max(64)
        }
    }
}

/// Estimates one-time conversion cost $T_{\text{migration}}(c_{\text{cur}} \to c)$ in nanoseconds.
pub fn estimate_migration_cost_ns(
    hw: &HardwareCostParams,
    profile: &DataProfile,
    from: CodecKind,
    to: CodecKind,
) -> f64 {
    if from == to || profile.len == 0 {
        return 0.0;
    }

    let n = profile.len as f64;
    let pages_4k = ((profile.len * 4 + PAGE_BYTES_4K - 1) / PAGE_BYTES_4K) as f64;
    let src_bytes = estimate_physical_bytes(from, profile) as f64;
    let dst_bytes = estimate_physical_bytes(to, profile) as f64;

    let read_decode_ns = match from {
        CodecKind::RawU32 => src_bytes * hw.dram_ns_per_byte,
        CodecKind::NarrowU8 | CodecKind::NarrowU16 => {
            src_bytes * hw.dram_ns_per_byte + n * (0.4 * hw.algebra_ns_per_elem)
        }
        CodecKind::FastLanesBitPack(_) => {
            src_bytes * hw.dram_ns_per_byte + n * hw.simd_unpack_ns_per_elem
        }
        CodecKind::SplitPlane8_4 => {
            src_bytes * hw.dram_ns_per_byte + n * (0.75 * hw.simd_unpack_ns_per_elem)
        }
        CodecKind::BitSlice(bw) => {
            src_bytes * hw.dram_ns_per_byte
                + n * hw.simd_unpack_ns_per_elem * (1.2 + 0.06 * (bw as f64))
        }
        CodecKind::BdiRandom4K => {
            src_bytes * hw.dram_ns_per_byte + n * (1.35 * hw.simd_unpack_ns_per_elem)
        }
        CodecKind::FlashStreamCold => {
            pages_4k * (0.85 * hw.flashstream_spill_ns_per_page) + dst_bytes * hw.dram_ns_per_byte
        }
    };

    let encode_write_ns = match to {
        CodecKind::RawU32 => dst_bytes * hw.dram_ns_per_byte,
        CodecKind::NarrowU8 | CodecKind::NarrowU16 => {
            n * (0.5 * hw.algebra_ns_per_elem) + dst_bytes * hw.dram_ns_per_byte
        }
        CodecKind::FastLanesBitPack(_) => {
            n * (1.15 * hw.simd_unpack_ns_per_elem) + dst_bytes * hw.dram_ns_per_byte
        }
        CodecKind::SplitPlane8_4 => {
            n * (1.10 * hw.simd_unpack_ns_per_elem) + dst_bytes * hw.dram_ns_per_byte
        }
        CodecKind::BitSlice(bw) => {
            n * hw.simd_unpack_ns_per_elem * (1.4 + 0.06 * (bw as f64))
                + dst_bytes * hw.dram_ns_per_byte
        }
        CodecKind::BdiRandom4K => {
            n * (1.50 * hw.simd_unpack_ns_per_elem) + dst_bytes * hw.dram_ns_per_byte
        }
        CodecKind::FlashStreamCold => pages_4k * hw.flashstream_spill_ns_per_page,
    };

    read_decode_ns + encode_write_ns
}

/// Evaluates the explicit 4-term cost model
/// $T_{\text{total}}(c) = T_{\text{memory}}(c) + T_{\text{compute}}(c) + T_{\text{metadata}}(c) + T_{\text{migration}}(c_{\text{cur}} \to c)$
/// for a candidate `codec` relative to `current_codec`.
pub fn estimate_codec_cost(
    hw: &HardwareCostParams,
    profile: &DataProfile,
    workload: &WorkloadWindow,
    current_codec: CodecKind,
    codec: CodecKind,
) -> CostEstimate {
    let physical_bytes = estimate_physical_bytes(codec, profile);
    if profile.len == 0 {
        return CostEstimate {
            codec,
            t_memory_ns: 0.0,
            t_compute_ns: 0.0,
            t_metadata_ns: 0.0,
            t_migration_ns: 0.0,
            t_total_ns: 0.0,
            physical_bytes: 0,
        };
    }

    let n = profile.len as f64;
    let phys_f = physical_bytes as f64;
    let blocks_256 = ((profile.len + BLOCK_TUPLES_256 - 1) / BLOCK_TUPLES_256) as f64;
    let pages_4k = ((profile.len * 4 + PAGE_BYTES_4K - 1) / PAGE_BYTES_4K) as f64;

    let scans = workload.full_scans as f64;
    let filters = workload.selective_filters as f64;
    let sel = (workload.avg_selectivity.clamp(0.0001, 1.0)) as f64;
    let pt_reads = workload.random_point_reads as f64;
    let pt_writes = workload.random_writes as f64;
    let pressure = (workload.ram_pressure_ratio.clamp(0.0, 1.0)) as f64;

    // Columnar segments belong to multi-segment tables exceeding L3; only tiny sub-32 KiB
    // dimension blocks stay L3-resident across epochs, while high RAM pressure increases DRAM contention.
    let dram_blend = if phys_f <= 32.0 * 1024.0 {
        (phys_f / (32.0 * 1024.0)).clamp(0.25, 1.0)
    } else {
        1.0
    };
    let base_ns_per_byte =
        hw.l3_ns_per_byte * (1.0 - dram_blend) + hw.dram_ns_per_byte * dram_blend;
    let pressure_amp = if pressure > 0.70 {
        1.0 + ((pressure - 0.70) / 0.30).powi(2) * (phys_f / (n * 4.0)).clamp(0.02, 1.5) * 1.8
    } else {
        1.0
    };
    let eff_ns_per_byte = base_ns_per_byte * pressure_amp;

    // Lossless incompatibility guard so invalid narrow widths never masquerade as optimal
    let incompat_penalty = if is_codec_lossless(codec, profile) {
        0.0
    } else {
        1.0e12
    };

    let (t_memory_ns, t_compute_ns, t_metadata_ns) = match codec {
        CodecKind::RawU32 => {
            let mem = (scans + filters) * phys_f * eff_ns_per_byte
                + pt_reads * (0.65 * hw.bdi_random_read_ns)
                + pt_writes * (0.70 * hw.bdi_random_read_ns);
            let comp = (scans + filters) * n * (0.30 * hw.algebra_ns_per_elem)
                + (pt_reads + pt_writes) * 1.5
                + incompat_penalty;
            let meta = 0.0;
            (mem, comp, meta)
        }

        CodecKind::NarrowU8 => {
            let mem = (scans + filters) * phys_f * eff_ns_per_byte
                + pt_reads * (0.62 * hw.bdi_random_read_ns)
                + pt_writes * (0.75 * hw.bdi_random_read_ns);
            // AVX2 vpsadbw / vpmaxub operates directly on u8 lanes at full 32-elem/inst rate
            let comp = (scans + filters) * n * hw.algebra_ns_per_elem
                + pt_reads * 2.0
                + pt_writes * 18.0
                + incompat_penalty;
            let meta = (scans + filters) * 12.0;
            (mem, comp, meta)
        }

        CodecKind::NarrowU16 => {
            let mem = (scans + filters) * phys_f * eff_ns_per_byte
                + pt_reads * (0.64 * hw.bdi_random_read_ns)
                + pt_writes * (0.78 * hw.bdi_random_read_ns);
            let comp = (scans + filters) * n * (1.35 * hw.algebra_ns_per_elem)
                + pt_reads * 2.0
                + pt_writes * 20.0
                + incompat_penalty;
            let meta = (scans + filters) * 12.0;
            (mem, comp, meta)
        }

        CodecKind::FastLanesBitPack(_bw) => {
            let patch_cnt = (profile.outlier_ratio.max(0.0) as f64) * n;
            // Scans & filters both stream the transposed 1024-tuple bitpacked buffer and unpack in AVX2
            let mem = (scans + filters) * phys_f * eff_ns_per_byte
                + pt_reads * (0.90 * hw.bdi_random_read_ns)
                // Random write on bitpacked PFOR segment requires 1024-block unpack + patch Maintenance + repack
                + pt_writes * (1024.0 * 4.0 * eff_ns_per_byte + hw.bdi_random_read_ns);
            let comp = (scans + filters) * (n * hw.simd_unpack_ns_per_elem + patch_cnt * 1.2)
                + pt_reads * 8.0
                + pt_writes * (1024.0 * 2.4 * hw.simd_unpack_ns_per_elem + blocks_256 * 22.0)
                + incompat_penalty;
            let meta = (scans + filters) * ((n / 1024.0).ceil() * 8.0 + patch_cnt * 0.6)
                + (pt_reads + pt_writes) * 18.0;
            (mem, comp, meta)
        }

        CodecKind::SplitPlane8_4 => {
            let high_bytes = if profile.max_bit_width <= 8 {
                0.0
            } else {
                n * 0.5
            };
            let low_bytes = n;
            let patch_frac = if profile.max_bit_width <= 12 {
                0.0
            } else if profile.p99_bit_width <= 12 {
                (profile.outlier_ratio.max(0.0) as f64).min(0.05)
            } else {
                0.35_f64.max(profile.outlier_ratio as f64)
            };
            let patch_bytes = patch_frac * n * 5.0;

            // Plane-pruning filter: scans 128B high_nibbles plane; touches 256B low_bytes plane
            // ONLY on boundary blocks where H_i == T_H!
            let low_touch_frac = (0.04 + 1.8 * sel * (1.0 - sel)).clamp(0.04, 0.50);
            let filter_bytes = high_bytes + low_bytes * low_touch_frac + patch_bytes;
            let scan_bytes = high_bytes + low_bytes + patch_bytes;

            let mem = scans * scan_bytes * eff_ns_per_byte
                + filters * filter_bytes * eff_ns_per_byte
                // Point read fetches high nibble + low byte (2 distinct plane cache lines)
                + pt_reads * (1.45 * hw.bdi_random_read_ns)
                // Mutable random write on immutable split-plane columnar segment incurs block + patch-array COW repack
                + pt_writes * (256.0 * 6.0 * eff_ns_per_byte + 1.8 * hw.bdi_random_read_ns + blocks_256 * 14.0);

            // Homomorphic sum_u64 & nibble-pruned count_ge run directly at AVX2 byte-plane algebra speed!
            let scan_comp = n * (1.25 * hw.algebra_ns_per_elem) + (patch_frac * n) * 1.5;
            let filter_comp =
                n * ((0.55 + 0.65 * low_touch_frac) * hw.algebra_ns_per_elem) + (patch_frac * n) * 1.5;
            let comp = scans * scan_comp
                + filters * filter_comp
                + pt_reads * 9.0
                + pt_writes * (256.0 * 3.5 * hw.simd_unpack_ns_per_elem + blocks_256 * 32.0)
                + incompat_penalty;

            let meta = (scans + filters) * (blocks_256 * 3.5) + pt_reads * 14.0 + pt_writes * 45.0;
            (mem, comp, meta)
        }

        CodecKind::BitSlice(bw) => {
            let planes = bw.clamp(1, 32) as f64;
            // MSB-to-LSB early-exit (`_mm256_testz_si256`) touches < ~2.1 bit-planes on selective filters!
            let expected_filter_planes =
                (1.85 + 2.2 * sel * (1.0 - sel)).min(planes);
            let bytes_per_plane = n / 8.0;

            let mem = scans * (planes * bytes_per_plane) * eff_ns_per_byte
                + filters * (expected_filter_planes * bytes_per_plane) * eff_ns_per_byte
                // Point reads and writes must touch ALL `bw` bit-plane bitmaps!
                + pt_reads * (planes * 0.42 * hw.bdi_random_read_ns)
                + pt_writes * (planes * 0.75 * hw.bdi_random_read_ns + blocks_256 * 18.0);

            // POPCNT sum_u64 costs ~ (planes / 8) * algebra_ns; boolean AVX2 bit-slice filter costs ~ (expected_planes / 8) * algebra_ns
            let scan_comp = n * ((0.35 + 0.14 * planes) * hw.algebra_ns_per_elem);
            let filter_comp =
                n * ((0.25 + 0.16 * expected_filter_planes) * hw.algebra_ns_per_elem);
            let comp = scans * scan_comp
                + filters * filter_comp
                + pt_reads * (planes * 3.5)
                + pt_writes * (planes * 28.0 + 256.0 * hw.simd_unpack_ns_per_elem + blocks_256 * 30.0)
                + incompat_penalty;

            let meta = (scans + filters) * (blocks_256 * 3.0) + (pt_reads + pt_writes) * (12.0 + planes);
            (mem, comp, meta)
        }

        CodecKind::BdiRandom4K => {
            // Optimized for compressed 4 KB random point reads & localized cache-line/page writes
            let mem = (scans + filters) * phys_f * eff_ns_per_byte
                + pt_reads * (1.0 * hw.bdi_random_read_ns)
                + pt_writes * (1.65 * hw.bdi_random_read_ns);
            // Sequential scans must decode 64 independent cache-line directory tags per 4 KB page
            let comp = (scans + filters) * n * (1.75 * hw.simd_unpack_ns_per_elem)
                + pt_reads * 4.5
                + pt_writes * (64.0 * 3.2) // localized 4 KB BDI re-encode
                + incompat_penalty;
            let meta = (scans + filters) * (pages_4k * 48.0) + (pt_reads + pt_writes) * 6.0;
            (mem, comp, meta)
        }

        CodecKind::FlashStreamCold => {
            let active_scans = scans + filters;
            let mem = active_scans * (pages_4k * hw.flashstream_spill_ns_per_page)
                + pt_reads * (1.15 * hw.flashstream_spill_ns_per_page)
                + pt_writes * (2.10 * hw.flashstream_spill_ns_per_page);
            let comp = active_scans * n * (1.5 * hw.simd_unpack_ns_per_elem)
                + (pt_reads + pt_writes) * 85.0
                + incompat_penalty;
            let meta = (active_scans + pt_reads + pt_writes) * 35.0; // LeaFTL learned segment lookup
            (mem, comp, meta)
        }
    };

    let t_migration_ns = estimate_migration_cost_ns(hw, profile, current_codec, codec);
    let t_total_ns = t_memory_ns + t_compute_ns + t_metadata_ns + t_migration_ns;

    CostEstimate {
        codec,
        t_memory_ns,
        t_compute_ns,
        t_metadata_ns,
        t_migration_ns,
        t_total_ns,
        physical_bytes,
    }
}

/// Evaluates and sorts all lossless candidate codecs for `profile` by ascending `t_total_ns`.
pub fn rank_codecs(
    hw: &HardwareCostParams,
    profile: &DataProfile,
    workload: &WorkloadWindow,
    current_codec: CodecKind,
) -> Vec<CostEstimate> {
    let mut estimates: Vec<CostEstimate> = candidate_codecs_for_profile(profile)
        .into_iter()
        .map(|c| estimate_codec_cost(hw, profile, workload, current_codec, c))
        .collect();
    estimates.sort_by(|a, b| a.t_total_ns.total_cmp(&b.t_total_ns));
    estimates
}
