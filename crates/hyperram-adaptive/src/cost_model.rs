// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Explicit 4-term physical + micro-architectural cost equation over all HyperRAM v2 codecs:
//!
//! $$T_{\text{total}}(c) = T_{\text{memory}}(c) + T_{\text{compute}}(c) + T_{\text{metadata}}(c) + T_{\text{migration}}(c_{\text{cur}} \to c)$$

use crate::calibrate::{HardwareCostParams, HardwareCostParamsV5};

const BLOCK_TUPLES_256: usize = 256;
const BLOCK_TUPLES_1024: usize = 1024;
const PAGE_BYTES_4K: usize = 4096;

/// Supported storage/compute representations across HyperRAM v2..v5 and FlashStream cold storage.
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
    /// HyperRAM v5 Adaptive Variable-Width PFOR (`0..=32` average/p99 block width + ZoneMap O(1) skip).
    VarWidthPfor(u8),
    /// HyperRAM v5 `FOR + Linear Slope` ($x_i = b + ((m \cdot i) \gg 10) + \Delta_i$ residual bit-packing).
    ForSlope(u8),
    /// HyperRAM v5 Strict `W^X` (`PAGE_EXECUTE_READ`) Fused Machine-Code JIT over compressed blocks.
    WxJitFused,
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
        CodecKind::VarWidthPfor(bw) => bw <= 32, // Per-block variable width + sparse (u16, u32) patches is always lossless
        CodecKind::ForSlope(bw) => bw <= 32,     // Linear trend + residual slots + sparse patches is always lossless
        CodecKind::WxJitFused => true,           // Direct fused JIT over lossless compressed blocks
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
        CodecKind::VarWidthPfor(bw) => {
            let blocks_1024 = (n + BLOCK_TUPLES_1024 - 1) / BLOCK_TUPLES_1024;
            let bw_clamped = bw.min(32) as usize;
            let payload = (n * bw_clamped + 7) / 8;
            let patch_frac = if bw >= profile.max_bit_width {
                0.0
            } else if bw >= profile.p99_bit_width {
                (profile.outlier_ratio.max(0.0) as f64).min(0.0625)
            } else {
                0.08_f64.max(profile.outlier_ratio as f64)
            };
            let patches = ((n as f64) * patch_frac).ceil() as usize * 6;
            blocks_1024 * 20 + payload + patches
        }
        CodecKind::ForSlope(bw) => {
            let blocks_1024 = (n + BLOCK_TUPLES_1024 - 1) / BLOCK_TUPLES_1024;
            let bw_clamped = bw.min(32) as usize;
            let payload = (n * bw_clamped + 7) / 8;
            let patch_frac = (profile.outlier_ratio.max(0.0) as f64).min(0.0625);
            let patches = ((n as f64) * patch_frac).ceil() as usize * 6;
            // 20B base meta + 24B SlopeBlockMeta per 1024-tuple sloped block (eliminates auxiliary columns!)
            blocks_1024 * 44 + payload + patches
        }
        CodecKind::WxJitFused => {
            let blocks_1024 = (n + BLOCK_TUPLES_1024 - 1) / BLOCK_TUPLES_1024;
            let eff_bw = profile.p99_bit_width.min(16) as usize;
            let payload = (n * eff_bw + 7) / 8;
            let patches = ((n as f64) * (profile.outlier_ratio.max(0.0) as f64)).ceil() as usize * 6;
            // Includes amortized 512B share of sealed 4 KiB PAGE_EXECUTE_READ machine-code buffer
            512 + blocks_1024 * 20 + payload + patches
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
        CodecKind::VarWidthPfor(_) | CodecKind::WxJitFused => {
            src_bytes * hw.dram_ns_per_byte + n * (0.65 * hw.simd_unpack_ns_per_elem)
        }
        CodecKind::ForSlope(_) => {
            src_bytes * hw.dram_ns_per_byte + n * (0.72 * hw.simd_unpack_ns_per_elem)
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
        CodecKind::VarWidthPfor(_) => {
            n * (0.95 * hw.simd_unpack_ns_per_elem) + dst_bytes * hw.dram_ns_per_byte
        }
        CodecKind::ForSlope(_) => {
            n * (1.05 * hw.simd_unpack_ns_per_elem) + dst_bytes * hw.dram_ns_per_byte
        }
        CodecKind::WxJitFused => {
            // Includes one-time strict W^X page allocation + machine-code emission + VirtualProtect(RX) (~18 us)
            18_000.0 + n * (0.95 * hw.simd_unpack_ns_per_elem) + dst_bytes * hw.dram_ns_per_byte
        }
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

        CodecKind::VarWidthPfor(bw) => {
            let blocks_1024 = ((profile.len + BLOCK_TUPLES_1024 - 1) / BLOCK_TUPLES_1024) as f64;
            let zone_touch = (0.12 + 1.65 * sel).clamp(0.12, 1.0);
            let mem = scans * phys_f * eff_ns_per_byte
                + filters * (phys_f * zone_touch) * eff_ns_per_byte
                + pt_reads * (0.95 * hw.bdi_random_read_ns)
                + pt_writes * (1024.0 * 3.2 * eff_ns_per_byte + hw.bdi_random_read_ns);
            let subbyte_speedup = if matches!(bw, 0 | 1 | 2 | 4 | 8) {
                0.75
            } else {
                1.05
            };
            let comp = scans * n * (subbyte_speedup * hw.algebra_ns_per_elem)
                + filters * n * (zone_touch * subbyte_speedup * hw.algebra_ns_per_elem)
                + pt_reads * 6.5
                + pt_writes * (1024.0 * 2.1 * hw.simd_unpack_ns_per_elem)
                + incompat_penalty;
            let meta = (scans + filters) * (blocks_1024 * 2.2) + (pt_reads + pt_writes) * 14.0;
            (mem, comp, meta)
        }

        CodecKind::ForSlope(_bw) => {
            let blocks_1024 = ((profile.len + BLOCK_TUPLES_1024 - 1) / BLOCK_TUPLES_1024) as f64;
            // Monotonic / sloped blocks achieve sharp ZoneMap range pruning (`O(1)` skip on disjoint ranges)!
            let zone_touch = (0.04 + 1.15 * sel).clamp(0.04, 1.0);
            let mem = scans * phys_f * eff_ns_per_byte
                + filters * (phys_f * zone_touch) * eff_ns_per_byte
                + pt_reads * (0.98 * hw.bdi_random_read_ns)
                + pt_writes * (1024.0 * 3.4 * eff_ns_per_byte + hw.bdi_random_read_ns);
            // `sum_u64` uses precomputed `trend_sum` (`0` per-element trend multiply)!
            let comp = scans * n * (0.82 * hw.algebra_ns_per_elem)
                + filters * n * (zone_touch * 0.95 * hw.algebra_ns_per_elem)
                + pt_reads * 7.5
                + pt_writes * (1024.0 * 2.3 * hw.simd_unpack_ns_per_elem)
                + incompat_penalty;
            let meta = (scans + filters) * (blocks_1024 * 2.8) + (pt_reads + pt_writes) * 16.0;
            (mem, comp, meta)
        }

        CodecKind::WxJitFused => {
            let blocks_1024 = ((profile.len + BLOCK_TUPLES_1024 - 1) / BLOCK_TUPLES_1024) as f64;
            let zone_touch = (0.10 + 1.50 * sel).clamp(0.10, 1.0);
            let mem = scans * phys_f * eff_ns_per_byte
                + filters * (phys_f * zone_touch) * eff_ns_per_byte
                + pt_reads * (1.10 * hw.bdi_random_read_ns)
                + pt_writes * (1024.0 * 3.5 * eff_ns_per_byte + 1.2 * hw.bdi_random_read_ns);
            // Fused 16-YMM / 32-ZMM `PAGE_EXECUTE_READ` machine code eliminates intermediate vector
            // materialization and interpreter dispatch (~0.58x algebra ALU cycles)!
            let comp = scans * n * (0.62 * hw.algebra_ns_per_elem)
                + filters * n * (zone_touch * 0.55 * hw.algebra_ns_per_elem)
                + pt_reads * 8.0
                + pt_writes * (1024.0 * 2.5 * hw.simd_unpack_ns_per_elem)
                + incompat_penalty;
            let meta = (scans + filters) * (blocks_1024 * 1.8) + (pt_reads + pt_writes) * 18.0;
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

// ============================================================================
// HyperRAM v5 Extended Profile (`VarWidthPfor`, `FOR-Slope`, `WxJitFused`) &
// Heterogeneous `(CPU-SIMD, UMA-iGPU, Discrete-dGPU)` RAPL Pareto Cost Model
// ============================================================================

/// Extended v5 column segment profile capturing per-1024-block variable bit-width distribution,
/// constant-block elision ratio, and outlier-immune `FOR + Linear Slope` compressibility.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DataProfileV5 {
    pub base: DataProfile,
    pub mean_varpfor_bit_width: f32,
    pub constant_block_ratio: f32,
    pub has_linear_trend: bool,
    pub sloped_block_ratio: f32,
    pub slope_p99_bit_width: u8,
}

#[inline]
fn anchor_trimmed_mean9(w: &[u32]) -> i64 {
    let mut b = [0u32; 9];
    let k = w.len().min(9);
    b[..k].copy_from_slice(&w[..k]);
    b[..k].sort_unstable();
    if k >= 7 {
        let s: u64 = b[2..k - 2].iter().map(|&v| v as u64).sum();
        (s / ((k - 4) as u64)) as i64
    } else {
        b[k / 2] as i64
    }
}

impl DataProfileV5 {
    /// Profiles `data` in a single O(N) pass across 1024-tuple blocks to detect variable-width PFOR
    /// savings and `FOR + Linear Slope` residual width collapse on monotonic/timestamp/ID columns.
    pub fn from_slice(data: &[u32]) -> Self {
        let base = DataProfile::from_slice(data);
        if data.is_empty() {
            return Self {
                base,
                mean_varpfor_bit_width: 0.0,
                constant_block_ratio: 0.0,
                has_linear_trend: false,
                sloped_block_ratio: 0.0,
                slope_p99_bit_width: 0,
            };
        }

        let mut total_blocks = 0usize;
        let mut const_blocks = 0usize;
        let mut sloped_blocks = 0usize;
        let mut sum_var_bw = 0u64;
        let mut sum_slope_bw = 0u64;

        for chunk in data.chunks(BLOCK_TUPLES_1024) {
            total_blocks += 1;
            let mut cmin = u32::MAX;
            let mut cmax = 0u32;
            for &v in chunk {
                if v < cmin {
                    cmin = v;
                }
                if v > cmax {
                    cmax = v;
                }
            }
            if cmin == cmax {
                const_blocks += 1;
                continue;
            }

            let mut hist = [0u16; 33];
            for &v in chunk {
                let d = v - cmin;
                hist[(32 - d.leading_zeros()) as usize] += 1;
            }
            let target95 = ((chunk.len() * 95) + 99) / 100;
            let mut cum = 0usize;
            let mut flat_bw = (32 - (cmax - cmin).leading_zeros()) as u8;
            for (bw, &cnt) in hist.iter().enumerate() {
                cum += cnt as usize;
                if cum >= target95 {
                    flat_bw = bw as u8;
                    break;
                }
            }
            sum_var_bw += flat_bw as u64;

            // Test 4-anchor monotonicity for `FOR + Linear Slope`:
            let n = chunk.len();
            let mut block_slope_bw = flat_bw;
            if n >= 36 {
                let ia = (n / 8).saturating_sub(4);
                let ib = (3 * n / 8).saturating_sub(4);
                let ic = (5 * n / 8).saturating_sub(4);
                let id = (7 * n / 8).saturating_sub(4).min(n - 9);
                let ya = anchor_trimmed_mean9(&chunk[ia..ia + 9]);
                let yb = anchor_trimmed_mean9(&chunk[ib..ib + 9]);
                let yc = anchor_trimmed_mean9(&chunk[ic..ic + 9]);
                let yd = anchor_trimmed_mean9(&chunk[id..id + 9]);
                let inc = ya <= yb && yb <= yc && yc <= yd && yd > ya;
                let dec = ya >= yb && yb >= yc && yc >= yd && ya > yd;
                if inc || dec {
                    let dx = (id - ia).max(1) as i64;
                    let sq10 = (((yd - ya) << 10) + (dx / 2) * (yd - ya).signum()) / dx;
                    if sq10 != 0 && sq10.abs() <= 2_000_000 {
                        let mut min_r = i64::MAX;
                        for (i, &v) in chunk.iter().enumerate() {
                            let r = (v as i64) - ((sq10 * (i as i64)) >> 10);
                            if r < min_r {
                                min_r = r;
                            }
                        }
                        if min_r >= 0 {
                            let mut shist = [0u16; 33];
                            for (i, &v) in chunk.iter().enumerate() {
                                let r = ((v as i64) - ((sq10 * (i as i64)) >> 10) - min_r) as u32;
                                shist[(32 - r.leading_zeros()) as usize] += 1;
                            }
                            let mut scum = 0usize;
                            let mut sbw = flat_bw;
                            for (bw, &cnt) in shist.iter().enumerate() {
                                scum += cnt as usize;
                                if scum >= target95 {
                                    sbw = bw as u8;
                                    break;
                                }
                            }
                            if sbw + 2 <= flat_bw {
                                sloped_blocks += 1;
                                block_slope_bw = sbw;
                            }
                        }
                    }
                }
            }
            sum_slope_bw += block_slope_bw as u64;
        }

        let tb = total_blocks.max(1) as f32;
        let mean_varpfor_bit_width = (sum_var_bw as f32) / tb;
        let slope_p99_bit_width = ((sum_slope_bw + (total_blocks as u64 / 2))
            / (total_blocks.max(1) as u64))
            .min(32) as u8;
        let sloped_block_ratio = (sloped_blocks as f32) / tb;

        Self {
            base,
            mean_varpfor_bit_width,
            constant_block_ratio: (const_blocks as f32) / tb,
            has_linear_trend: sloped_block_ratio >= 0.25,
            sloped_block_ratio,
            slope_p99_bit_width,
        }
    }
}

/// Enumerates all v5 lossless candidate codecs (including `VarWidthPfor`, `ForSlope`, and `WxJitFused`).
pub fn candidate_codecs_for_profile_v5(profile: &DataProfileV5) -> Vec<CodecKind> {
    let mut out = candidate_codecs_for_profile(&profile.base);
    let var_bw = (profile.mean_varpfor_bit_width.round() as u8)
        .min(profile.base.p99_bit_width)
        .min(32);
    out.push(CodecKind::VarWidthPfor(var_bw));
    if profile.has_linear_trend {
        out.push(CodecKind::ForSlope(profile.slope_p99_bit_width.min(32)));
    }
    out.push(CodecKind::WxJitFused);
    out
}

/// Estimates physical bytes for `codec` incorporating v5 per-1024-block variable bit-width,
/// constant-block payload elision (`constant_block_ratio`), and `sloped_block_ratio` blending.
pub fn estimate_physical_bytes_v5(codec: CodecKind, profile: &DataProfileV5) -> usize {
    let n = profile.base.len;
    if n == 0 {
        return 0;
    }
    let blocks_1024 = (n + BLOCK_TUPLES_1024 - 1) / BLOCK_TUPLES_1024;
    match codec {
        CodecKind::VarWidthPfor(bw) => {
            let cbr = (profile.constant_block_ratio as f64).clamp(0.0, 1.0);
            let eff_bw = ((profile.mean_varpfor_bit_width as f64) * (1.0 - cbr))
                .min(bw.min(32) as f64)
                .max(0.0);
            let payload = (((n as f64) * eff_bw) / 8.0).ceil() as usize;
            let patch_frac = if bw >= profile.base.max_bit_width {
                0.0
            } else if bw >= profile.base.p99_bit_width {
                (profile.base.outlier_ratio.max(0.0) as f64).min(0.0625) * (1.0 - cbr)
            } else {
                0.06_f64.max(profile.base.outlier_ratio as f64) * (1.0 - cbr)
            };
            let patches = ((n as f64) * patch_frac).ceil() as usize * 6;
            blocks_1024 * 20 + payload + patches
        }
        CodecKind::ForSlope(bw) => {
            let sr = (profile.sloped_block_ratio as f64).clamp(0.0, 1.0);
            let cbr = (profile.constant_block_ratio as f64).clamp(0.0, 1.0 - sr);
            let non_sloped_bw = (profile.mean_varpfor_bit_width as f64).max(0.0);
            let eff_bw = sr * (bw.min(32) as f64) + (1.0 - sr - cbr).max(0.0) * non_sloped_bw;
            let payload = (((n as f64) * eff_bw) / 8.0).ceil() as usize;
            let patch_frac = (profile.base.outlier_ratio.max(0.0) as f64).min(0.0625);
            let patches = ((n as f64) * patch_frac).ceil() as usize * 6;
            let slope_headers = ((blocks_1024 as f64) * (20.0 + 24.0 * sr)).ceil() as usize;
            slope_headers + payload + patches
        }
        _ => estimate_physical_bytes(codec, &profile.base),
    }
}

/// Evaluates the explicit 4-term v5 cost model using calibrated `varpfor_ns_per_elem`,
/// `wx_jit_fused_ns_per_elem`, `wx_jit_compile_ns`, `constant_block_ratio`, and `sloped_block_ratio`.
pub fn estimate_codec_cost_v5(
    hw: &HardwareCostParamsV5,
    profile: &DataProfileV5,
    workload: &WorkloadWindow,
    current_codec: CodecKind,
    codec: CodecKind,
) -> CostEstimate {
    let mut est = estimate_codec_cost(&hw.base, &profile.base, workload, current_codec, codec);
    if profile.base.len == 0 {
        return est;
    }

    let n = profile.base.len as f64;
    let scans = workload.full_scans as f64;
    let filters = workload.selective_filters as f64;
    let sel = (workload.avg_selectivity.clamp(0.0001, 1.0)) as f64;
    let pt_reads = workload.random_point_reads as f64;
    let pt_writes = workload.random_writes as f64;
    let cbr = (profile.constant_block_ratio as f64).clamp(0.0, 1.0);
    let active_frac = (1.0 - 0.85 * cbr).clamp(0.15, 1.0);

    let v5_phys = estimate_physical_bytes_v5(codec, profile);
    if est.physical_bytes > 0 && v5_phys != est.physical_bytes {
        let ratio = (v5_phys as f64) / (est.physical_bytes as f64);
        est.t_memory_ns *= ratio;
        est.physical_bytes = v5_phys;
    }

    match codec {
        CodecKind::VarWidthPfor(bw) => {
            let zone_touch = (0.12 + 1.65 * sel).clamp(0.12, 1.0);
            let subbyte_speedup = if matches!(bw, 0 | 1 | 2 | 4 | 8) {
                0.85
            } else {
                1.05
            };
            let elem_ns = hw.varpfor_ns_per_elem * subbyte_speedup * active_frac;
            est.t_compute_ns = scans * n * elem_ns
                + filters * n * (zone_touch * elem_ns)
                + pt_reads * 6.5
                + pt_writes * (1024.0 * 2.1 * hw.base.simd_unpack_ns_per_elem);
        }
        CodecKind::ForSlope(_) => {
            let sr = (profile.sloped_block_ratio as f64).clamp(0.0, 1.0);
            let zone_touch =
                sr * (0.04 + 1.15 * sel).clamp(0.04, 1.0) + (1.0 - sr) * (0.12 + 1.65 * sel).clamp(0.12, 1.0);
            let elem_ns = hw.varpfor_ns_per_elem * (0.88 * sr + 1.0 * (1.0 - sr)) * active_frac;
            est.t_compute_ns = scans * n * elem_ns
                + filters * n * (zone_touch * 1.08 * elem_ns)
                + pt_reads * 7.5
                + pt_writes * (1024.0 * 2.3 * hw.base.simd_unpack_ns_per_elem);
        }
        CodecKind::WxJitFused => {
            let zone_touch = (0.10 + 1.50 * sel).clamp(0.10, 1.0);
            let elem_ns = hw.wx_jit_fused_ns_per_elem * active_frac;
            est.t_compute_ns = scans * n * elem_ns
                + filters * n * (zone_touch * elem_ns)
                + pt_reads * 8.0
                + pt_writes * (1024.0 * 2.5 * hw.base.simd_unpack_ns_per_elem);
            if current_codec != CodecKind::WxJitFused {
                est.t_migration_ns = estimate_migration_cost_ns(
                    &hw.base,
                    &profile.base,
                    current_codec,
                    CodecKind::VarWidthPfor(profile.base.p99_bit_width),
                ) + hw.wx_jit_compile_ns;
            }
        }
        _ => {}
    }

    est.t_total_ns = est.t_memory_ns + est.t_compute_ns + est.t_metadata_ns + est.t_migration_ns;
    est
}

/// Evaluates and ranks all v5 candidate codecs (including `VarWidthPfor`, `ForSlope`, and `WxJitFused`).
pub fn rank_codecs_v5(
    hw: &HardwareCostParamsV5,
    profile: &DataProfileV5,
    workload: &WorkloadWindow,
    current_codec: CodecKind,
) -> Vec<CostEstimate> {
    let mut estimates: Vec<CostEstimate> = candidate_codecs_for_profile_v5(profile)
        .into_iter()
        .map(|c| estimate_codec_cost_v5(hw, profile, workload, current_codec, c))
        .collect();
    estimates.sort_by(|a, b| a.t_total_ns.total_cmp(&b.t_total_ns));
    estimates
}

/// Heterogeneous silicon execution target for [`HeteroCostEstimate`] and `HeteroBlockController`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeteroDevice {
    CpuSimd,
    UmaIgpu,
    DiscreteDgpu,
}

/// Multi-objective RAPL optimization target for heterogeneous block routing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HeteroObjective {
    /// Minimize wall-clock execution latency `t_exec_ns`.
    MinLatency,
    /// Minimize total system energy `e_exec_nj` (`RAPL PKG + dGPU board + PCIe DMA`).
    MinEnergy,
    /// Minimize system Energy-Delay Product `e_exec_nj * t_exec_ns` (Pareto-optimal).
    MinEdp,
    /// Minimize `e_exec_nj` subject to `t_exec_ns <= max_latency_ns`.
    SlaBoundedLatencyNs(f64),
}

/// Joint `(Time_ns, Energy_nJ, EDP)` cost estimate for `(CodecKind, HeteroDevice)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeteroCostEstimate {
    pub codec: CodecKind,
    pub device: HeteroDevice,
    pub t_exec_ns: f64,
    pub t_migration_ns: f64,
    /// Steady-state system energy in nanojoules (`1 W * 1 ns == 1 nJ`).
    pub e_exec_nj: f64,
    /// Reconfiguration / transcode / PCIe staging energy in nanojoules.
    pub e_migration_nj: f64,
    /// Steady-state Energy-Delay Product in `nJ * ns`.
    pub edp_exec: f64,
    pub physical_bytes: usize,
    pub pcie_bytes: usize,
    pub is_pareto_optimal: bool,
}

/// Evaluates `(T_ns, E_nJ, EDP)` for migrating/executing `(current_codec, current_device) -> (codec, device)`.
pub fn estimate_hetero_cost(
    hw: &HardwareCostParamsV5,
    profile: &DataProfileV5,
    workload: &WorkloadWindow,
    current_codec: CodecKind,
    current_device: HeteroDevice,
    codec: CodecKind,
    device: HeteroDevice,
) -> HeteroCostEstimate {
    let cpu_est = estimate_codec_cost_v5(hw, profile, workload, current_codec, codec);
    let phys_bytes = cpu_est.physical_bytes;
    if profile.base.len == 0 {
        return HeteroCostEstimate {
            codec,
            device,
            t_exec_ns: 0.0,
            t_migration_ns: 0.0,
            e_exec_nj: 0.0,
            e_migration_nj: 0.0,
            edp_exec: 0.0,
            physical_bytes: 0,
            pcie_bytes: 0,
            is_pareto_optimal: true,
        };
    }

    let phys_f = phys_bytes as f64;
    let scans = workload.full_scans as f64;
    let filters = workload.selective_filters as f64;
    let sel = (workload.avg_selectivity.clamp(0.0001, 1.0)) as f64;
    let pt_reads = workload.random_point_reads as f64;
    let pt_writes = workload.random_writes as f64;
    let active_ops = scans + filters;

    // Cold-tier FlashStream blocks execute via host I/O + CPU regardless of GPU target:
    let (t_exec_ns, e_exec_nj, pcie_exec_bytes) = if codec == CodecKind::FlashStreamCold {
        let t = cpu_est.t_exec_ns();
        let e = t * (hw.cpu_pkg_active_watts * 0.65);
        (t, e, 0)
    } else {
        let filter_frac = match codec {
            CodecKind::ForSlope(_) => (0.04 + 1.15 * sel).clamp(0.04, 1.0),
            CodecKind::VarWidthPfor(_) | CodecKind::WxJitFused => {
                (0.12 + 1.60 * sel).clamp(0.12, 1.0)
            }
            CodecKind::SplitPlane8_4 => (0.08 + 1.50 * sel).clamp(0.08, 0.65),
            CodecKind::BitSlice(_) => (0.15 + 1.20 * sel).clamp(0.15, 0.55),
            _ => 1.0,
        };
        let eff_scan_bytes = scans * phys_f + filters * (phys_f * filter_frac);

        match device {
            HeteroDevice::CpuSimd => {
                let mut t = cpu_est.t_exec_ns();
                if codec == CodecKind::WxJitFused {
                    // Apply calibrated v5 W^X JIT fused compute rate on CPU-SIMD:
                    let n = profile.base.len as f64;
                    let jit_comp = scans * n * hw.wx_jit_fused_ns_per_elem
                        + filters * n * (filter_frac * hw.wx_jit_fused_ns_per_elem)
                        + pt_reads * 8.0
                        + pt_writes * (1024.0 * 2.5 * hw.base.simd_unpack_ns_per_elem);
                    t = cpu_est.t_memory_ns + jit_comp + cpu_est.t_metadata_ns;
                }
                let bw_gb_s = if t > 0.0 { eff_scan_bytes / t } else { 0.0 };
                let dram_w = 0.45 + hw.dram_watts_per_gbps * bw_gb_s.min(36.0);
                // `Watts * ns == nanojoules`!
                let e = t * (hw.cpu_pkg_active_watts + dram_w);
                (t, e, 0)
            }
            HeteroDevice::UmaIgpu => {
                // UMA-iGPU excels on parallel scans via SVM zero-copy DDR4 (`0` PCIe bytes!),
                // while random point reads/writes suffer command-queue roundtrips and x86-only WxJitFused is penalized.
                let jit_incompat = if codec == CodecKind::WxJitFused {
                    2.5e6
                } else {
                    0.0
                };
                let t_gpu_scans = if active_ops > 0.0 {
                    hw.uma_igpu_dispatch_ns + eff_scan_bytes * hw.uma_igpu_ns_per_byte
                } else {
                    0.0
                };
                let t_rand = pt_reads * (hw.uma_igpu_dispatch_ns * 0.12 + hw.base.bdi_random_read_ns)
                    + pt_writes * (hw.uma_igpu_dispatch_ns * 0.25 + 4096.0 * hw.uma_igpu_ns_per_byte);
                let t = t_gpu_scans + t_rand + jit_incompat;
                let bw_gb_s = if t_gpu_scans > 0.0 {
                    eff_scan_bytes / t_gpu_scans
                } else {
                    0.0
                };
                let dram_w = 0.45 + hw.dram_watts_per_gbps * bw_gb_s.min(36.0);
                let e = t * (hw.cpu_host_idle_watts + hw.uma_igpu_active_watts + dram_w);
                (t, e, 0)
            }
            HeteroDevice::DiscreteDgpu => {
                // Once VRAM-resident on `DiscreteDgpu`, scans stream from high-bandwidth GDDR (`dgpu_vram_ns_per_byte`)
                // with only tiny scalar/result D2H readback (`64 B/op`); point mutations over PCIe are heavily penalized!
                let jit_incompat = if codec == CodecKind::WxJitFused {
                    2.5e6
                } else {
                    0.0
                };
                let d2h_bytes = (active_ops as usize) * 64 + ((pt_reads + pt_writes) as usize) * 64;
                let t_gpu_scans = if active_ops > 0.0 {
                    hw.dgpu_dispatch_ns
                        + eff_scan_bytes * hw.dgpu_vram_ns_per_byte
                        + (d2h_bytes as f64) * hw.pcie_dma_ns_per_byte
                } else {
                    0.0
                };
                let t_rand = pt_reads * (hw.dgpu_dispatch_ns * 0.35 + 64.0 * hw.pcie_dma_ns_per_byte)
                    + pt_writes * (hw.dgpu_dispatch_ns * 0.55 + 4096.0 * hw.pcie_dma_ns_per_byte);
                let t = t_gpu_scans + t_rand + jit_incompat;
                let e = t * (hw.cpu_host_idle_watts + hw.dgpu_active_watts)
                    + (d2h_bytes as f64) * 0.85;
                (t, e, d2h_bytes)
            }
        }
    };

    // Reconfiguration cost `(t_migration_ns, e_migration_nj)`:
    let mut t_mig = cpu_est.t_migration_ns;
    if current_codec != codec && codec == CodecKind::WxJitFused {
        t_mig = estimate_migration_cost_ns(
            &hw.base,
            &profile.base,
            current_codec,
            CodecKind::VarWidthPfor(profile.base.p99_bit_width),
        ) + hw.wx_jit_compile_ns;
    }
    let mut e_mig = t_mig * hw.cpu_pkg_active_watts;
    let mut pcie_mig_bytes = 0usize;

    if current_device != device || (device == HeteroDevice::DiscreteDgpu && current_codec != codec) {
        match (current_device, device) {
            (_, HeteroDevice::DiscreteDgpu) => {
                // Staging compressed block across PCIe H2D into dGPU GDDR VRAM!
                pcie_mig_bytes = phys_bytes;
                let t_pcie = phys_f * hw.pcie_dma_ns_per_byte + hw.dgpu_dispatch_ns;
                t_mig += t_pcie;
                e_mig += t_pcie * (hw.cpu_host_idle_watts + hw.dgpu_active_watts * 0.6)
                    + phys_f * 0.85;
            }
            (HeteroDevice::DiscreteDgpu, _) => {
                // D2H eviction / readback from dGPU VRAM back to host DDR4:
                let cur_phys = estimate_physical_bytes_v5(current_codec, profile);
                pcie_mig_bytes = cur_phys;
                let t_pcie = (cur_phys as f64) * hw.pcie_dma_ns_per_byte + hw.dgpu_dispatch_ns;
                t_mig += t_pcie;
                e_mig += t_pcie * (hw.cpu_host_idle_watts + hw.dgpu_active_watts * 0.5)
                    + (cur_phys as f64) * 0.85;
            }
            _ => {
                // CPU-SIMD <-> UMA-iGPU zero-copy SVM cache-coherency bind:
                t_mig += 4_500.0;
                e_mig += 4_500.0 * 4.0;
            }
        }
    }

    HeteroCostEstimate {
        codec,
        device,
        t_exec_ns,
        t_migration_ns: t_mig,
        e_exec_nj,
        e_migration_nj: e_mig,
        edp_exec: e_exec_nj * t_exec_ns,
        physical_bytes: phys_bytes,
        pcie_bytes: pcie_exec_bytes + pcie_mig_bytes,
        is_pareto_optimal: false,
    }
}

/// Evaluates all `(CodecKind, HeteroDevice)` candidates, marks the non-dominated 2D `(t_exec_ns, e_exec_nj)`
/// Pareto frontier, and sorts by `objective`.
pub fn rank_hetero_pareto(
    hw: &HardwareCostParamsV5,
    profile: &DataProfileV5,
    workload: &WorkloadWindow,
    current_codec: CodecKind,
    current_device: HeteroDevice,
    objective: HeteroObjective,
) -> Vec<HeteroCostEstimate> {
    let codecs = candidate_codecs_for_profile_v5(profile);
    let devices = [
        HeteroDevice::CpuSimd,
        HeteroDevice::UmaIgpu,
        HeteroDevice::DiscreteDgpu,
    ];
    let mut out = Vec::with_capacity(codecs.len() * devices.len());
    for &c in &codecs {
        if c == CodecKind::FlashStreamCold {
            out.push(estimate_hetero_cost(
                hw,
                profile,
                workload,
                current_codec,
                current_device,
                c,
                HeteroDevice::CpuSimd,
            ));
            continue;
        }
        for &d in &devices {
            if c == CodecKind::WxJitFused && d != HeteroDevice::CpuSimd {
                continue;
            }
            out.push(estimate_hetero_cost(
                hw,
                profile,
                workload,
                current_codec,
                current_device,
                c,
                d,
            ));
        }
    }

    // Mark 2D `(t_exec_ns, e_exec_nj)` Pareto frontier:
    const EPS: f64 = 1e-6;
    for i in 0..out.len() {
        let ti = out[i].t_exec_ns;
        let ei = out[i].e_exec_nj;
        let mut dom = false;
        for j in 0..out.len() {
            if i == j {
                continue;
            }
            let tj = out[j].t_exec_ns;
            let ej = out[j].e_exec_nj;
            if tj <= ti + EPS && ej <= ei + EPS && (tj < ti - EPS || ej < ei - EPS) {
                dom = true;
                break;
            }
        }
        out[i].is_pareto_optimal = !dom;
    }

    out.sort_by(|a, b| match objective {
        HeteroObjective::MinLatency => (a.t_exec_ns + a.t_migration_ns)
            .total_cmp(&(b.t_exec_ns + b.t_migration_ns)),
        HeteroObjective::MinEnergy => (a.e_exec_nj + a.e_migration_nj)
            .total_cmp(&(b.e_exec_nj + b.e_migration_nj)),
        HeteroObjective::MinEdp => a.edp_exec.total_cmp(&b.edp_exec),
        HeteroObjective::SlaBoundedLatencyNs(sla_ns) => {
            let fa = a.t_exec_ns <= sla_ns;
            let fb = b.t_exec_ns <= sla_ns;
            match (fa, fb) {
                (true, false) => core::cmp::Ordering::Less,
                (false, true) => core::cmp::Ordering::Greater,
                (true, true) => a.e_exec_nj.total_cmp(&b.e_exec_nj),
                (false, false) => a.t_exec_ns.total_cmp(&b.t_exec_ns),
            }
        }
    });
    out
}
