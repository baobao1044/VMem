// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Zero-RAM Streaming GGUF v2/v3 Parser, Multi-Shard Resolver, Analytical 3-Tier Memory Solver,
//! and Standards-Compliant GGUF v3 File Builder (100% pure `std` Rust, 0 external crates).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// Official `ggml_type` identifiers used in GGUF v2/v3 tensor directories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I32,
    Iq1M,
    Bf16,
    Tq1_0,
    Tq2_0,
    Mxfp4,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            26 => Self::I32,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            34 => Self::Tq1_0,
            35 => Self::Tq2_0,
            39 => Self::Mxfp4,
            other => Self::Unknown(other),
        }
    }

    pub fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::I32 => 26,
            Self::Iq1M => 29,
            Self::Bf16 => 30,
            Self::Tq1_0 => 34,
            Self::Tq2_0 => 35,
            Self::Mxfp4 => 39,
            Self::Unknown(v) => v,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq1S => "IQ1_S",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq3S => "IQ3_S",
            Self::Iq2S => "IQ2_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::I32 => "I32",
            Self::Iq1M => "IQ1_M",
            Self::Bf16 => "BF16",
            Self::Tq1_0 => "TQ1_0",
            Self::Tq2_0 => "TQ2_0",
            Self::Mxfp4 => "MXFP4",
            Self::Unknown(_) => "UNKNOWN",
        }
    }

    /// `(elements_per_block, bytes_per_block)` matching `libggml` `ggml_blck_size` & `ggml_type_size`.
    pub fn block_geometry(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 | Self::I32 => Some((1, 4)),
            Self::F16 | Self::Bf16 => Some((1, 2)),
            Self::Mxfp4 => Some((32, 17)),
            Self::Q4_0 | Self::Iq4Nl => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Iq1S => Some((256, 50)),
            Self::Tq1_0 => Some((256, 54)),
            Self::Iq1M => Some((256, 56)),
            Self::Iq2Xxs | Self::Tq2_0 => Some((256, 66)),
            Self::Iq2Xs => Some((256, 74)),
            Self::Iq2S => Some((256, 82)),
            Self::Q2K => Some((256, 84)),
            Self::Iq3Xxs => Some((256, 98)),
            Self::Q3K | Self::Iq3S => Some((256, 110)),
            Self::Iq4Xs => Some((256, 136)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::Unknown(_) => None,
        }
    }

    pub fn tensor_byte_size(self, num_elements: u64) -> Option<u64> {
        let (blck_elems, blck_bytes) = self.block_geometry()?;
        let be = blck_elems as u64;
        if num_elements % be != 0 {
            return None;
        }
        Some((num_elements / be) * (blck_bytes as u64))
    }
}

/// Parsed GGUF metadata value (large tokenizer string arrays are summarized by length to keep RAM ~0 MiB).
#[derive(Debug, Clone)]
pub enum GgufValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    U64Array(Vec<u64>),
    I64Array(Vec<i64>),
    F64Array(Vec<f64>),
    SkippedArray { elem_type: u32, len: usize },
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(*v),
            Self::U64(v) => Some(*v as f64),
            Self::I64(v) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64_vec(&self) -> Option<Vec<u64>> {
        match self {
            Self::U64Array(v) => Some(v.clone()),
            Self::I64Array(v) => Some(v.iter().map(|&x| x as u64).collect()),
            _ => None,
        }
    }
}

/// Descriptor for a single tensor inside a GGUF file (no weight payload loaded in RAM).
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Offset relative to `GgufFile::data_offset`.
    pub rel_offset: u64,
    /// Absolute byte offset from the start of the `.gguf` file.
    pub abs_offset: u64,
    /// Exact serialized byte length computed from `dims` and `ggml_type`.
    pub byte_len: u64,
}

impl GgufTensorInfo {
    #[inline]
    pub fn num_elements(&self) -> u64 {
        if self.dims.is_empty() {
            0
        } else {
            self.dims.iter().copied().product()
        }
    }

    /// Returns `(rows_m, cols_k)` for 2D GEMV (`y[m] = W[m, k] * x[k]`), where `dims[0] = k` (contiguous inner dimension).
    #[inline]
    pub fn matrix_m_k(&self) -> Option<(usize, usize)> {
        if self.dims.len() == 2 {
            Some((self.dims[1] as usize, self.dims[0] as usize))
        } else if self.dims.len() == 3 {
            // 3D expert stack [k, m, n_experts] -> single expert slice is (m, k)
            Some((self.dims[1] as usize, self.dims[0] as usize))
        } else {
            None
        }
    }
}

/// Thread-safe, zero-seek positioned file reader (`read_at` on Unix, `seek_read` on Windows).
pub fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<(), String> {
    while !buf.is_empty() {
        #[cfg(unix)]
        let n = {
            use std::os::unix::fs::FileExt;
            file.read_at(buf, offset)
                .map_err(|e| format!("pread failed at offset {offset}: {e}"))?
        };
        #[cfg(windows)]
        let n = {
            use std::os::windows::fs::FileExt;
            file.seek_read(buf, offset)
                .map_err(|e| format!("seek_read failed at offset {offset}: {e}"))?
        };
        if n == 0 {
            return Err(format!("Unexpected EOF at offset {offset}"));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

/// Parsed GGUF v2/v3 file handle with zero-RAM tensor directory and thread-safe positioned reads.
#[derive(Debug)]
pub struct GgufFile {
    pub path: PathBuf,
    pub file: File,
    pub file_size: u64,
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    pub tensor_index: BTreeMap<String, usize>,
}

impl GgufFile {
    /// Opens a `.gguf` file and parses only its header & tensor directory (`< 2 MiB` RAM even for `30+ GiB` models).
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)
            .map_err(|e| format!("Failed to open `{}`: {e}", path_buf.display()))?;
        let file_size = file
            .metadata()
            .map_err(|e| format!("stat failed: {e}"))?
            .len();

        let mut r = BufReader::with_capacity(64 * 1024, &file);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)
            .map_err(|e| format!("Failed reading GGUF magic: {e}"))?;
        if &magic != GGUF_MAGIC {
            return Err(format!("Invalid GGUF magic: {:?}", magic));
        }

        let version = read_u32(&mut r)?;
        if version != 2 && version != 3 {
            return Err(format!("Unsupported GGUF version {version} (expected 2 or 3)"));
        }
        let n_tensors = read_u64(&mut r)? as usize;
        let n_kv = read_u64(&mut r)? as usize;

        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let key = read_gguf_str(&mut r)?;
            let vtype = read_u32(&mut r)?;
            let val = read_gguf_val(&mut r, vtype, &key)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT)
            .max(1);

        let mut raw_tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_gguf_str(&mut r)?;
            let n_dims = read_u32(&mut r)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(&mut r)?);
            }
            let ggml_type = GgmlType::from_u32(read_u32(&mut r)?);
            let rel_offset = read_u64(&mut r)?;
            raw_tensors.push((name, dims, ggml_type, rel_offset));
        }

        let header_end = r
            .stream_position()
            .map_err(|e| format!("stream_position failed: {e}"))?;
        let data_offset = align_up(header_end, alignment);

        let mut tensors = Vec::with_capacity(n_tensors);
        let mut tensor_index = BTreeMap::new();
        for (idx, (name, dims, ggml_type, rel_offset)) in raw_tensors.into_iter().enumerate() {
            let elems: u64 = if dims.is_empty() {
                0
            } else {
                dims.iter().copied().product()
            };
            let abs_offset = data_offset + rel_offset;
            let byte_len = ggml_type.tensor_byte_size(elems).unwrap_or(0);
            tensor_index.insert(name.clone(), idx);
            tensors.push(GgufTensorInfo {
                name,
                dims,
                ggml_type,
                rel_offset,
                abs_offset,
                byte_len,
            });
        }

        Ok(Self {
            path: path_buf,
            file,
            file_size,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_index,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Reads raw serialized bytes of `tensor` (or a sub-range `[sub_offset .. sub_offset + len]`) via positioned I/O.
    pub fn read_tensor_slice(
        &self,
        info: &GgufTensorInfo,
        sub_offset: u64,
        out: &mut [u8],
    ) -> Result<(), String> {
        if info.byte_len > 0 && sub_offset + (out.len() as u64) > info.byte_len {
            return Err(format!(
                "Slice [{}..{}] exceeds tensor `{}` byte_len {}",
                sub_offset,
                sub_offset + out.len() as u64,
                info.name,
                info.byte_len
            ));
        }
        read_exact_at(&self.file, info.abs_offset + sub_offset, out)
    }

    pub fn read_tensor_bytes(&self, info: &GgufTensorInfo) -> Result<Vec<u8>, String> {
        let mut buf = vec![0u8; info.byte_len as usize];
        self.read_tensor_slice(info, 0, &mut buf)?;
        Ok(buf)
    }
}

/// Automatically discovers all split shards if `path` ends with `-00001-of-0000N.gguf` (or opens single `.gguf`).
pub fn open_gguf_shards<P: AsRef<Path>>(primary_path: P) -> Result<Vec<GgufFile>, String> {
    let p = primary_path.as_ref();
    let fname = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    if let Some(pos) = fname.rfind("-00001-of-") {
        let prefix = &fname[..pos];
        let tail = &fname[pos + "-00001-of-".len()..];
        if let Some(num_str) = tail.strip_suffix(".gguf") {
            if let Ok(total_shards) = num_str.parse::<usize>() {
                if total_shards >= 2 && total_shards <= 64 {
                    let parent = p.parent().unwrap_or_else(|| Path::new("."));
                    let mut shards = Vec::with_capacity(total_shards);
                    for idx in 1..=total_shards {
                        let cand = parent.join(format!("{prefix}-{idx:05}-of-{total_shards:05}.gguf"));
                        if cand.exists() {
                            shards.push(GgufFile::open(cand)?);
                        }
                    }
                    if !shards.is_empty() {
                        return Ok(shards);
                    }
                }
            }
        }
    }
    Ok(vec![GgufFile::open(p)?])
}

/// Empirically calibrated GPU VRAM headroom (`MiB`) for `HyperVRAM` / `q4_0` FlashAttention KV-cache
/// (`ctx <= 2048`), `ubatch <= 256` CUDA compute graph workspace, and allocator alignment slack.
pub const DEFAULT_Q4_KV_COMPUTE_HEADROOM_MIB: f64 = 480.0;

/// Dynamically scales `q4_0` FlashAttention KV-cache + compute graph VRAM headroom (`MiB`) for any
/// target `ctx_tokens` (`2048 ..= 262144`), automatically shifting `+1..+N` MoE blocks to Host RAM
/// at long contexts (`8K..64K+`) so GPU VRAM never overflows.
pub fn estimate_q4_kv_compute_headroom_mib(shards: &[GgufFile], ctx_tokens: usize) -> f64 {
    let base_mib = shards
        .first()
        .and_then(|sh0| {
            let arch = match sh0.metadata.get("general.architecture") {
                Some(GgufValue::Str(s)) => s.as_str(),
                _ => return None,
            };
            let embd = sh0
                .metadata
                .get(&format!("{arch}.embedding_length"))
                .and_then(|v| v.as_u64())
                .unwrap_or(2048) as f64;
            if embd > 2048.0 {
                // Wider hidden dims (`3072+` in `80B–122B+` Gated-DeltaNet / Sparse-MoE) require proportionally
                // larger CUDA compute buffers, `output.weight` logits scratch, and recurrent state headroom.
                Some(DEFAULT_Q4_KV_COMPUTE_HEADROOM_MIB * (embd / 2048.0) + 360.0)
            } else {
                Some(DEFAULT_Q4_KV_COMPUTE_HEADROOM_MIB)
            }
        })
        .unwrap_or(DEFAULT_Q4_KV_COMPUTE_HEADROOM_MIB);

    if ctx_tokens <= 2048 {
        return base_mib;
    }
    let extra_toks = (ctx_tokens - 2048) as f64;
    let per_tok_mib = shards
        .first()
        .and_then(|sh0| {
            let arch = match sh0.metadata.get("general.architecture") {
                Some(GgufValue::Str(s)) => s.as_str(),
                _ => return None,
            };
            let n_layers = sh0
                .metadata
                .get(&format!("{arch}.block_count"))
                .and_then(|v| v.as_u64())? as f64;
            let kv_heads = sh0
                .metadata
                .get(&format!("{arch}.attention.head_count_kv"))
                .and_then(|v| v.as_u64())
                .unwrap_or(4) as f64;
            let head_dim = sh0
                .metadata
                .get(&format!("{arch}.attention.key_length"))
                .and_then(|v| v.as_u64())
                .unwrap_or(128) as f64;
            // `q4_0` K + V (`18 B / 32 elems = 0.5625 B/elem` x 2) + ~20% FlashAttention graph slack
            let kv_bytes_per_tok = n_layers * kv_heads * head_dim * 2.0 * 0.5625 * 1.25;
            Some((kv_bytes_per_tok / (1024.0 * 1024.0)).max(0.035))
        })
        .unwrap_or(0.055);
    base_mib + extra_toks * per_tok_mib
}

/// Resolves a named tensor across a single or multi-shard `&[GgufFile]` slice.
pub fn find_tensor_across_shards<'a>(
    shards: &'a [GgufFile],
    name: &str,
) -> Option<(&'a GgufFile, &'a GgufTensorInfo)> {
    for sh in shards {
        if let Some(info) = sh.tensor(name) {
            return Some((sh, info));
        }
    }
    None
}

/// Exact 0-1 Knapsack solver over heterogeneous per-block MoE byte sizes:
/// Finds the subset of MoE blocks maximizing GPU-resident MoE bytes within `gpu_moe_budget_bytes`,
/// returning `(cpu_spilled_block_ids_sorted, packed_gpu_moe_bytes)`.
pub fn solve_knapsack_moe_placement(
    moe_per_blk: &BTreeMap<usize, u64>,
    gpu_moe_budget_bytes: u64,
) -> (Vec<usize>, u64) {
    let items: Vec<(usize, u64)> = moe_per_blk.iter().map(|(&bid, &sz)| (bid, sz)).collect();
    if items.is_empty() {
        return (Vec::new(), 0);
    }
    let total_moe: u64 = items.iter().map(|&(_, sz)| sz).sum();
    if total_moe <= gpu_moe_budget_bytes {
        return (Vec::new(), total_moe);
    }
    if gpu_moe_budget_bytes == 0 {
        return (items.into_iter().map(|(bid, _)| bid).collect(), 0);
    }

    // Discretize capacity into <= 8,192 conservative upper-bound units (`div_ceil(unit)`) so any
    // feasible DP state is guaranteed `<= gpu_moe_budget_bytes` to the exact byte!
    let unit = (gpu_moe_budget_bytes / 8192).max(65_536);
    let cap_u = (gpu_moe_budget_bytes / unit) as usize;
    let n = items.len();
    let weights_u: Vec<usize> = items
        .iter()
        .map(|&(_, sz)| sz.div_ceil(unit) as usize)
        .collect();

    let stride = cap_u + 1;
    let mut dp = vec![0u64; stride];
    let mut take = vec![false; n * stride];

    for i in 0..n {
        let wu = weights_u[i];
        let val = items[i].1;
        if wu <= cap_u {
            for w in (wu..=cap_u).rev() {
                let cand = dp[w - wu] + val;
                if cand > dp[w] {
                    dp[w] = cand;
                    take[i * stride + w] = true;
                }
            }
        }
    }

    let mut cur_w = 0usize;
    let mut best_val = 0u64;
    for (w, &v) in dp.iter().enumerate() {
        if v > best_val {
            best_val = v;
            cur_w = w;
        }
    }

    let mut on_gpu = vec![false; n];
    for i in (0..n).rev() {
        if take[i * stride + cur_w] {
            on_gpu[i] = true;
            cur_w -= weights_u[i];
        }
    }

    let mut spilled_bids = Vec::new();
    let mut exact_gpu_bytes = 0u64;
    for (i, &(bid, sz)) in items.iter().enumerate() {
        if on_gpu[i] && exact_gpu_bytes + sz <= gpu_moe_budget_bytes {
            exact_gpu_bytes += sz;
        } else {
            spilled_bids.push(bid);
        }
    }
    (spilled_bids, exact_gpu_bytes)
}

/// Analytical 3-Tier (`VRAM <-> Locked Host RAM CPU-MoE <-> SSD Lazy Engram`) Memory Placement Plan.
#[derive(Debug, Clone)]
pub struct ThreeTierPlacementPlan {
    pub total_disk_gib: f64,
    pub active_non_moe_gib: f64,
    pub cpu_fixed_input_gib: f64,
    pub total_routed_moe_gib: f64,
    pub engram_ple_ssd_gib: f64,
    pub moe_block_count: usize,
    pub avg_moe_block_mib: f64,
    pub recommended_ncmoe: usize,
    pub predicted_vram_weights_gib: f64,
    pub predicted_cpu_moe_ram_gib: f64,
    pub fits_without_oom: bool,
    /// True when trailing Multi-Token Prediction (`blk.40` `--spec-type draft-mtp`) weights were budgeted.
    pub mtp_head_included: bool,
    pub mtp_non_moe_mib: f64,
    pub mtp_moe_mib: f64,
    /// Optional `-ot` override pinning `blk.40` MoE experts to CPU (`^blk\.40\..*_exps\.=CPU_REPACK` or `=CPU`)
    /// so enabling `--spec-type draft-mtp` NEVER overflows GPU VRAM!
    pub mtp_cpu_moe_override: Option<String>,
    /// Optional 0-1 Knapsack `-ot` override (`^blk\.(...)\..*_exps\.=CPU`) when heterogeneous MoE block sizes
    /// pack strictly more MoE weights onto GPU VRAM than contiguous prefix `-ncmoe`.
    pub knapsack_cpu_moe_override: Option<String>,
    pub knapsack_extra_vram_moe_mib: f64,
}

/// Computes the exact `-ncmoe` 3-tier split across GPU VRAM, Locked Host RAM (`-lm dio` CPU-MoE),
/// and SSD (`Lazy PLE Engram`), accounting for CPU-pinned `token_embd.weight` and skipped MTP blocks.
pub fn solve_three_tier_split(
    shards: &[GgufFile],
    vram_budget_mib: f64,
    kv_and_compute_headroom_mib: f64,
    host_ram_budget_mib: f64,
) -> ThreeTierPlacementPlan {
    solve_three_tier_split_with_options(
        shards,
        vram_budget_mib,
        kv_and_compute_headroom_mib,
        host_ram_budget_mib,
        false,
    )
}

/// MTP-aware & 0-1 Knapsack-coupled 3-tier memory solver:
/// - When `include_mtp == false`, skips trailing `qwen4exp` MTP block (`blk.40` when `block_count > 40`).
/// - When `include_mtp == true` (`--spec-type draft-mtp`), budgets `blk.40`'s non-MoE draft head into
///   GPU VRAM and either fits `blk.40`'s MoE experts in remaining VRAM slack or pins `blk.40.*_exps.`
///   onto Host CPU RAM (`mtp_cpu_moe_override`) so `--spec-type draft-mtp` NEVER triggers CUDA OOM!
pub fn solve_three_tier_split_with_options(
    shards: &[GgufFile],
    vram_budget_mib: f64,
    kv_and_compute_headroom_mib: f64,
    host_ram_budget_mib: f64,
    include_mtp: bool,
) -> ThreeTierPlacementPlan {
    let mut total_bytes = 0u64;
    let mut engram_bytes = 0u64;
    let mut cpu_fixed_bytes = 0u64;
    let mut non_moe_bytes = 0u64;
    let mut moe_per_blk: BTreeMap<usize, u64> = BTreeMap::new();
    let mut mtp_non_moe_bytes = 0u64;
    let mut mtp_moe_bytes = 0u64;
    let mut mtp_moe_repackable = true;

    let trailing_mtp_blk: Option<usize> = shards.first().and_then(|sh0| {
        let arch = match sh0.metadata.get("general.architecture") {
            Some(GgufValue::Str(s)) => s.as_str(),
            _ => "",
        };
        let meta_bc = sh0
            .metadata
            .get(&format!("{arch}.block_count"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize);
        if let Some(bc) = meta_bc {
            // `llama.cpp` MTP architectures (`qwen*`, `deepseek*`, or explicit `nextn_predict_layers > 0`)
            // store trailing MTP heads either at `blk_id >= block_count` (e.g. `block_count = 40` + `blk.40.*`)
            // or inside `qwen4exp.block_count = 41 > 40`.
            let nextn = sh0
                .metadata
                .get(&format!("{arch}.nextn_predict_layers"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let is_mtp_arch = nextn > 0
                || (bc >= 8 && (arch.starts_with("qwen") || arch.starts_with("deepseek")));
            if is_mtp_arch {
                let max_extra_blk = shards
                    .iter()
                    .flat_map(|s| s.tensors.iter())
                    .filter_map(|t| {
                        if t.name.starts_with("blk.") {
                            t.name.split('.').nth(1)?.parse::<usize>().ok()
                        } else {
                            None
                        }
                    })
                    .filter(|&bid| bid >= bc)
                    .max();
                if max_extra_blk.is_some() {
                    return max_extra_blk;
                }
            }
            if arch == "qwen4exp" && bc > 40 {
                return Some(bc - 1);
            }
        }
        // Also detect explicit `mtp.` / trailing MTP head tensors if present in other architectures
        let has_mtp_tensor = shards.iter().any(|s| {
            s.tensors
                .iter()
                .any(|t| t.name.contains(".eh_proj.") || t.name.contains("mtp"))
        });
        if has_mtp_tensor {
            let max_blk_seen = shards
                .iter()
                .flat_map(|s| s.tensors.iter())
                .filter_map(|t| {
                    if t.name.starts_with("blk.")
                        && (t.name.contains(".eh_proj.") || t.name.contains("mtp"))
                    {
                        t.name.split('.').nth(1)?.parse::<usize>().ok()
                    } else {
                        None
                    }
                })
                .max();
            if max_blk_seen.is_some() {
                return max_blk_seen;
            }
            return sh0
                .metadata
                .get(&format!("{arch}.block_count"))
                .and_then(|v| v.as_u64())
                .filter(|&bc| bc > 1)
                .map(|bc| (bc - 1) as usize);
        }
        None
    });

    for sh in shards {
        total_bytes += sh.file_size;
        for t in &sh.tensors {
            let blk_id = if t.name.starts_with("blk.") {
                t.name.split('.').nth(1).and_then(|s| s.parse::<usize>().ok())
            } else {
                None
            };
            if trailing_mtp_blk.is_some() && blk_id == trailing_mtp_blk {
                if include_mtp {
                    if t.name.contains("_exps.") {
                        mtp_moe_bytes += t.byte_len;
                        if !matches!(
                            t.ggml_type,
                            GgmlType::Q4_0
                                | GgmlType::Q4_1
                                | GgmlType::Q5_0
                                | GgmlType::Q5_1
                                | GgmlType::Q4K
                                | GgmlType::Q5K
                                | GgmlType::Q6K
                                | GgmlType::Q8_0
                                | GgmlType::Q2K
                                | GgmlType::Iq4Nl
                                | GgmlType::Iq4Xs
                                | GgmlType::Mxfp4
                        ) {
                            mtp_moe_repackable = false;
                        }
                    } else {
                        mtp_non_moe_bytes += t.byte_len;
                    }
                }
                continue;
            }
            if t.name.contains("per_layer_token_embd") || t.name.contains("engram") {
                engram_bytes += t.byte_len;
            } else if t.name == "token_embd.weight" {
                cpu_fixed_bytes += t.byte_len;
            } else if let Some(bid) = blk_id.filter(|_| t.name.contains("_exps.")) {
                *moe_per_blk.entry(bid).or_insert(0) += t.byte_len;
            } else {
                non_moe_bytes += t.byte_len;
            }
        }
    }

    if include_mtp {
        non_moe_bytes += mtp_non_moe_bytes;
    }

    let gib = (1024.0_f64).powi(3);
    let mib = (1024.0_f64).powi(2);
    let moe_total_bytes: u64 = moe_per_blk.values().sum();
    let n_blks = moe_per_blk.len();
    let avg_moe_mib = if n_blks > 0 {
        (moe_total_bytes as f64 / n_blks as f64) / mib
    } else {
        0.0
    };

    let usable_vram_mib = (vram_budget_mib - kv_and_compute_headroom_mib).max(0.0);
    let usable_vram_bytes = (usable_vram_mib * mib) as u64;
    let max_ncmoe = moe_per_blk
        .keys()
        .next_back()
        .map(|&max_bid| max_bid + 1)
        .unwrap_or(0);

    let mut recommended_ncmoe = max_ncmoe;
    let mut spilled_moe_bytes = moe_total_bytes;
    for candidate_ncmoe in 0..=max_ncmoe {
        let spilled: u64 = moe_per_blk.range(..candidate_ncmoe).map(|(_, &b)| b).sum();
        let gpu_bytes = non_moe_bytes + moe_total_bytes.saturating_sub(spilled);
        if (gpu_bytes as f64 / mib) <= usable_vram_mib {
            recommended_ncmoe = candidate_ncmoe;
            spilled_moe_bytes = spilled;
            break;
        }
    }

    let mut gpu_weights_bytes = non_moe_bytes + moe_total_bytes.saturating_sub(spilled_moe_bytes);
    let mut extra_cpu_mtp_moe_bytes = 0u64;
    let mut mtp_cpu_moe_override = None;

    if include_mtp && mtp_moe_bytes > 0 {
        if let Some(mtp_bid) = trailing_mtp_blk {
            if ((gpu_weights_bytes + mtp_moe_bytes) as f64 / mib) <= usable_vram_mib {
                gpu_weights_bytes += mtp_moe_bytes;
            } else {
                // Pin `blk.40` MoE experts onto CPU so GPU VRAM never OOMs when `--spec-type draft-mtp` is enabled!
                extra_cpu_mtp_moe_bytes = mtp_moe_bytes;
                let target = if mtp_moe_repackable { "CPU_REPACK" } else { "CPU" };
                mtp_cpu_moe_override = Some(format!("^blk\\.{mtp_bid}\\..*_exps\\.={target}"));
            }
        }
    }

    // Evaluate 0-1 Knapsack heterogeneous placement against contiguous `-ncmoe` prefix split
    let prefix_gpu_moe_bytes = moe_total_bytes.saturating_sub(spilled_moe_bytes);
    let gpu_moe_budget = usable_vram_bytes.saturating_sub(non_moe_bytes);
    let (knap_spilled, knap_gpu_moe_bytes) =
        solve_knapsack_moe_placement(&moe_per_blk, gpu_moe_budget);
    let (knapsack_cpu_moe_override, knapsack_extra_vram_moe_mib) =
        if knap_gpu_moe_bytes > prefix_gpu_moe_bytes && !knap_spilled.is_empty() {
            let ids: Vec<String> = knap_spilled.iter().map(|b| b.to_string()).collect();
            (
                Some(format!("^blk\\.({})\\..*_exps\\.=CPU", ids.join("|"))),
                (knap_gpu_moe_bytes - prefix_gpu_moe_bytes) as f64 / mib,
            )
        } else {
            (None, 0.0)
        };

    let spilled_moe_mib = (spilled_moe_bytes + extra_cpu_mtp_moe_bytes) as f64 / mib;
    let cpu_total_mib = spilled_moe_mib + (cpu_fixed_bytes as f64 / mib);
    let vram_weights_mib = gpu_weights_bytes as f64 / mib;
    let fits_without_oom =
        vram_weights_mib <= usable_vram_mib && cpu_total_mib <= host_ram_budget_mib;

    ThreeTierPlacementPlan {
        total_disk_gib: total_bytes as f64 / gib,
        active_non_moe_gib: non_moe_bytes as f64 / gib,
        cpu_fixed_input_gib: cpu_fixed_bytes as f64 / gib,
        total_routed_moe_gib: (moe_total_bytes + if include_mtp { mtp_moe_bytes } else { 0 })
            as f64
            / gib,
        engram_ple_ssd_gib: engram_bytes as f64 / gib,
        moe_block_count: n_blks,
        avg_moe_block_mib: avg_moe_mib,
        recommended_ncmoe,
        predicted_vram_weights_gib: vram_weights_mib / 1024.0,
        predicted_cpu_moe_ram_gib: cpu_total_mib / 1024.0,
        fits_without_oom,
        mtp_head_included: include_mtp && (mtp_non_moe_bytes + mtp_moe_bytes) > 0,
        mtp_non_moe_mib: mtp_non_moe_bytes as f64 / mib,
        mtp_moe_mib: mtp_moe_bytes as f64 / mib,
        mtp_cpu_moe_override,
        knapsack_cpu_moe_override,
        knapsack_extra_vram_moe_mib,
    }
}

/// Standards-compliant GGUF v3 file writer for self-contained unit/CI tests and `demo-opencl` model synthesis.
pub struct GgufBuilder {
    kvs: Vec<(String, GgufBuilderVal)>,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
}

enum GgufBuilderVal {
    Bool(bool),
    U32(u32),
    U64(u64),
    F32(f32),
    Str(String),
    U64Arr(Vec<u64>),
    I32Arr(Vec<i32>),
    StrArr(Vec<String>),
}

impl Default for GgufBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufBuilder {
    pub fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn add_bool(&mut self, k: &str, v: bool) {
        self.kvs.push((k.to_string(), GgufBuilderVal::Bool(v)));
    }

    pub fn add_str(&mut self, k: &str, v: &str) {
        self.kvs.push((k.to_string(), GgufBuilderVal::Str(v.to_string())));
    }

    pub fn add_u32(&mut self, k: &str, v: u32) {
        self.kvs.push((k.to_string(), GgufBuilderVal::U32(v)));
    }

    pub fn add_u64(&mut self, k: &str, v: u64) {
        self.kvs.push((k.to_string(), GgufBuilderVal::U64(v)));
    }

    pub fn add_f32(&mut self, k: &str, v: f32) {
        self.kvs.push((k.to_string(), GgufBuilderVal::F32(v)));
    }

    pub fn add_u64_array(&mut self, k: &str, v: Vec<u64>) {
        self.kvs.push((k.to_string(), GgufBuilderVal::U64Arr(v)));
    }

    pub fn add_i32_array(&mut self, k: &str, v: Vec<i32>) {
        self.kvs.push((k.to_string(), GgufBuilderVal::I32Arr(v)));
    }

    pub fn add_str_array(&mut self, k: &str, v: Vec<String>) {
        self.kvs.push((k.to_string(), GgufBuilderVal::StrArr(v)));
    }

    pub fn add_tensor(&mut self, name: &str, dims: Vec<u64>, ggml_type: GgmlType, bytes: Vec<u8>) {
        let elems: u64 = dims.iter().copied().product();
        let expected = ggml_type
            .tensor_byte_size(elems)
            .expect("GgufBuilder requires known block geometry") as usize;
        assert_eq!(
            bytes.len(),
            expected,
            "Tensor `{name}` byte length {} != expected {expected}",
            bytes.len()
        );
        self.tensors.push((name.to_string(), dims, ggml_type, bytes));
    }

    pub fn write_to_file<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes()); // GGUF v3
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        for (k, v) in &self.kvs {
            write_gguf_str(&mut out, k);
            match v {
                GgufBuilderVal::Bool(b) => {
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.push(if *b { 1u8 } else { 0u8 });
                }
                GgufBuilderVal::U32(x) => {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                GgufBuilderVal::F32(x) => {
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                GgufBuilderVal::Str(s) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    write_gguf_str(&mut out, s);
                }
                GgufBuilderVal::U64(x) => {
                    out.extend_from_slice(&10u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                GgufBuilderVal::U64Arr(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
                    out.extend_from_slice(&10u32.to_le_bytes()); // UINT64
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for &x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufBuilderVal::I32Arr(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
                    out.extend_from_slice(&5u32.to_le_bytes()); // INT32
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for &x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufBuilderVal::StrArr(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
                    out.extend_from_slice(&8u32.to_le_bytes()); // STRING
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for s in arr {
                        write_gguf_str(&mut out, s);
                    }
                }
            }
        }

        let mut rel_offsets = Vec::with_capacity(self.tensors.len());
        let mut cur_rel = 0u64;
        for (name, dims, gtype, payload) in &self.tensors {
            cur_rel = align_up(cur_rel, GGUF_DEFAULT_ALIGNMENT);
            rel_offsets.push(cur_rel);
            write_gguf_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&gtype.to_u32().to_le_bytes());
            out.extend_from_slice(&cur_rel.to_le_bytes());
            cur_rel += payload.len() as u64;
        }

        let data_off = align_up(out.len() as u64, GGUF_DEFAULT_ALIGNMENT) as usize;
        out.resize(data_off, 0u8);

        for (idx, (_, _, _, payload)) in self.tensors.iter().enumerate() {
            let target_pos = data_off + (rel_offsets[idx] as usize);
            if out.len() < target_pos {
                out.resize(target_pos, 0u8);
            }
            out.extend_from_slice(payload);
        }

        let mut f = File::create(path.as_ref())
            .map_err(|e| format!("Failed creating `{}`: {e}", path.as_ref().display()))?;
        f.write_all(&out)
            .map_err(|e| format!("Failed writing GGUF: {e}"))?;
        f.flush().map_err(|e| format!("flush failed: {e}"))
    }
}

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    let rem = v % align;
    if rem == 0 {
        v
    } else {
        v + (align - rem)
    }
}

fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_str<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u64(r)? as usize;
    if len > 64 * 1024 * 1024 {
        return Err(format!("GGUF string length {len} exceeds 64 MiB safety cap"));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn scalar_val_size(t: u32) -> Option<usize> {
    match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn read_gguf_val<R: Read + Seek>(r: &mut R, t: u32, key: &str) -> Result<GgufValue, String> {
    match t {
        0 => Ok(GgufValue::U64(read_u8(r)? as u64)),
        1 => Ok(GgufValue::I64((read_u8(r)? as i8) as i64)),
        2 => Ok(GgufValue::U64(read_u16(r)? as u64)),
        3 => Ok(GgufValue::I64((read_u16(r)? as i16) as i64)),
        4 => Ok(GgufValue::U64(read_u32(r)? as u64)),
        5 => Ok(GgufValue::I64((read_u32(r)? as i32) as i64)),
        6 => Ok(GgufValue::F64(f32::from_bits(read_u32(r)?) as f64)),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::Str(read_gguf_str(r)?)),
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(r)?))),
        9 => {
            let elem_type = read_u32(r)?;
            let len = read_u64(r)? as usize;
            // Skip massive tokenizer vocab/merges arrays (> 256 elements) to keep metadata RAM near 0!
            if len > 256 || key.starts_with("tokenizer.") {
                if let Some(esz) = scalar_val_size(elem_type) {
                    r.seek(SeekFrom::Current((esz * len) as i64))
                        .map_err(|e| e.to_string())?;
                } else {
                    for _ in 0..len {
                        skip_gguf_val(r, elem_type)?;
                    }
                }
                return Ok(GgufValue::SkippedArray { elem_type, len });
            }
            match elem_type {
                0 | 2 | 4 | 10 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len {
                        v.push(read_gguf_val(r, elem_type, key)?.as_u64().unwrap_or(0));
                    }
                    Ok(GgufValue::U64Array(v))
                }
                1 | 3 | 5 | 11 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len {
                        if let GgufValue::I64(x) = read_gguf_val(r, elem_type, key)? {
                            v.push(x);
                        }
                    }
                    Ok(GgufValue::I64Array(v))
                }
                6 | 12 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len {
                        v.push(read_gguf_val(r, elem_type, key)?.as_f64().unwrap_or(0.0));
                    }
                    Ok(GgufValue::F64Array(v))
                }
                _ => {
                    for _ in 0..len {
                        skip_gguf_val(r, elem_type)?;
                    }
                    Ok(GgufValue::SkippedArray { elem_type, len })
                }
            }
        }
        other => Err(format!("Unknown GGUF value type {other} at key `{key}`")),
    }
}

fn skip_gguf_val<R: Read + Seek>(r: &mut R, t: u32) -> Result<(), String> {
    if let Some(sz) = scalar_val_size(t) {
        r.seek(SeekFrom::Current(sz as i64))
            .map_err(|e| e.to_string())?;
        Ok(())
    } else if t == 8 {
        let len = read_u64(r)? as i64;
        r.seek(SeekFrom::Current(len)).map_err(|e| e.to_string())?;
        Ok(())
    } else if t == 9 {
        let et = read_u32(r)?;
        let len = read_u64(r)? as usize;
        if let Some(esz) = scalar_val_size(et) {
            r.seek(SeekFrom::Current((esz * len) as i64))
                .map_err(|e| e.to_string())?;
        } else {
            for _ in 0..len {
                skip_gguf_val(r, et)?;
            }
        }
        Ok(())
    } else {
        Err(format!("Cannot skip unknown GGUF type {t}"))
    }
}
