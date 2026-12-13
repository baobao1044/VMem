# VMem v5.0.0 — Independent Competitive Validation Results (`RESULTS_REPORT.md`)

This report records the **verbatim, unedited measurements** from running [`run_independent_validation.py`](run_independent_validation.py) against **unmodified upstream SOTA packages installed from PyPI** across two independent environments:
1. **Google Colab GPU Runtime (`eb7093a`)**: `NVIDIA Tesla T4 (15,360 MiB GDDR6)` + `Intel(R) Xeon(R) CPU @ 2.00GHz` (`2` vCPUs, `12.67 GiB` RAM, `Linux 6.6.159+ x86_64`) — `duckdb 1.3.2`, `pyarrow 23.0.1`, `faiss-cpu 1.16.1`, `zstandard 0.25.0`, `lz4 4.4.5`, `blosc2 4.17.0`, `PyTorch 2.14.1+cu130 (CUDA 13.0)`.
2. **GitHub Actions Azure Runner (`#49068955928`)**: `INTEL(R) XEON(R) PLATINUM 8573C` (`4` vCPUs, `15.61 GiB` RAM, `Linux 7.0.0-1020-azure x86_64`) — `duckdb 2.0.1`, `pyarrow 26.0.1`, `faiss-cpu 1.16.1`, `zstandard 0.26.0`, `lz4 4.4.5`, `blosc2 4.17.0`.

All datasets were verified byte-for-byte via `SHA-256`, `f64` queries matched within `< 1e-7` relative error, `COUNT`/`SUM`/`GROUP BY` integer queries matched `100%` exactly, and `faiss.IndexFlatL2`/`IndexFlatIP` matched exported ground truth at `Recall@10 >= 0.999`.

---

## 1. Environment A — Google Colab (`NVIDIA Tesla T4 15 GiB` + `Intel Xeon 2 vCPU`)

### Arena 1: Upstream `DuckDB 1.3.2` (Native `ALP` / `Dictionary` / `BitPacking`) & `PyArrow 23.0.1` Parquet

`PRAGMA storage_info` confirmed DuckDB natively compressed `alp_t.price_f64` with `ALP`, `fsst_t.url` with `Dictionary` (`lat` with `BitPacking`), and `cb_t` integer columns with `BitPacking`.

- **Footprint (`MiB`):**
  - `ALP 4M f64` (`30.52 MiB` logical): **`VMem` `2.44 MiB`** vs. `Parquet-ZSTD` `7.09 MiB` (**`2.91x` smaller**).
  - `FSST 2M URLs` (`91.04 MiB` logical): **`VMem` `1.91 MiB`** vs. `Parquet-ZSTD` `4.34 MiB` (**`2.27x` smaller**).
  - `ClickBench 4M` (`95.37 MiB` logical): `VMem` `29.48 MiB` in-memory executable vs. `Parquet-ZSTD` `20.23 MiB` disk-only (`DuckDB` `.duckdb` total across all 3 tables: `89.51 MiB`).

| Query | VMem 1T (ms) | DuckDB-Mem 1T (ms) | **1T Speedup** | VMem 2T (ms) | DuckDB-Mem 2T (ms) | DuckDB-Disk 2T (ms) | **2T Speedup (Mem / Disk)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ALP-Q1` (`SUM(price_f64)`) | 0.152 | 8.136 | **53.35x** | 0.172 | 5.266 | 12.546 | **30.58x / 72.86x** |
| `ALP-Q2` (`COUNT BETWEEN`) | 0.262 | 16.879 | **64.42x** | 0.776 | 16.816 | 33.193 | **21.67x / 42.77x** |
| `ALP-Q3` (`COUNT + SUM BETWEEN`) | 0.324 | 17.899 | **55.33x** | 0.394 | 17.453 | 30.928 | **44.33x / 78.56x** |
| `FSST-Q1` (`COUNT WHERE url = ...`) | 0.063 | 17.431 | **275.81x** | 0.071 | 13.062 | 9.172 | **183.71x / 129.01x** |
| `FSST-Q2` (`COUNT WHERE url LIKE ...`) | 0.036 | 51.763 | **1,425.99x** | 0.036 | 37.827 | 53.665 | **1,050.75x / 1,490.69x** |
| `FSST-Q3` (`GROUP BY url WHERE lat>=900`) | 6.161 | 70.097 | **11.38x** | 7.806 | 68.952 | 23.302 | **8.83x / 2.99x** |
| `CB-Q1` (`COUNT AdvEngineID != 0`) | 0.108 | 10.210 | **94.88x** | 0.114 | 10.383 | 13.589 | **90.84x / 118.89x** |
| `CB-Q2` (`SUM(AdvEngineID, ResWidth)`) | 0.461 | 26.004 | **56.37x** | 0.347 | 25.300 | 26.585 | **72.93x / 76.64x** |
| `CB-Q3` (`GROUP BY RegionID`) | 9.417 | 36.567 | **3.88x** | 11.051 | 37.799 | 57.385 | **3.42x / 5.19x** |
| `CB-Q4` (`FILTER + DOT(Load, Weight)`) | 0.629 | 59.592 | **94.74x** | 0.618 | 30.250 | 29.634 | **48.93x / 47.94x** |

### Arena 2: Upstream Meta `FAISS 1.16.1` (`faiss-cpu`) vs `VMem HyperVectorV4` (`16,384 x 128d`)

| Metric | Config | FAISS R@10 | FAISS 1T QPS | FAISS 2T QPS | VMem V4 R@10 | VMem V4 1T QPS | VMem V4 2T QPS | **1T / 2T Speedup** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `L2` | `IVF64,SQ8` `nprobe=1` | 0.9319 | 86,714 | 115,139 | 0.8981 | 67,136 | 15,621 | **0.77x / 0.14x** *(2-vCPU MT overhead)* |
| `L2` | `IVF64,SQ8` `nprobe=4` | 0.9731 | 25,050 | 29,884 | 0.9469 | 31,811 | 27,337 | **1.27x / 0.91x** |
| `L2` | `IVF64,SQ8` `nprobe=16` | 0.9731 | 9,033 | 10,238 | 0.9669 | 14,696 | 17,123 | **1.63x / 1.67x** |
| `L2` | `IVF64,SQ8` `nprobe=32` | 0.9731 | 5,418 | 6,618 | 0.9800 | 10,235 | 16,143 | **1.89x / 2.44x** |
| `L2` | `IVF64,SQ8` `nprobe=64` | 0.9731 | 3,300 | 4,186 | 0.9888 | 6,162 | 6,550 | **1.87x / 1.56x** |
| `L2` | `HNSW32` `ef=16 / 64 / 128` | 0.9925–1.0000 | 42,032 / 23,402 / 15,443 | 61,558 / 30,616 / 20,631 | — | — | — | Uncompressed `HNSW` Baseline |
| `InnerProduct` | `IVF64,SQ8` `nprobe=1` | 0.9056 | 93,275 | 158,871 | 0.9637 | 124,820 | 143,491 | **1.34x / 0.90x** |
| `InnerProduct` | `IVF64,SQ8` `nprobe=4` | 0.9769 | 46,507 | 68,686 | 0.9912 | 67,645 | 92,091 | **1.45x / 1.34x** |
| `InnerProduct` | `IVF64,SQ8` `nprobe=16` | 0.9769 | 18,010 | 22,516 | 0.9944 | 30,721 | 44,730 | **1.71x / 1.99x** |
| `InnerProduct` | `IVF64,SQ8` `nprobe=32` | 0.9769 | 9,305 | 12,257 | 0.9950 | 23,041 | 25,383 | **2.48x / 2.07x** |
| `InnerProduct` | `IVF64,SQ8` `nprobe=64` | 0.9769 | 4,767 | 6,471 | 0.9950 | 12,860 | 16,332 | **2.70x / 2.52x** |
| `InnerProduct` | `HNSW32` `ef=16 / 64 / 128` | 0.9844–1.0000 | 58,763 / 27,633 / 15,684 | 91,902 / 41,340 / 22,938 | — | — | — | Uncompressed `HNSW` Baseline |

### Arena 3: Upstream `liblz4 4.4.5`, `libzstd 0.25.0` & `C-Blosc2 4.17.0` vs `VMem FlashStream` (`4 MiB` Streams)

| Stream | `liblz4` | `zstd-L3` | `zstd-L9` | `Blosc2(SHUF+ZSTD)` | `Blosc2(BITSHUF+ZSTD)` | **`VMem FlashStream`** |
|---|---:|---:|---:|---:|---:|---:|
| `BF16 LLM KV-Cache & Weights` | 3.68 MB (1.14x) | 2.20 MB (1.90x) | 2.06 MB (2.04x) | 1.94 MB (2.16x) | 1.90 MB (2.21x) | **1.76 MB (2.38x)** |
| `FP32 Master AI Checkpoint` | 2.48 MB (1.69x) | 1.82 MB (2.31x) | 1.66 MB (2.52x) | 1.40 MB (2.99x) | 1.49 MB (2.82x) | **1.32 MB (3.17x)** |
| `u32/FP32 Embedding & Column` | 3.54 MB (1.19x) | 2.34 MB (1.80x) | 2.24 MB (1.87x) | 1.42 MB (2.96x) | 1.49 MB (2.81x) | **1.07 MB (3.92x)** |

### Arena 4: Upstream `PyTorch 2.14.1+cu130 CUDA` (`cuBLAS`/`SDPA`) vs `VMem Zero-CUDA OpenCL` (`Tesla T4`)

| Workload | PyTorch FP32 (ms) | PyTorch FP16 (ms) | **`VMem OpenCL` (ms)** | **Speedup vs PT FP32 / FP16** |
|---|---:|---:|---:|---:|
| `GEMV 2048x4096` | 0.1330 | 0.0701 | **0.0324** (`INT4`, `7.09x`, `1,036.39 GB/s`) / **0.0359** (`1.58b TQ1_0`, `18.96x`, `934.16 GB/s`) | **4.10x / 2.16x** (`INT4`) |
| `MHA 16H seq=2048` | 0.5447 | 0.1286 | **0.0600** (`INT4`, `7.11x` KV) | **9.08x / 2.14x** |
| `GQA 16Q/4K seq=4096` | 1.0578 | 0.2306 | **0.0446** (`INT4`, `7.11x` KV) | **23.72x / 5.17x** |
| `MHA/MLA/DeltaNet seq=8192` | 2.5346 | 0.5471 | **0.5160** (`MLA`, `204.8x`) / **0.0188** (`DeltaNet`, `512x`) | **4.91x** (`MLA`) / **29.10x** (`DeltaNet vs FP16`) |
| `SwiGLU 2048->8192->2048` | 0.7949 | 0.4075 | **0.1815** (`CATS 73%`) | **4.38x / 2.25x** |

---

## 2. Environment B — GitHub Actions Azure Runner (`Intel Xeon Platinum 8573C`, 4 vCPUs, Run `#49068955928`)

Against **`duckdb 2.0.1`** and **`faiss-cpu 1.16.1`**:
- **DuckDB 2.0.1 vs VMem:** VMem achieves **`14.76x–48.88x` (1T)** / **`11.29x–23.18x` (4T)** on `ALP-Q1..Q3`, **`15.99x–1,971.16x` (1T)** / **`13.51x–853.99x` (4T)** on `FSST-Q1..Q3`, and **`5.40x–123.00x` (1T)** / **`5.02x–67.20x` (4T)** on `ClickBench CB-Q1..Q4`.
- **Meta FAISS 1.16.1 vs VMem HyperVectorV4:** On `L2`, VMem wins at every `nprobe = 1..64` (**`1.08x–3.40x` 1T**, **`1.39x–3.91x` 4T** up to **`357,188 QPS`**). On `InnerProduct`, VMem achieves **`390,896 QPS` 4T (`1.50x–2.77x`)** across all `nprobe = 1..64`, while `1T @ nprobe=1` trades `0.77x` QPS (`148,094` vs `191,498`) for **`+0.058` higher `Recall@10` (`0.9637` vs `0.9056`)**.

---

## 3. Honest Trade-Offs & Where Upstream Wins

1. **Uncompressed Graph ANNs (`FAISS HNSW32`):** At `ef=16..64`, uncompressed `HNSW32` executes $O(\log N)$ graph hops directly in `FP32` (`~8 MiB+` RAM) and stays faster in QPS than `HyperVectorV4` at high `nprobe >= 16` (`61.5K–186.5K QPS` vs `17K–99K QPS`), whereas `HyperVectorV4` prioritizes **`~32x` code compression** (`RaBitQ`) + high recall (`0.9950`).
2. **Low-vCPU `L2 @ np=1` Thread Dispatch (`2` vCPUs on Colab):** On `160` queries at `np=1` (`~15 us/query`), spawning/waking 2-vCPU multi-thread batches in `SpinParkVectorPool` adds thread-wake overhead (`15,621 QPS`), whereas `4`-vCPU Xeon (`357,188 QPS`) and `8`-thread hosts (`566,800 QPS`) scale cleanly.
3. **Pure Disk Archival (`Parquet-ZSTD` on ClickBench) & `FP16` Tensor Cores:** `Parquet-ZSTD` achieves `20.23 MiB` on ClickBench (`31%` smaller than VMem's `29.48 MiB` in-memory table) because it cannot be queried without decompressing; similarly, `PyTorch` `cuBLAS` Tensor Cores excel on large dense `FP16` GEMMs (`M > 1`), whereas VMem's OpenCL kernels dominate **memory-bound `M=1` decoding (`2.14x–5.17x` faster than `PyTorch FP16` at `7.09x–512x` smaller VRAM)** without requiring CUDA.
