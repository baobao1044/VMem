# Changelog

All notable changes to **VMem — Virtual Memory** are documented in this file.

## [v5.0.0] — 2026-12-13 (First Official Release)

### Architecture & Workspace
- **24 Pure-`std` Rust Crates (`edition = "2021"`, `0` external `crates.io` dependencies):** Complete cross-platform support across **Windows 10/11 `x86_64`** and **Ubuntu / Linux `x86_64`**.
- **Zero-Warning & Release Test Discipline:** `170+` release tests passing across `55` workspace suites (`RUSTFLAGS="-D warnings"` clean), including exhaustive `63,488`-value IEEE-754 `FP16` round-trips, multi-generation `SHA-256` spill/resave invariants, and `W^X` AVX2/EVEX register ABI canaries.

### Major Capabilities & Verified Hardware Milestones
- **`HyperRAM` v5 (CPU SIMD / `W^X` JIT / `HyperVectorV4`):**
  - `VarWidthPforColumn` + `SpinParkPool`: up to **`301.16 GB/s`** 8T on `Dist C` (`6.22x` compression); `SimdForArray`: **`129.52 GB/s`** (`144.70 GB/s` Turbo) vs. `14.53 GB/s` physical DDR4 Flex-Mode; **`2.51x` `GB/Joule`** over 60s continuous Intel RAPL.
  - Zero-materialization `HyperAlpHomomorphic` (`12.53x` CR) & `HyperSymbolOrderPreservingJit` (`47.56x` CR, automatic `UnboundedFsst` fallback for `K > 65,536`).
  - Zero-aux `ClickBench` `4M` (`29.48 MiB`, `0.00 MiB` duplicate projections, **`3.45x–41.56x`** speedup) + `JitFusedExprU8` (`75.28 GB/s`) + `Presence256` (`139.83 GB/s`).
  - `HyperVectorV4` (`2-Stage Orthogonal FWHT + 32x RaBitQ vpshufb + O(log N) AMAC-Vamana`): up to **`566.8K QPS`** (local 8T) / **`1,297.6K QPS`** (Cloud Windows) / **`357K–391K QPS`** (Azure Xeon 4T).
- **`HyperVRAM` & `vmem-gguf` v5 (3-Vendor OpenCL + CUDA PTX + 3-Tier GGUF Overcommit):**
  - **`1,036.39 GB/s` (`0.0324 ms` `INT4`)** & **`934.16 GB/s` (`0.0359 ms` `1.58-Bit TQ1_0` In-SRAM `T-MAC`)** on `NVIDIA Tesla T4`; **`123.40 GB/s`** (`Intel UHD 620`); **`121.04 GB/s`** (`AMD Radeon 520`); **`361.73 GB/s`** (`2-Bit Crumb` 8T AVX2).
  - **`Radix-CoW` 3-Tier Persistent Prefix `KV-Cache`** (`0 B` shadow RAM, `.fls` `WAF = 1.000`, `52.01x` T4 RAG / `155.24x` 8T AVX2), **16-Head Matrix-Absorbed `MLA`** (`204.8x–341.3x` smaller KV), **`Gated-DeltaNet`** (`0.50 MiB` constant state, `0.0188 ms` on T4), **`CATS` Dynamic `SwiGLU`** (`0.1815 ms` on T4, `2.76x–3.10x` on `UHD 620`), `26` `GgmlType` formats, `0-ULP` `Kulisch i64` determinism, and `Quest` (`90.6%` skip) / `FWHT-KIVI-QJL` (`14.01x`).
  - **Live Frontier LLM Inference on Free `15 GiB` Colab `Tesla T4` (`0B` Swap):** Serves `56.38B` `Qwen4-35B-A3B` at **`453.05 / 47.45 tok/s`** (`UD-IQ1_M`, `2,373.62 tok/s` cached RAG, `9,959 MiB` VRAM), **`300.04 / 40.03 tok/s`** (`UD-IQ2_S`), **`168.47 / 17.22 tok/s`** (`UD-IQ4_XS`), and runs `122.6B` `Qwen3.5-122B` (`34.12 GiB`) at `0%` OOM; `EngramAccelerator` achieves **`47.97x` Cold-SSD (`23,082.2 tok/s`) / `1,004.43x` Warm AMAC (`483,355.8 tok/s`)** on the real `10.73 GiB` Engram shard.
- **`FlashStream` v5 (Direct-DMA + `ByteShuffle rANS4` + `12`-Gen QLC `WOM-v`):**
  - Dynamic Win11 `CreateIoRing` (`FILE_FLAG_NO_BUFFERING`) & Linux `io_uring` (`O_DIRECT`) bounded to `<= 16 MiB` RAM + `O(1)`-mount On-Disk `LeaFTL`.
  - AVX2 `vpshufb` IEEE-754 `ByteShuffle` (`8.96–9.30 GB/s`) + `LZ4 + 4-way rANS`, **`63.0x`** real SATA SSD `sync_all()` speedup, **`WAF = 1.000`**, `0` QLC erases.
- **Independent Competitive Validation (`validation/`):**
  - Automated `SHA-256` & exact-parity validation against unmodified PyPI **`DuckDB 1.3.2 / 2.0.1`** (`3.42x–1,971.16x` faster), **`PyArrow 23 / 26 Parquet-ZSTD`**, **`Meta FAISS 1.16.1`** (`1.38x–3.91x` 4T), **`liblz4` / `libzstd -9` / `C-Blosc2 4.17.0`** (smallest on all 3 AI tensor streams: `2.38x–3.92x`), and **`PyTorch 2.14.1+cu130` CUDA** on `Tesla T4` (`2.14x–5.17x` faster vs. `FP16`, `29.10x` `DeltaNet`).

### Licensing
- Dual-licensed under [`PolyForm-Noncommercial-1.0.0`](LICENSE) (100% free for personal, student, and non-profit research with attribution per [`NOTICE`](NOTICE) and [`CITATION.cff`](CITATION.cff)) and the paid [`VMem Commercial Enterprise License`](LICENSE-COMMERCIAL.md).
