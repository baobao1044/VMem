<p align="center">
  <img src="assets/vmem-hero.svg" alt="VMem — Virtual Memory Unified 5-Tier Architecture" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/baobao1044/VMem/releases/tag/v5.5.0">
    <img src="https://img.shields.io/badge/Release-v5.5.0%20ApexAI%20%2B%20SM75%20v6-6366f1?style=flat" alt="Release v5.5.0" />
  </a>
  <a href="https://github.com/baobao1044/VMem/actions/workflows/ci.yml">
    <img src="https://github.com/baobao1044/VMem/actions/workflows/ci.yml/badge.svg" alt="VMem CI" />
  </a>
  <a href="https://github.com/baobao1044/VMem/actions/workflows/independent-validation.yml">
    <img src="https://github.com/baobao1044/VMem/actions/workflows/independent-validation.yml/badge.svg" alt="Independent Validation" />
  </a>
  <a href="https://github.com/baobao1044/VMem/actions/workflows/benchmark.yml">
    <img src="https://github.com/baobao1044/VMem/actions/workflows/benchmark.yml/badge.svg" alt="Live Cloud Benchmarks" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-PolyForm%20NC%201.0%20%2B%20Commercial-ef4444?style=flat" alt="Dual License" />
  </a>
  <a href="PAPER.md">
    <img src="https://img.shields.io/badge/Paper-EN%20%2B%20VI%20(7%20Theorems)-38bdf8?style=flat" alt="Research Paper" />
  </a>
  <img src="https://img.shields.io/badge/Rust-27%20Pure%20std%2Fno__std%20Crates%20%7C%200%20Deps-f97316?style=flat" alt="Pure Rust 27 Crates 0 Dependencies" />
  <img src="https://img.shields.io/badge/Tesla%20T4%20(70W)-105.3%20tok%2Fs%20Qwen4--56B%20%7C%2063.9x%201M%20Exact-ec4899?style=flat" alt="Tesla T4 105.3 tok/s Qwen4-56B and 63.9x 1M Exact Attention" />
  <img src="https://img.shields.io/badge/OS-Windows%20%2B%20Ubuntu%20Linux%20x86__64-0ea5e9?style=flat" alt="Windows + Ubuntu Linux x86_64" />
  <img src="https://img.shields.io/badge/GPUs-NVIDIA%20Tesla%20T4%20%2B%20AMD%20%2B%20Intel%20OpenCL%2FCUDA-10b981?style=flat" alt="NVIDIA Tesla T4 + AMD + Intel OpenCL and CUDA" />
</p>

# VMem — Virtual Memory

### *Unified Decompression-Free SIMD RAM, Dual-GPU VRAM & Zero-Wear Flash Storage Hierarchy*  
### *Hệ Phân Cấp Bộ Nhớ SIMD Không Giải Nén, VRAM Song GPU & Lưu Trữ Flash Không Hao Mòn*

**Author & Copyright Holder / Tác giả & Chủ sở hữu Bản quyền:** **Bui Gia Bao (`@baobao1044`)** — [`https://github.com/baobao1044/VMem`](https://github.com/baobao1044/VMem)  
**Version / Phiên bản:** **`v5.5.0` (`main`: `v5.5.2` + `Resonant-ColSlab v7`)** — **27 Pure-`std` & `#![no_std]` Rust Crates + Synthesizable CMOS `rtl/` + `VMem ApexAI` + Turing `SM75+` `v6`/`v7` (`>105 tok/s` `v6` / `8.81x` LM-Head `Phase-CAM` `v7`)** (`edition = "2021"`, **`0` external `crates.io` dependencies**; `vmem_sm75_iq_smem.cu` `0`-spill CUDA accelerator hitting **`105.26 tok/s`** single-stream `v6` `draft-mtp` / **`100.03` dec (`119.86` tot) `-np 32`** / **`235.8 GB/s` `Q4_K` LM-head** + **`v7` `Resonant-ColSlab`**: `Gate-Abort` + `DownZeroSkip` lossless `+18.1% pp8`, `128`-bit L2 `Phase-CAM` **`8.81x`** `output.weight` under `nsys`, `Verilator -Wall` `0`-warn & `11,660`-cell `Yosys cmos2` [`rtl/`](rtl/resonant_colslab_top.v); `VMem ApexAI` [`crates/vmem-ai`] hitting **`63.94x` vs PyTorch SDPA** on Exact `1M` `D=512` Attention & **`19.12x` (`336.71 GB/s`)** `CUDA-PTX` `Phase-CAM` on `Qwen4`; Ring-3 `HyperDIMM v2` + `SeDebugPrivilege` Session-0 services sweep + deadlock-free `HyperShift` + `TurboFS`; `W^X` AVX2/EVEX/SSE2 JIT; OpenCL + CUDA PTX; `IoRing`/`io_uring` Direct-DMA)<br />
**Architecture Monographs, Papers & Releases:** [**`VMem ApexAI` & `SM75 v6/v7` Architecture Report**](docs/VMEM_APEXAI_SM75_ARCHITECTURE.md) | [**`PAPER.md` (English)**](PAPER.md) | [**`PAPER_VI.md` (Tiếng Việt)**](PAPER_VI.md) | [**`QUICKSTART.md`**](QUICKSTART.md) | [**`HyperDIMM v2`, `HyperShift` & `TurboFS` Report**](docs/VMEM_ZRAM_HYPERDIMM_REPORT.md) | [**`Codebase.md`**](Codebase.md) | [**`CHANGELOG.md`**](CHANGELOG.md)

---

> [!IMPORTANT]
> ### Dual-License Legal Notice / Thông Báo Pháp Lý Giấy Phép Kép
>
> **`VMem — Virtual Memory`** (`HyperRAM`, `HyperVRAM`, and `FlashStream`) is Copyright (c) 2026 **Bui Gia Bao (`@baobao1044`)** and is **dual-licensed** under:
>
> 1. **Free Non-Commercial & Academic Research License ([`LICENSE`](LICENSE) — PolyForm Noncommercial License 1.0.0):**  
>    **100% Free** for personal study, individual hobbyists, university students, classroom teaching, and non-profit academic/scientific research — **strictly subject to mandatory attribution** to **`Bui Gia Bao (@baobao1044)`** by preserving [`NOTICE`](NOTICE) and citing [`CITATION.cff`](CITATION.cff).
> 2. **Paid Commercial Enterprise License ([`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md) — `LicenseRef-Commercial`):**  
>    A **Paid Commercial License signed by Bui Gia Bao is MANDATORY for ALL commercial, corporate, or for-profit business uses** — explicitly including internal company R&D or production servers, internal analytics, commercial AI/LLM training or inference, SaaS/PaaS/Cloud/API hosting, hardware/driver/OEM embedding, and paid consultancy/client engagements. Unauthorized commercial use automatically terminates all copyright and patent grants *ab initio*.
>
> - **Tiếng Việt:** **Miễn phí 100%** cho cá nhân học tập, sinh viên, giảng dạy và nghiên cứu khoa học phi lợi nhuận với điều kiện **bắt buộc giữ nguyên ghi nhận tác giả `Bui Gia Bao (@baobao1044)`** ([`NOTICE`](NOTICE), [`CITATION.cff`](CITATION.cff)). **Bắt buộc phải mua Giấy phép Thương mại có thu phí** ([`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)) đối với **mọi mục đích thương mại / doanh nghiệp / tổ chức sinh lời** (bao gồm cả máy chủ nội bộ, R&D doanh nghiệp, suy luận/huấn luyện AI thương mại, dịch vụ Cloud/SaaS/API và nhúng OEM).
> - **Commercial Licensing & Inquiries / Liên hệ Cấp phép Thương mại:** GitHub [`@baobao1044`](https://github.com/baobao1044) | Email ID: `baobgg1` (`baobgg1@gmail.com`) | Governance: [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md)

---

## Navigation / Điều Hướng Nhanh

- [Visual Guide in 30 Seconds / Hiểu VMem Qua Hình Động (Cho cả Dev & Vibe Coder!)](#0-how-vmem-works-in-30-seconds--hiểu-vmem-qua-hình-động-trong-30-giây)
- [**For Skeptical & Busy Reviewers (60-Second Audit) / Dành Cho Reviewer Khó Tính & Bận Rộn**](#05-for-skeptical--busy-reviewers-60-second-audit-card--dành-cho-reviewer-khó-tính-nhưng-lười-đọc-hết-repo)
- [Scientific Papers & Mathematical Proofs / Bài Báo Khoa Học & Chứng Minh Toán Học](#1-scientific-papers--mathematical-proofs--bài-báo-khoa-học--chứng-minh-toán-học)
- [Unifying Overview (EN + VI) / Tổng Quan Kiến Trúc Hợp Nhất](#2-unifying-overview--tổng-quan-kiến-trúc-hợp-nhất)
- [Verified Hardware Results / Kết Quả Thực Nghiệm Phần Cứng Đã Kiểm Chứng](#3-headline-verified-hardware-results--kết-quả-thực-nghiệm-phần-cứng-tiêu-biểu)
- [**Independent Competitive Validation (`DuckDB` · `FAISS` · `PyTorch` · `Blosc2` · `zstd`)**](#33-independent-competitive-validation-against-unmodified-upstream-sota-systems)
- [27-Crate Zero-Dependency Workspace Map / Bản Đồ 27 Crate Thuần `std`](#4-full-27-crate-zero-dependency-workspace-map--bản-đồ-27-crate)
- [Quick-Start Build, Test & Benchmarks / Hướng Dẫn Chạy Nhanh](#5-one-command-quick-start--hướng-dẫn-biên-dịch-kiểm-thử--benchmark)
- [Academic Citation (BibTeX) / Trích Dẫn Học Thuật](#6-academic-citation-bibtex--trích-dẫn-học-thuật)

---

## 0. How VMem Works in 30 Seconds / Hiểu VMem Qua Hình Động Trong 30 Giây

> **TL;DR (Even for Vibe Coders / Nói dễ hiểu nhất):**  
> Your CPU and GPU are **supercars stuck in a 1-lane RAM/VRAM/SSD traffic jam**. Normal compression tries to unpack data *back onto the road* (making the jam **worse**). **VMem** keeps data tightly packed across the narrow road and unpacks or computes **ONLY inside the engine cylinders (CPU AVX2 YMM / GPU VGPR registers)** — then pours cold data onto SSD in smooth `2 MiB` superblocks instead of hammering random `4 KB` cells!  
> *(CPU/GPU như siêu xe bị kẹt trên con đường hẹp tên là bus RAM/VRAM/SSD. Nén thông thường bung dữ liệu ngược ra đường nên càng kẹt nặng hơn; **VMem** cho gói nén siêu nhỏ chạy xuyên qua đường hẹp rồi **chỉ bung ra ngay bên trong thanh ghi CPU/GPU**, còn dữ liệu lạnh xả xuống SSD thành từng luồng `2 MiB` êm ru thay vì băm nát ổ bằng lệnh `4 KB`!)*

### A. Breaking Physical DDR4 Bandwidth (Vượt trần băng thông RAM vật lý)
<p align="center">
  <img src="assets/dram-vs-vmem-race.svg" alt="Traditional Compression vs VMem In-Register Bandwidth Race" width="100%" />
</p>

### B. Computing Without Decompression & Hiding Random Latency (Tính không giải nén + Giấu độ trễ `AMAC`)
<p align="center">
  <img src="assets/splitplane-jit-flow.svg" alt="Split-Plane Zero-Decompression Algebra and AMAC Prefetch Ring" width="100%" />
</p>

### C. 3-Vendor `HyperVRAM` (`1,036.4 GB/s` T4 · `7.11x` LLM Context) & `FlashStream` (`0`-Erase SSD Shield)
<p align="center">
  <img src="assets/vram-ssd-endurance.svg" alt="HyperVRAM 7.11x LLM Context and FlashStream Zero-Wear SSD Shield" width="100%" />
</p>

### D. Breaking the `26 GiB` VRAM+RAM & `100 tok/s` T4 Walls: `56.38B` at `105.26 tok/s` (`SM75 v6`), `63.94x` Exact `1M` Attention & `122.6B` (`0%` OOM) on One Free `15 GiB` Tesla T4
<p align="center">
  <img src="assets/frontier-llm-overcommit.svg" alt="VMem v4 3-Tier Frontier LLM Overcommit on Single Free Colab Tesla T4" width="100%" />
</p>

> **Verify Live on GitHub Cloud Hardware (Chạy Benchmark Thật Ngay Trên Cloud Windows & Ubuntu Linux):**  
> Every push to `main` automatically runs [**`VMem CI`**](https://github.com/baobao1044/VMem/actions/workflows/ci.yml) and [**`VMem Live Cloud Benchmarks`**](https://github.com/baobao1044/VMem/actions/workflows/benchmark.yml) across **both `windows-latest` and `ubuntu-latest`** Azure runners (`VarWidthPFOR`, `W^X AVX2 JIT`, `ClickBench 4M`, `FAISS Duel`, `FlashStream`, `vmem-gguf`) and publishes live tables straight into the **Actions Step Summary** + downloadable logs!

---

## 0.5 For Skeptical & Busy Reviewers: 60-Second Audit Card / Dành Cho Reviewer Khó Tính Nhưng Lười Đọc Hết Repo

> [!TIP]
> **Don't have time to read 27 crates or 680+ lines of proofs? Audit our hardest claims, exact source files, and explicit failure boundaries in 60 seconds.**  
> *(Dành cho các Reviewer hệ thống / AI khắt khe không có thời gian đọc hết 27 crate: dưới đây là bảng đối chiếu trực diện từng nghi vấn kỹ thuật gắt nhất, bằng chứng vật lý đo được, đúng file code cần mở, và cả những vùng tải mà VMem **hòa hoặc thua**.)*

| Reviewer Skepticism / Nghi vấn Khắt khe Nhất | Physical Reality & Hardware Proof / Bằng chứng Vật lý Thực tế | Exact Code to Audit (`<2 min`) | Where VMem Ties or Loses ([`PAPER.md` §7](PAPER.md#7-negative-results-boundary-conditions--threats-to-validity)) |
| :--- | :--- | :--- | :--- |
| **1. *"Is `129.5–301.2 GB/s` CPU or `1,036.4 GB/s` T4 a warm-L3 cache trick or self-written strawman?"*** | Working sets exceed LLC by **`5.3x–21.3x`** (`128–512 MiB` vs `6 MiB` L3). **Verified independently against unmodified upstream `PyTorch 2.14.1+cu130` (`cuBLAS`/`SDPA`) on `Tesla T4`** (`0.0324 ms` `INT4` GEMV = **`1,036.39 GB/s`**, **`2.16x` faster than `PyTorch FP16`** and **`4.10x` vs `FP32`**; `0.0359 ms` `1.58-Bit TQ1_0` = **`934.16 GB/s`** at `18.96x` CR). | [`verify_v11.rs`](crates/hyperram-v2/src/verify_v11.rs) · [`gemv.rs`](crates/hyperram-vram/src/gemv.rs) · [`RESULTS_REPORT.md`](validation/RESULTS_REPORT.md) | Logical `GB/s` scales with `CR`; on incompressible CSPRNG/TLS data ($H > 7.65$), `EntropyGate` bypasses in $O(1)$ at **`1.00x`** (`0%` bloat). |
| **2. *"Did you benchmark against unmodified upstream `DuckDB`, `Parquet`, `FAISS`, and `zstd`/`Blosc2`?"*** | **Yes — 100% automated parity & CI (`#49068955928` + Colab):** beats **`DuckDB 1.3.2 / 2.0.1`** (native `ALP`/`Dictionary`/`BitPacking` confirmed via `PRAGMA storage_info`) by **`3.42x–1,971x`**, **`Meta FAISS 1.16.1` (`IVF-SQ8`)** up to **`3.91x`** (`390,896 QPS`), **`libzstd -9` & `C-Blosc2` (`BITSHUFFLE+ZSTD`)** on AI tensors (`2.38x–3.92x` CR), plus in-repo `ALP` (SIGMOD '24) & `FSST` (PVLDB '20). | [`run_independent_validation.py`](validation/run_independent_validation.py) · [`export_validation.rs`](crates/hyperram-v3/src/export_validation.rs) | Uncompressed `FAISS HNSW32` (`~8 MiB+` FP32 graph) is faster at high `nprobe >= 16`; `Parquet-ZSTD` is `31%` smaller on disk-only ClickBench (`20.2` vs `29.5 MiB`). |
| **3. *"How did a free `70W` `Tesla T4` hit `105.26 tok/s` (`v6`) & `8.81x` LM-Head (`Resonant-ColSlab v7`) on real `56.38B` `Qwen4-35B-A3B` and `63.94x` on Exact `1M` `DeepSeek-V4.1`?"*** | **Zero pruning, zero cutting, zero cross-turn `ngram-mod`:** (a) **`vmem_sm75_iq_smem.cu` v6/v7** (`0 B` spill, `<=64` regs across all kernels) fixes Turing L1 IQ-LUT thrashing via shared-memory codebooks + `VMEM_GROUP_MAX = 3` coalescing, selective `MMQ` (`B>=6`), and a **`235.8 GB/s` `Q4_K` `output.weight` kernel** — lifting `v6` `pp6` **`+62.6%`**, `draft-mtp` to **`105.26 tok/s` WARM (`88.20–96.98` FRESH)**, and `-np 32` to **`100.03 / 119.86`**; **`v7`** adds lossless `Gate-Abort` (`+18.1% pp8`, `100%` greedy parity; `60.43 / 122.52` w/ external `mtp-Q4_K` @ `585 MHz`) and opt-in GPU `128`-bit L2 `Phase-CAM` (`8.81x` `output.weight` under `nsys`, `166.86 pp8 / 60.13 tg64` @ `10%`, `Verilator -Wall` `0` warn + `Yosys` `11,660`-cell [`rtl/`](rtl/resonant_colslab_top.v)). (b) **`VMem ApexAI`** runs `H-B&B` Exact `1M` Attention in **`3.058 ms` (`63.94x` vs PyTorch SDPA, `Max Abs Diff = 0.00e0`)**, bit-exact **`TW-DF11`** (`11.77–12.17 bpw`), and `bench-resonant-real` (`19.12x` PTX Phase-CAM). | [`vmem_sm75_iq_smem.cu`](crates/vmem-gguf/cuda/vmem_sm75_iq_smem.cu) · [`resonant_colslab.rs`](crates/vmem-ai/src/resonant_colslab.rs) · [`exact_1m_attn.rs`](crates/vmem-ai/src/exact_1m_attn.rs) · [`tw_df11.rs`](crates/vmem-ai/src/tw_df11.rs) · [`VMEM_APEXAI_SM75_ARCHITECTURE.md`](docs/VMEM_APEXAI_SM75_ARCHITECTURE.md) | `vmem_sm75_iq_smem.cu` is ABI-coupled to `llama.cpp b13267`; `v7` `Phase-CAM` stays opt-in (`VMEM_PHASE_CAM=0` default) because `pct=5%` degenerates `"WHY WHY"` on real logits while `pct=15%` stays coherent; `H-B&B` degrades to `1.0x` on adversarial uniform logits; T4 `585 MHz` clock throttling drops `-lm dio` runs to `~39–60 tok/s`. |
| **4. *"Do multi-spill evictions, `.fls` re-saves, multithreaded Linux faults, or `FP16` subnormals silently corrupt bytes?"*** | Every spilled/restored page (`0 B` shadow RAM) and `.fls` superblock verifies **FIPS 180-4 `SHA-256`**, updates live manifests across multi-wave compactions, preserves payload on reopen-resave, passes **exhaustive `65,536`-value `BF16`/`FP16` (`TW-DF11`) & `63,488`-value `FP16` subnormal round-trips**, and publishes decoded Linux `HyperDIMM` granules atomically via `mremap(MREMAP_MAYMOVE \| MREMAP_FIXED)` (`0` partial-page visibility). | [`spill.rs`](crates/hyperram-engine/src/spill.rs) · [`superblock.rs`](crates/midas-store/src/superblock.rs) · [`quant.rs`](crates/hyperram-vram/src/quant.rs) · [`os_pager.rs`](crates/vmem-dimm/src/os_pager.rs) | On Tesla T4, v5 `2D GQA Split-KV` runs in **`0.0446 ms`** (`5.17x` vs `PyTorch SDPA FP16` at `7.11x` context); on small L2-resident `2048x4096`, `1.58-Bit TQ1_0` (`0.0359 ms`) trades `10%` vs `INT4` (`0.0324 ms`) for `2.68x` less VRAM. |
| **5. *"Is `WAF = 1.000` only simulated, and does custom `W^X` JIT risk `RWX` / ABI corruption?"*** | Verified on **real `Samsung 870 EVO SATA` (`63.0x` faster `sync_all`: `7.26s -> 0.12s`)** & **`JMicron USB` (`28.8x` 3k-file pack)**, backed in v5 by live **Win11 `CreateIoRing` + `FILE_FLAG_NO_BUFFERING`** & **Linux `io_uring` + `O_DIRECT`** Direct-DMA (`<= 16 MiB` ring) + `AVX2` IEEE-754 `Byte-Shuffle + 4-way rANS`. JIT enforces `RW -> RX` (`0x20` / `r-xp`) + **0-bit XOR canaries across all 18 Win64 callee-saved GPR+XMM registers**. | [`hyperram-jit`](crates/hyperram-jit/src/lib.rs) · [`superblock.rs`](crates/midas-store/src/superblock.rs) · [`delta-lz`](crates/delta-lz/src/lib.rs) | Under Windows 11 `VBS=2` / HVCI, Hyper-V blocks unprivileged Ring-0 IMC PMCs; VMem reports only sanctioned user-mode counters (`0.19%`-calibrated `pdh.dll` EMI RAPL, `RDTSCP`, `IOCTL_DISK_PERFORMANCE`). |
| **6. *"Can VMem run in everyday Ring-3 production with `0%` Admin, `0` kernel drivers, and `0 B` SSD ZRAM wear — without hurting UEFI Secure Boot or Anticheat?"*** | **Yes (`v5.4.0+` Pure Ring-3 Stack):** **`HyperDIMM v2`** (64-stripe 8-variant codecs, 16-shard Auto-CoW Dedup, Tier-4 `.fls` spill, Linux atomic `mremap` paging: **`128 MiB -> 9.83 MiB` (`13.02x`)**, **`650.91 GB/s` `SUM`**, **`4.00 GiB -> 152.5 MiB` (`26.9x`)** vs Windows OOM), **`VMem HyperShift`** (Zero-ZRAM live VMA transmutation on unhooked processes: **`-69.5%` Physical WS**, **`-71.7%` Windows Commit**, **`0 B` ZRAM**, `3,071` VEH restores `100%` bit-exact), and **`VMem TurboFS` + `vmem-shell.exe`** (non-admin `HKCU` Explorer context menu, `0` DLL injection: **`12.55x` Scan**, **`303 MiB/s` Copy**, **`167.42x` `.vpk`**, **`-90.5%` Smart WOF**). | [`hypershift.rs`](crates/vmem-dimm/src/hypershift.rs) · [`dimm.rs`](crates/vmem-dimm/src/dimm.rs) · [`turbo_fs.rs`](crates/vmem-dimm/src/turbo_fs.rs) · [`vmem_shell.rs`](crates/vmem-dimm/src/bin/vmem_shell.rs) · [`VMEM_ZRAM_HYPERDIMM_REPORT.md`](docs/VMEM_ZRAM_HYPERDIMM_REPORT.md) | Live `HyperShift` skips `WoW64`, `ACG`, signed OS binaries, anti-cheat titles, and active browsers (`is_denylisted_for_live_attach`); optional Ring-0 `.sys`/`.ko` drivers remain legacy-only and are disabled in default Ring-3 runtime (`0%` Secure Boot / Vanguard impact). |

**Zero-Trust Verification Without Even Cloning (Kiểm Chứng Không Cần Tin Tác Giả):**
1. **Zero Supply-Chain Bloat:** Open [`Cargo.toml`](Cargo.toml) — **27 crates, `0` external `[dependencies]`** (`100%` auditable Rust `std` & `#![no_std]`).
2. **Public Unedited Cloud Hardware Logs:** Inspect [**GitHub Actions `VMem Live Cloud Benchmarks`**](https://github.com/baobao1044/VMem/actions/workflows/benchmark.yml) running every commit on clean Microsoft-hosted Windows & Ubuntu Linux servers.
3. **One Offline Command (`~90s`):** `cargo test --workspace --release -j 2 -- --test-threads=1` (verifies all algebraic proofs, `SHA-256` multi-spill/resave invariants, `63,488` `FP16` values, `W^X` ABI canaries, and CPU/GPU token parity).

---

## 1. Scientific Papers & Mathematical Proofs / Bài Báo Khoa Học & Chứng Minh Toán Học

| Document / Tài liệu | Scope & Contents / Nội dung Trọng tâm | Language |
| :--- | :--- | :---: |
| **[`PAPER.md`](PAPER.md)** | **Flagship Conference Research Paper (`v5.5.0`)**: Unifying thesis (*Intermediate-Materialization & Granularity-Mismatch Tax*), 7 formal theorems + constructive proofs, 27-crate zero-dependency design (including `VMem ApexAI` lossless `1M` / `TW-DF11`, Turing `SM75+` `v6` `>105 tok/s` T4 accelerator, Ring-3 `HyperDIMM v2` + Linux atomic `mremap`, `HyperShift`, `TurboFS`, `HyperVRAM`, `FlashStream`), and honest negative-results audit. | **English** |
| **[`PAPER_VI.md`](PAPER_VI.md)** | **Ấn bản Chuyên khảo Tiếng Việt Đầy đủ (`v5.5.0`)**: Toàn văn bài báo nghiên cứu gốc, chứng minh chi tiết 7 định lý toán học, kiểm chứng phần cứng `VMem ApexAI` + `SM75 v6` (`105.26 tok/s` T4) + Ring-3 `HyperDIMM v2` + `HyperShift` + `TurboFS` + CPU AVX2/SSE2 + Intel RAPL + Đa GPU OpenCL/CUDA + SSD/USB thật và mổ xẻ điều kiện biên. | **Tiếng Việt** |
| **[`docs/VMEM_APEXAI_SM75_ARCHITECTURE.md`](docs/VMEM_APEXAI_SM75_ARCHITECTURE.md)** | **`VMem ApexAI` (`crates/vmem-ai`), `Resonant-ColSlab` (`rtl/`) & Turing `SM75+` `v6`/`v7` Deep-Dive Report**: Full `v1 -> v7` silicon forensics (`nsys` + `ptxas` `0 B` spill proof), `235.8 GB/s` `Q4_K` LM-head, live `Qwen4-35B-A3B` (`105.26 tok/s` `v6`, `v7` `8.81x` `Phase-CAM` & greedy parity), `DeepSeek-V4.1` `1M` Attention (`63.94x` vs SDPA), `TW-DF11`, `Verilator`/`Yosys` RTL & 6 audited rejections. | **English** |
| **[`docs/VMEM_ZRAM_HYPERDIMM_REPORT.md`](docs/VMEM_ZRAM_HYPERDIMM_REPORT.md)** | **Ring-3 `HyperDIMM v2`, `VMem HyperShift` (Zero-ZRAM) & `VMem TurboFS` Report (+ Historical Ring-0 Reference)**: Live `-69.5%` Working Set / `-71.7%` Commit `HyperShift` proof, 64-stripe `HyperDIMM v2` multi-modal matrix, `12.55x` `TurboFS` Explorer benchmark, plus archived `WinSAT` / `STREAM` / `vmem_zram.sys` measurements. | **EN + VI** |
| **[`docs/HYPERRAM_V3_THEORY_VI.md`](docs/HYPERRAM_V3_THEORY_VI.md)** · **[`HYPERRAM_V3_REPORT_VI.md`](HYPERRAM_V3_REPORT_VI.md)** | `VarWidthPfor` 13-width Lagrangian selector, Win64 `W^X` AVX2 JIT Operator Fusion, VIPT + Little's-Law `AmacAutoTuner`, RAPL Pareto + Ski-Rental `EnergyAwareScheduler`, `ClickBench` 4M rows, `FAISS` Iso-Recall duel, and Dual-GPU `HyperVRAM`. | Tiếng Việt |
| **[`docs/HYPERRAM_V2_THEORY_VI.md`](docs/HYPERRAM_V2_THEORY_VI.md)** · **[`HYPERRAM_V2_REPORT_VI.md`](HYPERRAM_V2_REPORT_VI.md)** | `SplitPlanePfor (8+4)` homomorphic algebra, 60-second sustained Intel RAPL torture, `128 MiB -> 4 GiB` scale sweep, competitor arena (`FastLanes-1024`, `BitWeaving-V`, `VortexCascade`), physical SSD confrontation, `HyperColumnDB` (50M) & `HyperVectorKV`. | Tiếng Việt |
| **[`docs/HYPERRAM_THEORY_VI.md`](docs/HYPERRAM_THEORY_VI.md)** · **[`HYPERRAM_REPORT_VI.md`](HYPERRAM_REPORT_VI.md)** | In-Register SIMD Roofline proof, `4 GiB + 8 GiB` Asymmetric Flex-Mode harmonic cliff & $M/D/1$ queueing model, $O(1)$ 64B cache-line `BdiPage` vs. LZ4 VIPT L1d pollution, and Windows 11 live working-set X-Ray/reclaimer. | Tiếng Việt |
| **[`docs/MATHEMATICAL_PROOFS.md`](docs/MATHEMATICAL_PROOFS.md)** · **[`RESEARCH_REPORT_VI.md`](RESEARCH_REPORT_VI.md)** | Shannon/Pigeonhole effective bus bound + $O(1)$ `EntropyGate`, `MiDAS` $K=4$ `FDP` + `2 MiB` Superblock resolution of the `WAF = 62.079` dedup paradox, `LeaFTL` $O(M)$ learned index, and $q=16$ QLC `WOM-v` absorbing Markov chain ($\mathbb{E}[G] = 10.1112$). | Tiếng Việt |

---

## 2. Unifying Overview / Tổng Quan Kiến Trúc Hợp Nhất

### English Summary
Conventional operating systems, database engines, GPU inference runtimes, and flash translation layers treat compression as a storage-only wrapper — materializing intermediate uncompressed pages in DRAM (`>= (1 + 1/CR)N` bus traffic + `RFO` invalidations), materializing temporary `FP32` matrices in GPU VRAM (`8.565 B/elem` traffic, **`1.70x–5.28x` slower** than unquantized `FP32`!), or writing variable-length deduplicated chunks into lifetime-mixed `4 KiB` flash pages (**`WAF = 62.079`**). **VMem** eliminates intermediate materialization across all three tiers in **100% pure `std` Rust (`0` external crates)**:
- **`HyperRAM` (CPU SIMD & Virtual RAM):** Executes homomorphic reductions (`SimdForArray`, `SplitPlanePfor`, 13-width `VarWidthPfor`, `BitSlice`), unbiased split-plane vector search (`HyperVectorV3`), and runtime Win64 `W^X` AVX2 JIT-fused operators directly inside `256-bit` `YMM` registers (`0` dirty writebacks), while packing random-access 4 KiB heaps `4.252x` smaller via $O(1)$ 64-byte cache-line `BdiPage` + `Exact CoW` and hiding pointer-chasing latency `7.12x` via `AmacAutoTuner`.
- **`HyperVRAM`, `vmem-gguf` & `VMem ApexAI` (`crates/vmem-ai` + [`rtl/`](rtl/resonant_colslab_top.v) — 3-Vendor GPU OpenCL + Turing `SM75+` CUDA + `Resonant-ColSlab`):** Streams Group-32 `INT4`, `1.58-Bit TQ1_0`, and bit-exact **`TW-DF11` `BF16`** (`11.77–12.17 bpw`, `65,536/65,536` bit-exact) directly into GPU SRAM/VGPRs across **NVIDIA (`Tesla T4 15 GiB`, `1,036.4 GB/s` `INT4`, `1,121.8 GB/s` on real `DeepSeek-V4.1` weights)**, **AMD**, and **Intel**; accelerates real `DeepSeek-V4.1-Flash-1214` Exact `1M`-token `D=512` Attention **`63.94x` over PyTorch SDPA (`3.058 ms`, `Max Abs Diff = 0.00e0`, `17.06 MiB`/L)** via `H-B&B`; propels real `56.38B` `Qwen4-35B-A3B` (`UD-IQ1_M` `20.81 GiB`) to **`105.26 tok/s` single-stream (`v6`)** (`draft-mtp`, `0` pruning, `0` cross-turn n-gram) and **`100.03` dec / `119.86` tot `-np 32` `NO-SPEC`**; and adds **`Resonant-ColSlab` `v7`** (`Verilator -Wall` `0`-warn + `11,660`-cell `Yosys` CMOS RTL, **`19.12x` PTX `Phase-CAM`** on `Qwen4` `output.weight`, lossless `Gate-Abort` **`+18.1% pp8`**, and **`8.81x` LM-Head `nsys` reduction** under `128`-bit L2 `Phase-CAM`).
- **`FlashStream` (Sequential Superblock & QLC `WOM-v` Persistence):** Chunks streams at `4.35 GB/s` (`VectorCDC` AVX2) + `621.4 MB/s` `SHA-NI`/`AVX2 8-Way` `SHA-256`, gates incompressible data in $O(1)$ (`EntropyGate`), applies `Odess` similarity delta + verified LZ, isolates chunks into $K=4$ `MiDAS` Markov lifetime streams packed into `2 MiB` aligned Superblocks with an $O(M)$ `LeaFTL` DRAM index and $q=16$ QLC voltage-monotonic `WOM-v` coding (`WAF = 1.000–1.008`, `0` block erases).

### Tóm Tắt Tiếng Việt
Các hệ điều hành, cơ sở dữ liệu, runtime AI trên GPU và FTL truyền thống đều mắc chung **Thuế Vật Chất Hóa Trung Gian và Lệch Cỡ Hạt**: giải nén trang nén ra khung DRAM trung gian làm lưu lượng bus tăng lên $\ge (1 + 1/\text{CR})N$; giải lượng tử hóa hai lượt `INT4 -> FP32` trong VRAM làm GPU chạy **chậm hơn `1.70x–9.58x`**; và ghi trực tiếp mảnh dedup biến thiên xuống trang flash `4 KiB` đẩy khuếch đại ghi lên **`WAF = 62.079`**. **VMem** giải quyết triệt để cả ba tầng bằng **27 crate Rust thuần `std` / `#![no_std]` (`0` crate ngoài)**:
- **`HyperRAM`:** Tính toán đồng cấu, tìm kiếm vector tách mặt phẳng `HyperVectorV3`/`V4` và biên dịch mã máy runtime `W^X` AVX2 JIT **100% nội thanh ghi `YMM`** (`0` byte ghi trả bẩn), kết hợp hồ RAM ảo `VirtualRamPool`, `HyperDIMM v2` (phân trang `mremap` nguyên tử trên Linux + `HyperShift` Zero-ZRAM trên Windows), tiền nạp `AmacAutoTuner` (`3.97 ms`, `7.12x` MLP) và bộ lập lịch năng lượng trực tiếp Intel RAPL.
- **`HyperVRAM`, `vmem-gguf` & `VMem ApexAI` (`crates/vmem-ai` + [`rtl/`](rtl/resonant_colslab_top.v)):** Chạy xuyên suốt 3 hãng **`NVIDIA Tesla T4` + `AMD` + `Intel`** (`1,036.4–1,121.8 GB/s` `INT4`), mở rộng **`VMem ApexAI`** `100%` không mất bit (**`H-B&B` Exact `1M` Context `D=512` `DeepSeek-V4.1-Flash-1214` đạt `3.058 ms` = nhanh hơn `PyTorch SDPA` `63.94x` với `Max Abs Diff = 0.00e0`**, **`TW-DF11` `BF16` nén `11.77–12.17 bpw` toàn vẹn `65,536/65,536`**, Ping-Pong DMA `1.52x`), đồng thời bộ tăng tốc **`vmem_sm75_iq_smem.cu` `v6`/`v7`** (`0 B` tràn thanh ghi, `235.8 GB/s` `Q4_K` LM-head) đẩy **`Qwen4-35B-A3B` (`56.38B`)** thật trên 1 GPU Colab T4 `70W` chạm **`105.26 tok/s` đơn luồng (`v6`)**, **`100.03` dec / `119.86` tot (`-np 32`)**, **`+18.1% pp8`** lossless (`v7-GA`), **`8.81x` LM-head** (`nsys` `128`-bit `Phase-CAM`), và **`19.12x` `CUDA-PTX`** cùng RTL CMOS `11,660` cell (`Verilator -Wall` `0` warn / `Yosys`).
- **`FlashStream`:** Kết hợp `VectorCDC` AVX2 (`4.35 GB/s`), băm `SHA-NI`/`AVX2 8-Way` (`621.4 MB/s`), `EntropyGate` $O(1)$, `Odess` Delta, phân luồng tuổi thọ Markov `MiDAS` 4 luồng `FDP` gom vào Superblock căn lề `2 MiB`, chỉ mục học máy `LeaFTL` $O(M)$ và mã hóa điện áp 16 mức QLC `WOM-v` (`WAF = 1.000–1.008`, `0` lần xóa khối, tăng tốc `sync_all()` `63.0x` trên SSD SATA và `28.8x` đóng gói 3,000 tệp USB).

```mermaid
flowchart TD
    subgraph COMPUTE["Register Execution Layer (Zero Intermediate Materialization)"]
        CPU["Intel Core i5-8250U (4C/8T, 16x 256-bit AVX2 YMM) | Win64 W^X JIT Compiler (VirtualQuery == 0x20)"]
        GPU["Dual-GPU OpenCL 1.2 (Zero-Link OpenCL.dll FFI) | AMD Radeon 520 (2 GiB GDDR5) + Intel UHD 620 (UMA)"]
    end

    subgraph RAM_VRAM["In-Memory & In-VRAM Compressed Tiers"]
        T2["HyperRAM Analytical & Vector Store (<= 8 GiB Dual-Channel DRAM) | SimdForArray, SplitPlanePfor, VarWidthPfor (6.22x), BitSlice, HyperVectorV3"]
        TV["HyperVRAM Group-32 INT4 Store (7.09x-7.11x VRAM Savings) | Fused In-VGPR GEMV + Online-Softmax INT4 KV-Cache Flash-Decoding"]
        T3["VirtualRamPool & Autonomous Runtime (4.25x Heap Capacity) | ZeroPage + Exact CoW + O(1) 64B BdiPage | AmacAutoTuner | RAPL Ski-Rental | Win11 Guard"]
    end

    subgraph FLASH["FlashStream 5-Layer Sequential Persistence & Cold-Spill Tier"]
        T4["VectorCDC (4.35 GB/s) + EntropyGate + Odess Delta + Verified LZ | MiDAS 4-Stream FDP -> 2 MiB Superblocks + LeaFTL O(M) Index + QLC WOM-v (q=16)"]
    end

    CPU <-->|"Stream (1/CR)*N Bytes -> Up to 129.5 GB/s & 2.51x GB/Joule"| T2
    GPU <-->|"In-VGPR Dequant -> Up to 3.06x GEMV & 2.16x KV Flash-Decode"| TV
    CPU <-->|"O(1) read_u64 (21.7 ns L1d) & 7.12x AMAC MLP (36.7 ns P50)"| T3
    T3 ==>|"Evict Cold Pages / Sync Files -> 63.0x SATA Speedup, WAF 1.000, 0 Erases"| T4
    T4 -.->|"Zero Double-Read LeaFTL Lookup + Per-Page SHA-256 Restore"| T3
```

---

## 3. Headline Verified Hardware Results / Kết Quả Thực Nghiệm Phần Cứng Tiêu Biểu

*Measured directly on `Intel Core i5-8250U` (`12 GiB` `4+8 GiB` DDR4-2400 Flex-Mode, `6 MiB` L3, Windows 11), `AMD Radeon (TM) 520 (2.00 GiB GDDR5)` + `Intel(R) UHD Graphics 620`, `Samsung SSD 870 EVO SATA` (`C:`) & `JMicron USB` (`D:`), and hardware Intel RAPL (`pdh.dll` EMI `3.6e-9 J`).*

| Tier & Workload | Baseline Measurement | **VMem Verified Measurement** | Verified Gain / Impact |
| :--- | :--- | :--- | :---: |
| **DRAM Streaming Roofline** (`128 MiB = 21.3x L3`, 8T AVX2) | Raw `Vec<u32>` 4x-AVX2: `14.13–14.53 GB/s` | `SimdForArray`: **`129.52 GB/s`** (`4b` `count_ge`, `128.18` `sum`, Turbo `144.70`) · **`61.79 GB/s`** (`8b`) | **`8.9x` (`4b`) / `4.3x` (`8b`)** over physical DRAM wall |
| **60s Sustained RAPL Energy** (`512 MiB` logical, `60.60 s` 8T) | Raw `Vec<u32>` 8T: `12.94 GB/s`, `1.225 GB/Pkg-J` | `SplitPlanePfor` (`200 MiB`): **`35.07 GB/s` mean**, **`3.079 GB/Pkg-J`** (`11.39 W` avg) | **`2.71x` sustained BW · `2.51x` `GB/Joule`** |
| **Skewed Outliers (`Dist C`)** (`64 MiB`, `0.5%` 32b patches) | `FastLanes-1024`: `6.22x`, `22.40–27.36` (1T) / `39.98–46.91 GB/s` (8T) | **`VarWidthPfor` v5 (`SpinParkPool`)**: **`6.22x` (`10.29 MiB`)**, **`sum` up to `64.49 GB/s` (1T) / `301.16 GB/s` (8T) · `cnt_ge` `53.57 GB/s`** | **Beats `FastLanes` & `Vortex` up to `6.4x` (8T `sum`) & `1.15x–2.36x` (`cnt_ge`)** |
| **`W^X` AVX2/EVEX JIT Fusion** (`32 MiB`, `1%..50%` sel) | Two-pass `Unfused`: `1.00 GB/s` (GB) / `1.16 GB/s` (DotI8); `NativeU8`: `73.46 GB/s` | `W^X JIT` (`0x20` + `Presence256`): **`75.28 GB/s` (`JitFusedExprU8`) · `139.83 GB/s` (`Presence256` DotI8) · `15.17 GB/s` (`13.13x` @ 50%)** | **`1.02x` over `NativeU8` · `13.13x` DotI8 · `11.16x` lower RAPL energy** |
| **Zero-Aux `ClickBench` (4M Rows)** (`95.37 MiB` raw table) | Raw Columnar: `1.71–30.34 ms`, `95.37 MiB` (`221.7 mJ` Q4) | **`HyperClickBenchTable` v5**: **`29.48 MiB` (`3.23x`, `0.00 MiB` aux bloat)**, `JitVarPforFilterGroupBySum` + `8T SpinParkPool` | **`4.14x–33.79x` (1T) · `3.45x–41.56x` (8T)** |
| **SOTA Duel vs. `ALP` & `FSST`** (`4,000,000` `f64` & Strings) | `ALP` (SIGMOD '24): `5.91 MiB` (`5.17x`); `FSST` (PVLDB '20): `29.72 MiB` (`3.06x`) | **`HyperAlpHomomorphic`**: **`2.44 MiB` (`12.53x`)** · **`HyperSymbolOrderPreservingJit`**: **`1.91 MiB` (`47.56x`)** | **`9.58x–11.93x` faster than `ALP` · `18.5x–1,622x` (1T) / `8.7x–897x` (8T) vs. `FSST`** |
| **Vector Search vs. `FAISS`** (`16,384 x 128d`, `np = 1..64`) | `FaissIvfSq8`: stuck at `R@10 = 0.9869` (`2,285 QPS` @ `np=64`; `89.4K` @ `np=1`) | **`HyperVectorV4` (`FWHT + 32x RaBitQ + Vamana`)**: **`117.8K QPS` 1T (`566.8K` 4T) @ `np=1` · `72.2K QPS` (`R@10 = 0.9969`)** | **Beats `FaissIvfSq8` at EVERY `np=1..64` · `21.2x–32.6x` @ `R@10 >= 0.99`** |
| **Native `1.58-Bit` / `2-Bit` SOTA AI** (`2048x4096` GEMV, `ncmoe=0`) | `Group-32 INT4` (`4.56 bpw`, `4.52 MiB`); `FP32` (`32.00 MiB`) | **`1.58-Bit TQ1_0` (`1.69 bpw`, `2.68x` smaller)** & **`2-Bit Crumb` (`2.12 bpw`)**: **`361.73 GB/s` 8T AVX2 · `87.65 GB/s` UHD 620 · `50.48 GB/s` R520** | **`7.83x–11.36x` faster CPU · `1.04x–1.37x` faster GPU & `2.68x` less VRAM** |
| **`Radix-CoW` KV, `MLA`, `DeltaNet` & `CATS`** (`seq=4096..8192`) | Full Prefill (`1.0x`); 32-Head `INT4` MHA (`36.02 MiB`); Dense `INT4` SwiGLU | **`Radix-CoW` 3-Tier KV (`0 B` shadow RAM)** · **16-Head `MLA` (`204.8x–341.3x` CR)** · **`Gated-DeltaNet` (`512x` CR)** · **`CATS` SwiGLU** | **`42.6x–155.2x` RAG (`156,860x` 8-Agent) · `2.52x` GPU `MLA` · `132.4x` `DeltaNet` · `3.10x` `CATS`** |
| **Dual-GPU + Multicore `HyperVRAM` GEMV** (`Radeon 520`, `UHD 620` & `CPU AVX2`, `2048x4096`) | `GPU FP32`: `1.12 ms` (R520) / `1.57 ms` (UHD 620); `Unfused`: `5.79–5.90 ms`; `1T AVX2`: `2.69 ms` | **`HyperVRAM` v5 `INT4`/`W4A8`** (`4.54 MiB` = **`7.09x`**): **`0.277 ms` (`121.04 GB/s` R520) · `0.272 ms` (`123.40 GB/s` UHD 620) · `75.39–80.91 GB/s` AVX2** | **`4.05x` (R520) · `5.78x` (UHD 620) · `21.3x` vs. Unfused** |
| **Dual-GPU `INT4` `KV-Cache` & `Quest`** (`MHA 2048` / `2D GQA 4096`, `2 GiB`) | `GPU FP32 KV`: `1.53–2.48 ms`, max `16,384` GQA tokens | **`2D GQA Split-KV`** (**`7.11x`**) + **`Quest` Page-Bound (`90.6%` skip, `0.325 ms` UHD 620)** + **`FWHT-KIVI-QJL` (`14.01x` CR)** | **`2.17x–2.65x` faster 2D GQA · `7.11x–14.01x` LLM context** |
| **`VirtualRamPool` (8-Mode BDI) & `AMAC`** (`64 MiB` = `16,384` 4KB pages) | `64.00 MiB` raw; serial pool P50 `268.3 ns` (`Raw Vec<u64>` `112.5 ns`) | **`15.05 MiB` (`4.252x`, 8-mode BDI + `100%` cross-shard CoW)**, `21.7 ns` L1d; `3.97 ms` auto-tuned `AMAC` **`36.7 ns`** | **`4.25x` RAM capacity · `7.12x` MLP (`2.36x` faster than Raw!)** |
| **Direct-DMA `FlashStream` + `ByteShuffle rANS4`** (`C:` SATA, `D:` USB, AI Tensors) | `4KB` `sync_all`: `7.26 s` (`C:`); `LZ4` on `BF16` KV (`3.52 MB`) / `FP32` (`2.82 MB`) | `IoRing`/`io_uring` Direct-DMA + `AVX2` IEEE-754 `ByteShuffle` (`9.30 GB/s`) + `4-way rANS` + `12`-Gen OOB `WOM-v`: **`0.12 s` (`C:`)**, **`1.76 / 1.32 MB`** | **`63.0x` SATA · `2.00x–3.43x` (`10.6x` `u32`) smaller than `LZ4` · `WAF = 1.000`** |
| **Colab `NVIDIA Tesla T4` `HyperVRAM` v5** (`15 GiB` GDDR6, Ubuntu Linux) | `PyTorch FP32/FP16`: `0.1330 / 0.0701 ms` (`256 GB/s`); `Unfused`: `0.475 ms` | **`HyperVRAM INT4`**: **`0.0324 ms` (`1,036.39 GB/s`)** · **`1.58-Bit TQ1_0`**: **`0.0359 ms` (`934.16 GB/s`)** · `2D GQA`: **`0.0446 ms` (`6.32x`)** · `Spec-Decode`: **`3,748.1 tok/s`** | **`4.10x` vs PT FP32 · `2.16x` vs PT FP16 · `5.17x` GQA vs PT SDPA FP16** |
| **Live `Qwen4-35B-A3B` (`56.38B`) on Free `70W` Colab T4 (`SM75 v6` — `0` Pruning / `0` Cross-Turn `ngram`)** | Stock `llama.cpp b13267`: `pp6` `100.51` (`69.69` cold), `tg32` `49.52`, `draft-mtp` `77.4–86.4`, `-np 32` `92.9 / 112.0`; `output.weight` `137.3 GB/s` | **`vmem_sm75_iq_smem.cu` v6** (`0 B` spill, `55–64` regs): `output.weight` **`235.8 GB/s` (`96.8%` `cudaMemcpy`)**, `pp6` **`163.44`**, `tg32` **`58.71`**, single-stream `draft-mtp` **`105.26 tok/s` WARM (`88.2–97.0` FRESH)**, `-np 32 NO-SPEC` **`100.03 / 119.86 tok/s`** | **`+62.6%` `pp6` · `+36.0%` Single-Stream (`>105 tok/s`!) · `1.72x` LM-Head · `40–48%` of `B200` on `4%` BW** |
| **`VMem ApexAI` (`crates/vmem-ai`, `0`-Bit-Drop Lossless on Real `DeepSeek-V4.1` & `Qwen4` `BF16` on T4)** | `PyTorch SDPA FP16` `1M` `D=512`: `195.53 ms`/L (`80 GiB` -> OOM); Raw `BF16`: `16.0 bpw`, `3.59 ms` | **`H-B&B` Exact `1M`**: **`3.058 ms` (`17.06 MiB`/L, `99.93%` skip, `Max Abs Diff = 0.00e0`)** · **`TW-DF11`**: **`11.77–12.17 bpw`** (`65,536/65,536` bit-exact, `333.9 GB/s`, `1.03x` vs Raw `BF16`, **`1.52x`** Ping-Pong) | **`63.94x` vs PyTorch SDPA (`333.4x` CPU) · `120x` less VRAM · `100%` Bit-Exact** |
| **Live `Qwen4-35B-A3B` (`23.8–29.8 GiB`) & `Qwen3.5-122B` (`34.1 GiB`) 3-Tier Overcommit (`0B` Swap)** | `29.84 GiB` `Qwen4`: CLI `3.5 / 5.1 tok/s` (`>90s` raw hang); `34.12 GiB` `122.6B`: **`SIGKILL -9`** | **`VMem` (`serve-qwen4 -np 1`)**: `IQ2_S`: **`300.04 / 40.03`** · `IQ4_XS`: **`168.47 / 17.22`** · **`122.6B`**: `0%` OOM · `EngramAccelerator`: **`100.1x` Cold-SSD (`16.1K`) / `2,271x` Warm (`365K tok/s`)** | **`48.1x` Prefill · `100.1x` Cold-SSD Engram · `0%` OOM on `122.6B`** |
| **Ring-0 `vmem_zram.sys` (Archived Baseline)** (`1.00 GiB`, `7.9M` IRPs) | `C:\` SATA SSD: `30.3 MB/s` RND4K Read; `WinSAT`: `16.98 GB/s` | `12.7 KB` `#![no_std]` `vmem_zram.sys`: `16.63 GB/s` Zero · `1,134,779 IOPS` RND4K | *Superseded in `v5.4.0` default runtime by Zero-ZRAM `HyperShift`* |
| **`HyperDIMM v2` + `HyperShift` Zero-ZRAM (`v5.4.0`)** (`128 MiB`..`4.0 GiB` + Unhooked `192 MiB` Child) | Windows `VirtualAlloc(4 GiB)`: **CRASH OOM** (`Err 1455`); Unhooked Child: `199.67 MiB` WS / `193.87 MiB` Commit | **`HyperDIMM v2`** (`9.83 MiB` `13.02x`, `650.91 GB/s` `SUM`, `655.60 GB/s` `memcpy`, `4.00 GiB -> 152.5 MiB` `0%` OOM) · **`HyperShift`**: **`60.82 MiB` WS (`-69.5%`) / `54.91 MiB` Commit (`-71.7%`), `0 B` ZRAM** | **`38.38x` `SUM` · `109.3x` `memcpy` · `100%` Bit-Exact (`3,071` VEH)** |
| **`VMem TurboFS` Explorer Shell (`v5.4.0`)** (`1,501` files / `87.4 MiB` real `C:\` SATA SSD) | Standard sequential Win32 FS (`42.5 ms` scan, `95.6 MiB/s` copy, `6,166 files/s` del) | **`TurboScan` `3.4 ms`** · **`TurboCopy` `303 MiB/s`** · **`Clone` `599 MiB/s`** · **`TurboPack .vpk` `413 MiB/s` (`167.42x` CR)** · **`Smart WOF` `-90.5%`** · **`TurboDelete` `8,509 files/s`** | **`12.55x` Scan · `3.17x` Copy · `6.3x` Clone · `167.42x` `.vpk` · `Bit-exact PASS`** |

### 3.1 Live Google Colab `NVIDIA Tesla T4 (15 GiB)` & `Qwen4-35B-A3B` (`56.38B` Total Params) Validation

*Executed directly on a Free-Tier Google Colab Linux instance (`Ubuntu x86_64`, `NVIDIA Tesla T4 15,360 MiB GDDR6` [`sm_75`, `40` SMs], `Intel Xeon @ 2.00GHz` [`2 vCPU`, `38.5 MiB` L3, AVX2/AVX-512], `12 GiB` Host RAM [`~11 GiB` available], **`0 MiB` Swap**):*

1. **Zero-Dependency Cross-Platform Linux Port & 4-Row Register-Tiled Turing `HyperVRAM` v5 (`hyperram-vram`, `hyperram-jit`, `hyperram-win11`, `hyperram-profiler`)**: All **27 crates** compile and pass on Windows & Linux `x86_64` via dynamic `dlopen("libOpenCL.so.1")`, `mmap`/`mprotect(PROT_READ | PROT_EXEC)` `W^X` JIT (`/proc/self/maps` `r-xp`), and `/proc` + `sysfs` telemetry. On **Tesla T4**, `HyperVRAM v5` pushes `Fused INT4 GEMV` (`2048 x 4096`) to **`0.0324 ms` (`1,036.39 GB/s` logical FP32 BW — `4.10x` faster than `PyTorch FP32`, `2.16x` faster than `PyTorch cuBLAS FP16`, `13.26x` faster than `GPU Unfused`, `7.09x` VRAM savings)**, hits **`1,121.77 GB/s`** (`0.1197 ms`, `Cos = 0.997095`) on real `DeepSeek-V4.1-Flash-1214` `blk.0.attn_output_a` (`8192x4096`), **`1.58-Bit TQ1_0` In-SRAM `T-MAC`** to **`0.0359 ms` (`934.16 GB/s`, `18.96x` smaller than `FP32`, `Cosine = 1.000000`)**, **`2D GQA Split-KV`** (`seq=4096`) to **`0.0446 ms` (`6.32x` vs T4 `FP32`, `5.17x` vs `PyTorch SDPA FP16`)**, **`Radix-CoW` RAG** to **`52.01x` (`477,328.6 tok/s`)**, **`Gated-DeltaNet`** to **`0.0188 ms` (`37.82x` vs `INT4` MHA, `29.10x` vs `PyTorch FP16`)**, and **`demo-opencl` Spec-Decode** to **`3,748.1 tok/s`**.
2. **Real-World `unsloth/Qwen4-35B-A3B-GGUF` (`56.38B` Params = `35B` 41-Block 256-Expert MoE + `21.4B` [`10.73 GiB`] 3-Gram PLE Engram) End-to-End Inference (`llama.cpp b13171 / b13267` + `vmem_sm75_iq_smem.cu` v6)**:

| Configuration (`Qwen4-35B-A3B`, `56.38B` Total Params) | Disk Footprint | 3-Tier Memory Placement (`VRAM <-> Host RAM <-> SSD`) | Prefill / Verify (`pp` / Live API) | Decode (`tg` / Live API) | Peak T4 VRAM | Peak Host RAM | OOM / Swap |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Config 0+ (`v5.5`): `UD-IQ1_M` + `SM75 v6` (`vmem_sm75_iq_smem.cu`, `0` Pruning)** | **`20.81 GiB`** (`10.08` + `10.73 GiB`) | `40/40` MoE+Attn in T4 VRAM (`ncmoe=0`) + **`v6` Shared IQ LUT + `VMEM_GROUP_MAX=3` Coalesced MoE + `235.8 GB/s` `Q4_K` LM-Head** + `10.73 GiB` Shielded SSD | **`pp6 163.44`** (`+62.6%`) · **`pp8 189.78`** (`+49.7%`) · **`453.05`** API / **`2,373.6`** RAG | **`105.26 tok/s`** (`-np 1` `draft-mtp` WARM; **`88.2–97.0`** FRESH) · **`58.71`** `B=1` `NO-SPEC` · **`100.03 / 119.86`** (`-np 32` `NO-SPEC`) | **`9,959–12,059 MiB`** (`65%–79%`) | **`2,380–3,059 MiB`** (`23.6%`) | **`0%` OOM (`0B` Swap)** |
| **Config 1: `UD-IQ2_S` + `VMem` (`serve-qwen4 -np 1`)** | **`23.79 GiB`** (`13.06` + `10.73 GiB`) | `40/40` MoE+Attn + single-slot `q4_0` KV in T4 VRAM (`ncmoe=0`) + `10.73 GiB` Shielded `QD=16` Engram SSD | **`284.56–300.04`** (`108.25` `pp256`) | **`39.73–40.03`** (`220` tok in `6.23s`) | **`12,907 / 15,360 MiB`** (`84.0%`) | **`2,296 MiB`** Anon | **`0%` OOM (`45.1s` boot)** |
| **Config 2 Baseline (`llama.cpp` `-lm mmap -ncmoe 15`)** | **`29.84 GiB`** (`19.11` + `10.73 GiB`) | `25/40` MoE in T4 VRAM + `15/40` MoE (`6.13 GiB`) evictable `mmap` + unshielded `POSIX_FADV_SEQUENTIAL` Engram | `25.08 ± 18.95` (`2.6–3.5` live) | `11.09 ± 2.83` (`5.1–5.3` live) | `12,945 / 15,360 MiB` (`84.3%`) | `11,268 MiB` thrash cache | `0%` OOM (`182.35s` cold) |
| **Config 2 `VMem` (`serve-qwen4 -np 1`)** | **`29.84 GiB`** (**> `26 GiB` VRAM+RAM!**) | **`29/40` MoE (`-ncmoe 11`) `O_DIRECT` GPU + `11/40` MoE (`4.79 GiB`) Locked `CPU_REPACK` THP RAM + Rust Shield & `QD=16` Engram** | **`163.67–168.47`** (**`48.1x` vs. CLI!**) | **`15.44–17.22`** (**`3.38x` vs. CLI!**) | **`14,497 / 15,360 MiB`** (`94.4%`) | **`6,900 MiB`** locked + `5.7 GiB` Engram cache | **`0%` OOM (`82.4s` boot, `0.00s` reload)** |

   - **Single-Stream `draft-mtp` Breakdown (`v6` vs Stock `b13267`, `-np 1`, `temp=0`, `cache_prompt=false`, ZERO cross-turn `ngram-mod`):** `JSON-10obj` (`n=6, p=0.55`, `acc=96.0%`): **`105.26` WARM / `88.20–96.98` FRESH** vs `77.37–84.56` (`+24.5%..+36.0%`); `Math-Algo` (`acc=90.3%`): **`99.49`** vs `83.63–86.41`; `Edit-Refactor` (`acc=85.7%`): **`95.76`** vs `74.99–77.24`; `Code-Rust` (`acc=76.0%`): **`85.04`** vs `73.82–76.49`. Full `v1 -> v6` `nsys` & `ptxas` audit in [`docs/VMEM_APEXAI_SM75_ARCHITECTURE.md`](docs/VMEM_APEXAI_SM75_ARCHITECTURE.md).
   - **`Resonant-ColSlab` (`v7` + `rtl/` + `vmem-ai`, Colab T4 `b13267` `fe1563f`, [`scripts/run_colab_resonant_v7.sh`](scripts/run_colab_resonant_v7.sh)):** **`Verilator 5.020 -Wall`** (`0` warnings, `cam_pruned=96.88%`, `ffn_burst_reduction=9.60x`) & **`Yosys 0.33` `cmos2`** (`11,660` std cells, `0` memories); **`vmem-ai bench-resonant-real`** on `Qwen4-35B-A3B` `output.weight` (`248320x2048`): `CUDA-PTX-sm75` **`16.35 -> 0.86 ms` (`19.12x`, `336.71 GB/s`, `100%` Top-5)** + `OpenCL ColSlab` **`1.43x`** (`cos=0.988766`); live `vmem_sm75_iq_smem.cu` `v7` (`0 B` spill, `<=64` regs): `nsys` cuts `output.weight` **`1,356.5 -> 154.0 us/tok` (`8.81x`)**, controlled `1590 MHz P0` `-lm dio` `llama-bench` reaches **`140.02–151.12 pp8` (`+18.1%` vs Stock `116.46–129.97`, `100%` greedy parity)** for lossless default `v7-GA` (`VMEM_PHASE_CAM=0`) and **`166.86 pp8 / 60.13 tg64`** (`10%`) or **`156.59 pp8 / 57.23 tg64`** (`15%` opt-in coherent default), and `llama-server` + external `mtp-Q4_K` hits **`60.43 pred / 122.52 prompt tok/s`** at `585 MHz`. **Blackwell `RTX PRO 6000` (`sm_120a`, `94.97 GiB` VRAM, `188` SMs, `128 MiB` L2, `D2D 1,363.8–1,372.8 GB/s`) + `v8` (`512`/`1024`-bit `Phase-CAM`, auto `q4k_grid_x=1504`, `0 B` spill / `20–40` regs):** `v7+CAM10` `tg128` **`174.55 tok/s` (`+5.2%` vs Stock `165.98`)**, `v7-GA` `-np 32` **`352.44 agg_tok/s` (`+4.0%`)**, **`v8_CAM512_15` beats `Stock` on `4/4` `draft-mtp n=6` prompts** (`JSON 355.35 [160/163]`, `Math 184.85`, `Edit 188.73 [+14.8%]`, `Code-Rust 271.60`; Stock peak pass 2 `379.23`), ext `mtp-Q4_K` **`272.31`** (`+26.2%` Rust), `dflash n=12` **`354.64 / 199.05`** (details in [`docs/VMEM_APEXAI_SM75_ARCHITECTURE.md`](docs/VMEM_APEXAI_SM75_ARCHITECTURE.md) §6–§7).
3. **`VMem ApexAI` (`crates/vmem-ai`, `100%` Lossless `0`-Bit-Drop) Verified Live on Real Frontier Weights (`Tesla T4`):**
   - **`DeepSeek-V4.1-Flash-1214` Exact `1,048,576`-Token (`1M`) Attention (native `D=512`, `1` KV head = `2,048 MiB`/L):** `H-B&B` (`<= 0.5 ULP FP16`) visits **`3/4,096` pages (`99.93%` skipped)** with a **`17.06 MiB`/L** (`682.4 MiB` across all `40` layers vs `80.0 GiB` raw OOM) VRAM envelope, executing in **`3.0580 ms`** (`0.0739 ms` Envelope + `2.9841 ms` Exact SRAM Flash) — **`63.94x` faster than unmodified `PyTorch 2.14.1+cu130 SDPA FP16` (`195.5306 ms`)** (`333.39x` CPU: `3,275.67 -> 9.83 ms`), **`Max Abs Diff = 0.00e0`, `Cosine = 1.00000000`**, Needle ranked `#0`.
   - **Untouched Real `BF16` `TW-DF11` (`65,536/65,536` Bit-Exact) + Dual-Queue Ping-Pong (`vmem-ai bench-real`):** `Qwen4-35B-A3B` `MTP-BF16.gguf` (`3.51 GiB`, 8 matrices): `264.12 -> 194.27 MiB` (**`11.77 bpw`**, `1.36x` denser, `Bit-Exact=true`), In-SRAM GEMM `3.4834 vs 3.5895 ms` (**`1.03x` faster than raw `BF16`**, `cos=1.000000`), Ping-Pong **`1.52x`** (`313.70 -> 206.13 ms`); `DeepSeek-V4.1-Flash-1214` SafeTensors (`6.91 GiB`): **`12.17 bpw`**, **`333.88 GB/s`** In-SRAM, `1.35x` Ping-Pong; `DSpark.gguf` (`7.92 GiB`): **`12.10 bpw`** (`11.63 bpw` on `attn_output_b`), `1.41x` Ping-Pong.
4. **`crates/vmem-gguf` v5.5 — Breaking the `26 GiB` Memory Ceiling & `EngramAccelerator`:**
   - **End-to-End `Qwen4-35B-A3B` (`56.38B`) & `Qwen3.5-122B` (`122.6B`) 3-Tier Overcommit (`48.1x–129x` Live Prefill, `47.45 tok/s` Decode, `0%` OOM)**: Exact worst-case tail prefix-sum `-ncmoe` placement (`-ncmoe 0` at `9,959 MiB` VRAM on `20.81 GiB` `UD-IQ1_M`, `-ncmoe 11` on `29.84 GiB` `IQ4_XS`, `-ncmoe 33` on `34.12 GiB` `Qwen3.5-122B`), `-np 1` single-slot `q4_0` KV recovery, Anti-Belady locked `2 MiB` THP `CPU_REPACK` Host RAM, Shard-1 background GPU-span eviction Shepherd, and pure-Rust `cdylib` `LD_PRELOAD` rewriting `POSIX_FADV_SEQUENTIAL -> POSIX_FADV_RANDOM` eliminate OS PageCache thrashing — reaching **`453.05 / 47.45 tok/s`** (`UD-IQ1_M`, **`2,373.62 tok/s`** cached RAG), **`300.04 / 40.03 tok/s`** (`IQ2_S`), **`168.47 / 17.22 tok/s`** (`IQ4_XS`, `0.00s` reload), and running **`122.6B` (`34.12 GiB`) `0%` OOM** at `14,391 / 15,360 MiB` VRAM where vanilla `llama.cpp` suffers `SIGKILL (-9)` in `12.7s`.
   - **Isolated `10.73 GiB` Cold-SSD Engram Benchmark (`per_layer_token_embd.weight` `IQ4_NL` `[128 x 160,003,584]`, exact `qwen4exp` 16-head 2/3-gram hash, `1,024` tokens = `16,384` head lookups)**: Naive serial `QD=1` `pread` takes `2,127.90 ms` (`481.2 tok/s`) $\to$ **`VMem EngramAccelerator` (`QD=16` LBA-coalesced + AVX2 `vpshufb` `IQ4_NL`) finishes in `44.36 ms` (`23,082.2 tok/s` = `47.97x` Cold-SSD speedup, `0.000000` error)**, and **`2.119 ms` (`483,355.8 tok/s` = `1,004.43x` Warm `AMAC+BDI` speedup, `0` disk I/O!)**.
   - **Zero-CUDA `1,036.39 GB/s` T4 GEMV & `3,748.1 tok/s` Lossless Speculative OpenCL Generation**: Streaming `Qwen4-35B-A3B`'s `96.00 MiB` `blk.0.attn_qkv_gate.weight` directly into **Tesla T4 OpenCL** hits **`647.82 GB/s` logical (`0.1555 ms` `CL_PROFILING`, `Cosine = 0.995953`)**, while `vmem-gguf demo-opencl` reaches **`18,814.2 tok/s` Batched Prefill · `1,355.9 tok/s` Fused Decode · `3,748.1 tok/s` Multi-Order (`4->1`-Gram) Lossless Speculative Decode (`2.76x`)** on `Tesla T4` with **100.000% identical speculative-vs-greedy token sequences** plus opt-in **0-ULP `Kulisch i64` determinism** across **`NVIDIA` + `AMD` + `Intel` + `CPU AVX2`**!

### 3.2 `VMem v5.0` — Multi-Fold (`3x–1,622x`) SOTA Overthrow Across AI/LLMs, Columnar Analytics, Vector Search & Storage

1. **AI / LLM Inference SOTA Overthrow (`cargo run --release -p vmem-gguf -- bench-sota-ai`, Live Dual-GPU OpenCL + 8T AVX2)**:
   - **Native Zero-Transcode `1.58-Bit` Ternary (`TQ1_0`, `1.69 bpw`) & `2-Bit Crumb` (`2.12 bpw`) In-SRAM `T-MAC` + `GpuSub2BitMoESlab` (`2048 x 4096`)**: Eliminates `2.68x` VRAM expansion to `INT4` (including `ncmoe = 0` GPU routed MoE experts) using a `1 KiB` `__local uint tq1_lut[256]` 0-integer-mul 5-trit decode table on GPU and `vpshufb` LUT accumulation on CPU — reaching **`361.73 GB/s` (`0.0928 ms`, `7.83x–11.36x` faster than `INT4`, `234x` vs. `FP32`)** for `2-Bit Crumb` and **`201.26 GB/s` (`0.1668 ms`, `4.36x–6.26x` faster than `INT4`, `Cosine = 0.999992`)** for `1.58-Bit TQ1_0` on 8T AVX2, **`1.13x–1.37x` faster** (`64.76–87.65 GB/s`) on `Intel UHD 620`, and **`1.04x–1.19x` faster** (`50.48–95.59 GB/s`, `2.68x` smaller VRAM, `Cosine = 1.000000`) on `AMD Radeon 520`.
   - **`Radix-CoW` Persistent 3-Tier (`VRAM <-> VirtualRamPool Exact CoW <-> FlashStream LeaFTL .fls`) Prefix `KV-Cache` (`0 B` Shadow RAM, `100%` Exact Greedy Parity, `8.16x` 8-Agent CoW Capacity, `WAF = 1.000`)**: Accelerates `1,032`-token Multi-Turn RAG prefill by **`42.58x` (`Radeon 520`) · `64.53x–76.15x` (`Intel UHD 620`) · `122.93x–155.24x` (`8T AVX2`)**, 8-Agent Shared System-Prompt fork by **`67,246x–156,860x`** (`0.003–0.008 ms`), and cold Tier-3 SSD `.fls` `LeaFTL` KV restore by **`20.18x–103.65x`** with atomic multi-wave `.fls` merge-compaction.
   - **16-Head Co-Tiled Matrix-Absorbed `MLA` (`DeepSeek-V2/V3/R1`, `d_c <= 256, d_rope <= 64`) & `Gated-DeltaNet` $O(1)$-VRAM Linear State (`seq_len = 8,192`, `32` Heads)**: Single-dequant-in-LDS `float4` Register-GEMM shrinks 32-head KV memory **`204.80x` (`INT4`, `1.25 MiB` vs. `256 MiB` `FP32`) to `341.33x` (`2-Bit`, `0.75 MiB`)** while outperforming 32-Head `INT4` MHA by **`2.52x` on `Radeon 520` (`3.78 ms` vs. `9.53 ms`)**, **`1.40x–1.74x` on `Intel UHD 620`**, and **`8.08x–10.33x` on `8T AVX2`**; `Gated-DeltaNet` (`0.50 MiB` = **`512.00x` smaller**) runs **`104.7x–132.4x` faster on GPU (`0.072–0.087 ms`)** and **`247x–4,949x` faster on CPU (`0.015 ms`)** (`Cosine = 1.000000`).
   - **`CATS` Dynamic `SwiGLU` Gate-Threshold Activation Sparsity (`d_model = 2048, ffn_dim = 8192`)**: Analytic zero-error `SiLU` bound pre-filtering + 4-row indexed `W4A8` `W_up` + pre-factored cache-tiled `W_down^T` accelerates FFN/MoE decode **`2.76x–3.10x` over Dense `INT4` (`86.25x` vs. `FP32`)** on `Intel UHD 620`, **`1.59x–1.75x` (`109.55x` vs. `FP32`)** on `Radeon 520`, and **`1.89x–2.12x` (`119.95x` vs. `FP32`)** on `8T AVX2`.
   - **Full 26-`GgmlType` Parser, On-Device Persistent OpenCL Graph & `1.24M–1.56M tok/s` Row-Slab Engram**: Supports all **26 `GgmlType` formats** (`IQ1_S`..`TQ2_0` + embedded `GgufBpeTokenizer`), persistent `GpuSlab3` (`0` KV host round-trip + `4 B` device argmax, boosting `UHD 620` decode `92.5 -> 692.9 tok/s`), and `64 B`-aligned `S3-FIFO` Row-Slab `EngramAccelerator` (**`113.78x` row cache density** vs. `4 KiB` OS pages, **`1,236,715–1,561,928 tok/s` warm**).
2. **Columnar Analytics, Zero-Aux `ClickBench` & `HyperVectorV4` SOTA Overthrow (`cargo run --release -p hyperram-v3 -- bench-sota-duel`)**:
   - **Overthrowing `ALP` (SIGMOD '24) & `FSST` (PVLDB '20) (`4,000,000` Rows)**: Against faithful vectorized `AlpF64Column` (`5.91 MiB` = `5.17x` CR, `1024`-elem AVX2 materializing vectors), zero-materialization **`HyperAlpHomomorphic`** compresses `2.42x` tighter (**`2.44 MiB` = `12.53x` CR**) via linear-trend `FOR+Slope` + homomorphic `i128` delta algebra, accelerating `SUM`, `COUNT BETWEEN`, and `FILTER+SUM` by **`9.58x–11.93x`**. Against `FsstSymbolColumn` (`29.72 MiB` = `3.06x` CR, branchless 8-byte word-store decode), **`HyperSymbolOrderPreservingJit`** reaches **`1.91 MiB` (`47.56x` CR = `15.5x` smaller than `FSST`)** and accelerates `COUNT EQ`, `LIKE 'prefix%'`, and `FILTER + GROUP BY + SUM` by **`18.48x–1,622.37x` (1T) / `8.71x–897.33x` (8T)** (gracefully falling back to `UnboundedFsst` when `K > 65,536`, verified at `K = 100,123` under `<= 64 MiB` commit).
   - **Zero-Aux `ClickBench` (`29.48 MiB`), `301.16 GB/s` `SpinParkPool` & Closing All 3 Former v4 CPU Gaps**: Deleting `+11.60 MiB` duplicate auxiliary projections shrinks `HyperClickBenchTable` (`4M` rows) from `42.88 -> 29.48 MiB` (**`3.23x` vs. `95.37 MiB` Raw, `0.00 MiB` aux bloat**) while `JitVarPforFilterGroupBySum` + cache-aligned `SpinParkPool` deliver **`4.14x–33.79x` (1T) / `3.45x–41.56x` (8T)** speedups and boost `VarWidthPfor` 8T `sum_u64_mt` to **`301.16 GB/s`**. `JitFusedExprU8` (**`75.28 GB/s` vs. `NativeU8` `73.46 GB/s`**), `Presence256` (`139.83 GB/s` wide-span `DotI8`), and **`HyperVectorV4`** (`2-Stage Orthogonal FWHT + 32x RaBitQ vpshufb + O(log N) AMAC-Vamana`, **`117.8K QPS` 1T / `566.8K QPS` 4T**, defeating `FaissIvfSq8` at **every single `nprobe in [1..64]`** and **`21.21x–32.62x`** @ `R@10 >= 0.99`) close all three former CPU boundary gaps (§7.1, §7.3, §7.4).
3. **Storage & AI-Checkpoint SOTA Overthrow (`cargo run --release -p flashstream-engine -- benchmark-all`)**:
   - **Direct-DMA `IoRing` / `io_uring` + On-Disk `O(1)` `LeaFTL` + AVX2 IEEE-754 `Byte-Shuffle + 4-Way rANS`**: `SuperblockStreamWriter` bounds superblock RAM to `<= 16 MiB` via dynamic Windows 11 `KernelBase.dll` `CreateIoRing` (`FILE_FLAG_NO_BUFFERING`) and Linux `io_uring` (`O_DIRECT`), paired with `SuperblockFileReader` (`< 1 ms` `O(1)` mount). AVX2 `vpshufb` 1-bit IEEE-754 exponent-isolating `ByteShuffle2Bf16Exp` (`8.96 GB/s` shuf / `8.11 GB/s` unshuf) and `ByteShuffle4Fp32Exp` (`9.30 / 8.04 GB/s`) feeding `LZ4 + 4-way rANS` shrink **`BF16` LLM KV/Weights `2.00x` smaller than `LZ4`** (`1.76 MB` vs. `3.52 MB`, `1.44x` vs. `Zstd`-like), **`FP32` AI Checkpoints `2.13x` smaller** (`1.32 MB` vs. `2.82 MB`), and **`u32/FP32` Embedding/Column Streams `3.43x–10.60x` smaller** (`1.07 MB` vs. `3.66 MB`), backed by `12`-generation OOB Coset (`8c+1m / 4c+1m`) QLC `WOM-v`.

### 3.3 Independent Competitive Validation Against Unmodified Upstream SOTA Systems

*Verified byte-for-byte (`SHA-256`, `f64` err `< 1e-7`, exact `COUNT`/`SUM`/`GROUP BY`, `FAISS Flat R@10 >= 0.999`) via [`validation/run_independent_validation.py`](validation/run_independent_validation.py) against unmodified PyPI packages on both **Google Colab (`Tesla T4` + `Xeon 2 vCPU`)** and **GitHub Actions Azure (`Xeon Platinum 8573C 4 vCPU`, Run `#49068955928`)** — full tables in [`validation/RESULTS_REPORT.md`](validation/RESULTS_REPORT.md).*

| Upstream Competitor (Unmodified PyPI) | Dataset / Workload | Upstream Result | **`VMem v5.0.0` Result** | Verified Speedup / Compression |
| :--- | :--- | :--- | :--- | :---: |
| **`DuckDB 1.3.2 / 2.0.1`** *(C++ Vectorized; `PRAGMA storage_info` confirmed native `ALP`, `Dictionary`, `BitPacking`)* | `ALP 4M f64` (`Q1–Q3`) · `FSST 2M URLs` (`Q1–Q3`) · `ClickBench 4M` (`CB-Q1..Q4`) | `Mem`: `1.69–70.10 ms`; `Disk`: `2.68–58.79 ms` (`89.51 MiB` `.duckdb`) | **`0.017–9.42 ms`** (`ALP 2.44 MiB`, `FSST 1.91 MiB`, `CB 29.48 MiB`) | **`3.42x–1,971.16x` faster** (`1490.7x` vs Disk `LIKE`) |
| **`PyArrow 23 / 26 Parquet-ZSTD`** | `ALP 4M f64` (`30.52 MiB`) · `FSST 2M URLs` (`91.04 MiB`) | `7.09 MiB` (`ALP`) · `4.34 MiB` (`FSST`) | **`2.44 MiB` (`ALP`) · `1.91 MiB` (`FSST`)** | **`2.91x` & `2.27x` smaller** (queryable without unpack!) |
| **`Meta FAISS 1.16.1` (`faiss-cpu`)** | `16,384 x 128d` `IVF64,SQ8` (`L2` & `IP`, `np=1..64`) | `Xeon 8573C`: `10.4K–260K QPS` (`R@10 0.906–0.977`) | **`HyperVectorV4`**: **`357K–391K QPS` 4T** (`R@10 0.964–0.995`) | **`1.38x–3.91x` 4T** *(Uncompressed `HNSW32` wins at high `np>=16`)* |
| **`liblz4` · `zstd -9` · `C-Blosc2 4.17.0`** | `4 MiB` `BF16 KV`, `FP32 Ckpt`, `u32/FP32 Emb` | `Blosc2(BITSHUF+ZSTD)`: `1.90 / 1.49 / 1.49 MB`; `zstd-L9`: `2.06 / 1.66 / 2.24 MB` | **`FlashStream ByteShuffle + rANS4`**: **`1.76 / 1.32 / 1.07 MB`** | **Beats ALL 7 upstream codecs** (`1.06x–3.31x` smaller) |
| **`PyTorch 2.14.1+cu130` (`cuBLAS`/`SDPA`)** | `Tesla T4` (`GEMV`, `MHA`, `GQA`, `seq=8192`, `SwiGLU`) | `FP16`: `0.0701 / 0.1286 / 0.2306 / 0.5471 / 0.4075 ms` | **`VMem OpenCL`**: **`0.0324 / 0.0600 / 0.0446 / 0.0188 / 0.1815 ms`** | **`2.14x–5.17x` faster vs `PyTorch FP16` (`29.1x` DeltaNet)** |

### 3.4 `VMem v5.1` — 3-Layer Windows 11 Ring-0 Kernel RAM Expansion (`vmem_zram.sys`) & Slot-2 `HyperDIMM` (`vmem-dimm`)

*Full architectural & stress-test monograph in [`docs/VMEM_ZRAM_HYPERDIMM_REPORT.md`](docs/VMEM_ZRAM_HYPERDIMM_REPORT.md), verified directly on `Intel Core i5-8250U` (`11.87 GiB` DDR4-2400, `6.00 MiB` L3, Windows 11 Build `26100`) against official **Microsoft `WinSAT.exe mem` (`16,984.92 MB/s`)**, **McCalpin `STREAM` (`OpenMP 8T`, `768 MiB = 128x L3`: `Copy = 11,992.93 MB/s`, `Triad = 11,096.30 MB/s`)**, **`MBW` (`15,114.69 MB/s` RW)**, **`LMbench lat_mem_rd` (`L1 = 1.24 ns` -> `DDR4 = 107.03 ns`)**, **`DiskSpd / CrystalDiskMark` (`FILE_FLAG_NO_BUFFERING`)**, and standalone C **`stress-ng --vm` overcommit torture**:*

1. **Zero-ZRAM Ring-3 Architecture (`0%` App Freeze, `0%` SSD Swap Wear, `~8.4 MB` Tray App)**:
   - **`HyperDIMM v2` 64-Stripe Ring-3 Engine (`codec.rs`, `dimm.rs`)**: 8-variant `CompressedGranule` (`Zero`, `RepeatU64`, `ForSlopeU32`, `VarPforU32`, `ByteShuffleLz` `BF16`/`FP32`, `Bdi16` + 4K `SubPage4K` entropy-gated `Lz4`/`Raw`, `SpilledDeltaLz`, `Tier4FlashSpill`), `64`-stripe page-fault engine, `CLOCK` eviction, stride fault-ahead, 16-shard Auto-CoW Dedup (`content_hash64`), Tier-4 `2 MiB` `.fls` `FlashSpillStore` (`SHA-256` verified), and 3-way zero-fault DMA `dimm_memcpy` — shrinking `128 MiB -> 9.83 MiB` (**`13.02x`**) at **`650.91 GB/s` `SUM` (`38.38x`)**, **`655.60 GB/s` `memcpy` (`109.3x`)**, and running **`4.00 GiB` in `152.5 MiB` (`26.9x`)** where Windows native allocation hits OOM (`Win32 Err 1455`).
   - **`VMem HyperShift` (`hypershift.rs`, `injector.rs`, `os_pager.rs`)**: Eliminates synthetic ZRAM swap queues. Safely filters running processes (blocking `WoW64`, `ACG`, signed system/anti-cheat binaries, and active browsers), compresses committed private `VirtualAlloc` chunks into `HyperDIMM v2` granules, decommits tail pages, and restores accessed pointers on-demand via `VEH` (`PARASITIC_FAULT_CB`). Live unhooked `192 MiB` child test (`PID 13152`): Physical Working Set **`199.67 -> 60.82 MiB` (`-69.5%`)**, Windows Commit **`193.87 -> 54.91 MiB` (`-71.7%`, `0 B` ZRAM)**, `3,071` VEH restores **`100%` Bit-Exact PASS**.
   - **Archived Kernel Option (`crates/vmem-zram`)**: The `12.7 KB` `#![no_std]` 64-stripe WDM driver (`vmem_zram.sys`: `16.63 GB/s`, `1,134,779 IOPS`) remains audited in-repo for specialized kernel deployments while remaining **inactive by default** in `v5.4.0`.
2. **`VMem TurboFS` + Non-Admin Windows Explorer Context Menu (`turbo_fs.rs`, `shell_ext.rs`, `vmem-shell.exe`)**:
   - Registers per-user `HKCU` Windows Explorer menu verbs (`0` DLL injection into `explorer.exe`) delivering real-disk SATA SSD speedups (`1,501` files / `87.4 MiB`, **100% Bit-Exact PASS**): **`TurboScan` `3.4 ms` (`12.55x`)**, **`TurboCopy` `303 MiB/s` (`3.17x`)**, **`Instant Clone` `599 MiB/s` (`6.3x`)**, **`TurboPack .vpk` `413 MiB/s` (`167.42x` CR)**, **`Smart WOF` `-90.5%` disk (`0%` read bloat)**, and **`TurboDelete` (`NtSetInformationFile(64)`) `8,509 files/s` (`1.38x`)**.

---

## 4. Full 27-Crate Zero-Dependency Workspace Map / Bản Đồ 27 Crate

Every crate under [`crates/`](crates/) uses pure Rust `std` or `#![no_std]` (`edition = "2021"`) with **zero external dependencies**:

| Layer / Nhóm | Crate Path | Key Components & Responsibilities |
| :--- | :--- | :--- |
| **FlashStream Storage (5)** | [`crates/vector-cdc`](crates/vector-cdc) | Hashless AVX2/scalar extremum Content-Defined Chunking (`4.35 GB/s`), `fast_hash64`, Streaming `1 MiB` + `SHA-NI` / `AVX2 8-Way` `SHA-256` |
| | [`crates/delta-lz`](crates/delta-lz) | $O(1)$ `EntropyGate`, shift-invariant SIMD `Odess`, AVX2 IEEE-754 `rol16/rol32` `Byte-Shuffle` (`9.3 GB/s`), Delta, LZ4 & 4-Way `rANS` |
| | [`crates/midas-store`](crates/midas-store) | `MidasClassifier` ($K=4$ `FDP`), `<= 16 MiB` Win11 `IoRing` / Linux `io_uring` Direct-DMA `SuperblockStreamWriter`, `O(1)` On-Disk `LeaFTL` `SuperblockFileReader` |
| | [`crates/nand-womv`](crates/nand-womv) | `QlcNandSimulator` (FDP, Greedy GC, `12`-gen OOB Coset `8c+1m/4c+1m` $q=16$ `WOM-v` monotonic coding) & `UsbTransferSim` |
| | [`crates/flashstream-engine`](crates/flashstream-engine) | Multi-threaded `.fls` `pack` / `unpack` / `sync` CLI (Zip-Slip/Bomb guarded) & 5-bench QLC + AI-checkpoint `ByteShuffle+rANS4` suite |
| **HyperRAM Core (4)** | [`crates/hyperram-simd`](crates/hyperram-simd) | `SimdForArray` (`0..=32b` FoR+AVX2), `SimdForSlopeArray` (`FOR+Slope`), `bdi_simd`, `BytePlanePage`, 16-lane `fast_page_hash64` |
| | [`crates/hyperram-pool`](crates/hyperram-pool) | `100%` safe Rust 8-mode `BdiPage` (`ZeroMask8`, `FloatExpSplit`), `VirtualRamPool` (`Zero` + `Exact CoW` + monotonic lazy `CLOCK`) |
| | [`crates/hyperram-win11`](crates/hyperram-win11) | Win32 Flex-Mode X-Ray, `SeLockMemoryPrivilege` `2 MiB` Large-Page dual-channel sieve, `!Send` `ThreadAffinityGuard`, `[FG-PROTECTED]` reclaimer |
| | [`crates/hyperram-engine`](crates/hyperram-engine) | `#![forbid(unsafe_code)]` `O(1)` `LeaFTL`-mounted 4-tier SHA-256 spill store, live Windows 11 `status`, `optimize`, `benchmark-all` CLI |
| **HyperRAM v2 Algebra & JIT (8)** | [`crates/hyperram-profiler`](crates/hyperram-profiler) | `pdh.dll` EMI Intel RAPL (`3.6e-9 J`, `0.19%` power-verified), `RDTSCP`, `QueryThreadCycleTime`, `IOCTL_DISK_PERFORMANCE` |
| | [`crates/hyperram-algebra`](crates/hyperram-algebra) | `SplitPlanePfor` (`8+4` physical plane separation, homomorphic `vpsadbw`) & `QuantizedVectorStore` |
| | [`crates/hyperram-competitors`](crates/hyperram-competitors) | Vectorized SOTA baselines: `ALP` (SIGMOD '24), `FSST` (PVLDB '20), `FastLanes-1024` (PVLDB '23), `VortexCascade`, `NativeU8/16/32` |
| | [`crates/hyperram-bitslice`](crates/hyperram-bitslice) | `BsiColumn` (`BitWeaving-V` vertical bit-sliced arithmetic & predicate evaluation) |
| | [`crates/hyperram-jit`](crates/hyperram-jit) | Runtime Win64/Linux `W^X` (`0x20`/`r-xp`) 16-YMM VEX-AVX2 + 4-byte `EVEX` (`AVX-512`) JIT compiler (`JitFusedExprU8` `75.28 GB/s`) |
| | [`crates/hyperram-prefetch`](crates/hyperram-prefetch) | 3-stage `AMAC` state machine (`CompactBdiArena` 8-mode) & linearizable 64-shard `ConcurrentRamPool` (`100%` cross-shard CoW) |
| | [`crates/hyperram-adaptive`](crates/hyperram-adaptive) | `< 5 ms` hardware micro-calibrator, 4-term cost model & 2-competitive `AdaptiveBlockController` v5 |
| | [`crates/hyperram-v2`](crates/hyperram-v2) | 60s sustained RAPL verifier, `4 GiB` scale sweep, physical SSD duel, `HyperColumnDB` (50M) & `HyperVectorKV` |
| **HyperRAM v5 & HyperVRAM (6)** | [`crates/hyperram-varpfor`](crates/hyperram-varpfor) | 13-width Lagrangian `VarWidthPforColumn` + cache-padded `SpinParkPool` (`301.16 GB/s` 8T) |
| | [`crates/hyperram-jit-fusion`](crates/hyperram-jit-fusion) | Zero-materialization `W^X` `JitVarPforFilterGroupBySum` (`65,536` groups), `Presence256` (`139.83 GB/s`) & `JitFusedFilterDotI8` |
| | [`crates/hyperram-sched`](crates/hyperram-sched) | `AmacAutoTuner` (`3.97 ms` VIPT/LFB sweep) & live Intel RAPL Pareto/Ski-Rental `HeteroEnergyScheduler` |
| | [`crates/hyperram-faiss-duel`](crates/hyperram-faiss-duel) | `HyperVectorV4` (`2-Stage FWHT + 32x RaBitQ vpshufb + O(log N) AMAC-Vamana`, `SpinParkVectorPool`) & `HyperVectorV3` vs. `FAISS` |
| | [`crates/hyperram-vram`](crates/hyperram-vram) | 3-Vendor OpenCL 1.2/3.0 (`ClSvmBuffer`, 2D GQA Split-KV, `Quest` Page-Skip, `FWHT-KIVI-QJL` `14x`), `CUDA PTX` (`sm_52..90`), CPU `W4A8` & `T-MAC` |
| | [`crates/hyperram-v3`](crates/hyperram-v3) | Unified 8-suite low-commit (`<= 140 MiB` `SuiteMemGuard`) CPU + RAPL + Dual-GPU + Zero-Aux `ClickBench` + `ALP`/`FSST` SOTA Duel CLI |
| **Frontier GGUF, `SM75+` CUDA & `VMem ApexAI` (2 + `rtl/`)** | [`crates/vmem-gguf`](crates/vmem-gguf) | All **26 `GgmlType` quants** + `GgufBpeTokenizer`, **`cuda/vmem_sm75_iq_smem.cu` `v6`/`v7`** (`0 B` spill Turing `SM75+` `LD_PRELOAD` accelerator: `235.8 GB/s` `Q4_K` LM-head + `VMEM_GROUP_MAX=3` shared-LUT MoE + `MMQ` + `v7` `Gate-Abort`/`DownZeroSkip` & dynamic `[gmin,gmax]` `128`-bit L2 `Phase-CAM` [`phase_cam_pct=15` coherent opt-in, `enable_phase_cam=false` lossless default], auto-preloaded by `qwen4_driver.rs`), Native `1.58-Bit TQ1_0` / `2-Bit` `T-MAC`, `Radix-CoW` 3-Tier `.fls` Prefix KV, 16-Head `MLA` + `Gated-DeltaNet`, `CATS` SwiGLU, `0-ULP` `Kulisch i64`, `EngramAccelerator`, & 3-Tier `56.38B`–`122.6B` Overcommit |
| | [`crates/vmem-ai`](crates/vmem-ai) + [`rtl/`](rtl/resonant_colslab_top.v) | **`VMem ApexAI` & `Resonant-ColSlab` (`100%` Lossless Core + Hardware RTL):** In-SRAM **`TW-DF11`** (`65,536/65,536` bit-exact `BF16`/`FP16`, `11.77–12.17 bpw`, adaptive `256/512/1024` warp tiles), **`H-B&B` Exact `1M`-Context Attention** (`<= 0.5 ULP FP16`, `63.94x` vs PyTorch SDPA on `D=512` `DeepSeek-V4.1`), **Dual-Queue Ping-Pong `DMA || Compute`** (`1.35x–1.52x`), **Single-Pass Exact Tree Speculation**, **`Resonant-ColSlab` (`L2PhaseCamIndex`, `ColSlabDeltaFfn`, `CUDA-PTX-sm75` `19.12x` on `Qwen4`)**, synthesizable CMOS Verilog ([`rtl/resonant_colslab_top.v`](rtl/resonant_colslab_top.v), `Verilator 5.020 -Wall` `0` warn, `Yosys 0.33` `11,660` std cells), and real `.gguf`/`.safetensors` `bench-real` / `bench-resonant-real` |
| **Ring-0 Kernel Swap & Slot-2 `HyperDIMM` (2)** | [`crates/vmem-zram`](crates/vmem-zram) | **`12.7 KB` `#![no_std]` 64-Stripe Pure-Rust Windows 11 x64 Ring-0 WDM Swap Driver (`vmem_zram.sys`) & Linux `vmem_zram.ko`**: zero-`.rlib` panic-free link to `ntoskrnl.lib`, `IRP_MJ_PNP` `NtCreatePagingFile` (`+7.0 GiB` live Commit), `Zero`/`Same64`/`BDI-16`/`LZ4K` (`16.63 GB/s`, `1,134,779` RND4K IOPS; Linux `19.36 GB/s`, `4.62M` IOPS) |
| | [`crates/vmem-dimm`](crates/vmem-dimm) | **`v5.5.2` Pure Ring-3 `HyperDIMM v2` (64-Stripe 8-Variant Codec + 16-Shard Auto-CoW + Tier-4 `.fls` + Linux atomic `mremap`), Deadlock-Free Zero-ZRAM `VMem HyperShift` (`SuspendedSiblings` stack micro-pause + MCP/compiler denylist + `VEH` + PE64 IAT `HeapReAlloc`), `SeDebugPrivilege` Session-0 Services Sweep (`Dịch vụ Windows & Nền`), `VMem TurboFS` + Non-Admin `HKCU` `vmem-shell.exe` Explorer Menu & C/Python SDK** |

---

## 5. One-Command Quick-Start / Hướng Dẫn Biên Dịch, Kiểm Thử & Benchmark

### Prerequisites / Yêu cầu Hệ thống
- **Rust Toolchain** (`cargo >= 1.75`, `edition = "2021"`). **Zero internet access or external packages required** (`0` `crates.io` dependencies).
- **OS & Hardware:** **Windows 10 / 11 `x86_64`** and **Ubuntu / Linux `x86_64`** (runtime AVX2 dispatch with bit-identical scalar fallbacks; `W^X` AVX2 JIT via `VirtualAlloc`/`VirtualProtect` on Windows and `mmap`/`mprotect` + `/proc/self/maps` verification on Linux; `hyperram-vram` dynamically probes `OpenCL.dll` / `libOpenCL.so.1` across **NVIDIA CUDA (`Tesla T4`), AMD GCN/RDNA, and Intel UMA GPUs** and degrades gracefully to CPU AVX2 on headless CI runners).
- **Low-Commit Memory Discipline (`-j 2`):** On machines with tight free virtual commit (`< 2 GiB`), pass `-j 2` and `--test-threads=1` so parallel `rustc` / test runners stay well below commit limits.

### A. Unified Workspace Build & Test / Kiểm Thử Toàn Bộ 27 Crate

```powershell
# Type-check all 27 crates and targets (0 warnings):
cargo check --workspace --all-targets -j 2

# Run the entire 27-crate release test suite (bit-exact + TW-DF11 65,536-pattern + H-B&B 1M + Ring-0 zram codec + Atomic Demand-Paged Slot-2 + W^X ABI canaries + Multi-GPU OpenCL):
cargo test --workspace --release -j 2 -- --test-threads=1
```

### B. Flagship `HyperRAM v5`, SOTA `ALP`/`FSST` Duel & Dual-GPU `HyperVRAM` Benchmarks (`hyperram-v3`)

```powershell
# Run all 8 flagship v5 + SOTA Duel + Dual-GPU OpenCL suites sequentially (peak commit delta <= 140 MiB):
cargo run --release -j 2 -p hyperram-v3 -- run-all

# Or execute individual research suites:
cargo run --release -j 2 -p hyperram-v3 -- bench-dist-c
cargo run --release -j 2 -p hyperram-v3 -- bench-jit-fusion
cargo run --release -j 2 -p hyperram-v3 -- bench-amac-autotune
cargo run --release -j 2 -p hyperram-v3 -- bench-energy-sched
cargo run --release -j 2 -p hyperram-v3 -- bench-clickbench
cargo run --release -j 2 -p hyperram-v3 -- bench-faiss-duel
cargo run --release -j 2 -p hyperram-v3 -- bench-hypervram
cargo run --release -j 2 -p hyperram-v3 -- bench-sota-duel
```

### C. Live Windows 11 RAM/Flex-Mode X-Ray, Safe Working-Set Optimizer & 4-Tier Spill (`hyperram-engine`)

```powershell
# Live Physical RAM, Virtual Commit, 4+8 GiB Flex-Mode spill risk, CPU L1/L2/L3 & Top-15 processes:
cargo run --release -j 2 -p hyperram-engine -- status

# Read-only audit of reclaimable idle background working sets (default --dry-run, touches 0 processes):
cargo run --release -j 2 -p hyperram-engine -- optimize

# Safely reclaim idle background frames (protects [FG-PROTECTED] active window & all critical NT processes):
cargo run --release -j 2 -p hyperram-engine -- optimize --apply

# Run 4 out-of-L3 hardware benchmarks (128 MiB AVX2 wall, 64 MiB BDI+CoW pool, 4-tier QLC spill, self-trim):
cargo run --release -j 2 -p hyperram-engine -- benchmark-all
```

### D. `FlashStream` Sequential `.fls` Backup/Sync & QLC Endurance Suite (`flashstream-engine`)

```powershell
# Run all 4 storage & 5-layer QLC NAND ablation benchmarks (auto-cleans temp folders via RAII):
cargo run --release -j 2 -p flashstream-engine -- benchmark-all

# Pack, verify/unpack (per-chunk SHA-256), and incrementally delta-sync real directories:
cargo run --release -j 2 -p flashstream-engine -- pack "D:\my_project" "E:\backup\project_v1.fls"
cargo run --release -j 2 -p flashstream-engine -- unpack "E:\backup\project_v1.fls" "D:\restored_project"
cargo run --release -j 2 -p flashstream-engine -- sync "D:\my_project_v2" "E:\backup\project_v1.fls" "E:\backup\project_v2.fls"
```

### E. 60-Second Sustained RAPL Torture, `4 GiB` Scale Sweep & Physical SSD Duel (`hyperram-v2`)

```powershell
# Run full v2 verification (includes real 60-second continuous 8T RAPL thermal test + C:/D: SSD sync_all duel):
cargo run --release -j 2 -p hyperram-v2 -- run-all
```

### F. `VMem ApexAI` (`vmem-ai`), `Resonant-ColSlab` (`v7` + `rtl/`) & Zero-CUDA GGUF (`vmem-gguf`)

```powershell
# 1. VMem ApexAI (100% Lossless 1M-Context H-B&B, TW-DF11 BF16/FP16, Dual-Queue Ping-Pong & Resonant-ColSlab):
cargo run --release -j 2 -p vmem-ai -- bench-all
cargo run --release -j 2 -p vmem-ai -- bench-resonant --vocab 65536 --dim 1024 --ffn 2048 --bits 128 --topk-pct 4
cargo run --release -j 2 -p vmem-ai -- bench-resonant-real path/to/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf --bits 128 --topk-pct 5
cargo run --release -j 2 -p vmem-ai -- bench-1m-exact --tokens 1048576 --dim 512 --needle 524288
cargo run --release -j 2 -p vmem-ai -- bench-real path/to/mtp-Qwen4-35B-A3B-BF16.gguf

# 1b. Full Linux / Colab Resonant-ColSlab verification (Verilator -Wall + Yosys cmos2 + vmem-ai + SM75 v7 llama-bench):
bash scripts/run_colab_resonant_v7.sh

# 2. Live v5 SOTA AI Overthrow benchmark (1.58-Bit TQ1_0 / 2-Bit T-MAC, Radix-CoW 3-Tier KV, MLA + Gated-DeltaNet, CATS SwiGLU):
cargo run --release -j 2 -p vmem-gguf -- bench-sota-ai
cargo run --release -j 2 -p vmem-gguf -- demo-opencl

# 3. Inspect any real single/multi-shard .gguf (e.g. Qwen4-35B-A3B) & benchmark 10.73 GiB EngramAccelerator:
cargo run --release -j 2 -p vmem-gguf -- inspect path/to/model-00001-of-00002.gguf 14912 11000
cargo run --release -j 2 -p vmem-gguf -- bench-engram path/to/model-00001-of-00002.gguf 512 16

# 4. Run or serve Qwen4-35B-A3B (auto-preloads libvmem_sm75_iq_smem.so on Linux when present / VMEM_SM75_IQ_SMEM_SO set):
cargo run --release -j 2 -p vmem-gguf -- serve-qwen4 path/to/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf path/to/llama_bin 127.0.0.1:8080 4096 14912 11000
```

*To build the standalone `~14s` Turing `SM75+` `v6` accelerator (`libvmem_sm75_iq_smem.so`) against `llama.cpp b13267` for `>105 tok/s` single-stream on `Tesla T4`, see [`docs/VMEM_APEXAI_SM75_ARCHITECTURE.md`](docs/VMEM_APEXAI_SM75_ARCHITECTURE.md#4-exact-reproduction-build--run-commands).*

### G. Independent Competitive Validation (`DuckDB`, `PyArrow`, `FAISS`, `zstd`, `Blosc2`, `PyTorch CUDA`)

```bash
cargo build --release -p hyperram-v3 -p flashstream-engine -p vmem-gguf
pip install duckdb pyarrow faiss-cpu zstandard lz4 blosc2 numpy
python3 validation/run_independent_validation.py --md-out validation_report.md
```

### H. Pure Ring-3 `HyperDIMM v2`, Zero-ZRAM `HyperShift`, `TurboFS` Explorer & SDK (`vmem-dimm`, `vmem-shell`)

See [**`QUICKSTART.md`**](QUICKSTART.md) for 1-click `.zip`/`.tar.gz` usage, native Explorer context menu (`vmem-shell.exe`), and C99/C++17 (`include/vmem_dimm.h`) + Python (`sdk/python/vmem_accel.py`) integration:

```powershell
# 1. Launch Zero-Admin Ring-3 HyperShift & TurboFS Studio / Tray App (0% UAC, 0 B ZRAM):
cargo run --release -j 2 -p vmem-dimm

# 2. Prove Live Unhooked Process HyperShift Transmutation (192 MiB -> -69.5% WS, -71.7% Commit, 0 B ZRAM):
cargo run --release -j 2 -p vmem-dimm -- hypershift-test --mib 192

# 3. Verify 64-Stripe HyperDIMM v2, 4 GiB Arena & Zero-Dependency Python 3 ctypes SDK:
cargo run --release -j 2 -p vmem-dimm -- bench --mib 128 --iters 8
cargo run --release -j 2 -p vmem-dimm -- arena --gib 4
python sdk/python/vmem_accel.py --self-test

# 4. Run Real-Disk VMem TurboFS vs Explorer Benchmark & Manage Non-Admin HKCU Context Menu:
cargo run --release -j 2 -p vmem-dimm -- explorer-bench --files 1500 --large-mib 64
cargo run --release -j 2 -p vmem-shell -- install
```

---

## 6. Academic Citation (BibTeX) / Trích Dẫn Học Thuật

If you refer to, build upon, or benchmark against **VMem (`HyperRAM`, `HyperVRAM`, `FlashStream`, `HyperDIMM`, or `vmem_zram.sys`)** in academic publications, theses, or technical reports, please cite ([`CITATION.cff`](CITATION.cff)):

```bibtex
@software{bui2026vmem,
  author       = {Bui, Gia Bao},
  title        = {{VMem --- Virtual Memory: Unified Decompression-Free SIMD RAM, Dual-GPU VRAM, Ring-0 Compressed Swap, and Zero-Wear Flash Storage Hierarchy}},
  year         = {2026},
  month        = {12},
  version      = {5.5.0},
  publisher    = {GitHub},
  url          = {https://github.com/baobao1044/VMem},
  note         = {GitHub: @baobao1044. Dual-licensed under PolyForm-Noncommercial-1.0.0 and VMem Commercial License}
}
```

---

*Copyright (c) 2026 **Bui Gia Bao (`@baobao1044`)**. All Rights Reserved. Licensed under [`PolyForm-Noncommercial-1.0.0`](LICENSE) for non-commercial research/educational use with attribution, or [`LicenseRef-Commercial`](LICENSE-COMMERCIAL.md) for commercial use.*
