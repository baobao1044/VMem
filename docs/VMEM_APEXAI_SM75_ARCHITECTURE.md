# VMem v5.5.0 Architecture & Hardware Report: `VMem ApexAI` (100% Lossless `1M`-Context & `TW-DF11`) and Turing `SM75+` Straggler-Free Coalesced MoE + `235.8 GB/s` LM-Head Accelerator

**Author:** Bui Gia Bao (`@baobao1044`)  
**Repository:** [`https://github.com/baobao1044/VMem`](https://github.com/baobao1044/VMem)  
**Version:** `v5.5.0` — December 2026  
**Key Source Files:** [`crates/vmem-ai/`](../crates/vmem-ai/), [`crates/vmem-gguf/cuda/vmem_sm75_iq_smem.cu`](../crates/vmem-gguf/cuda/vmem_sm75_iq_smem.cu), [`crates/vmem-gguf/src/qwen4_driver.rs`](../crates/vmem-gguf/src/qwen4_driver.rs), [`crates/vmem-dimm/src/os_pager.rs`](../crates/vmem-dimm/src/os_pager.rs)

---

## Executive Summary

`VMem v5.5.0` extends the zero-dependency 27-crate **VMem** hierarchy with two frontier AI architectures — plus a kernel-atomic Linux demand-paging fix in `vmem-dimm` — verified live on real multi-billion-parameter weights (`unsloth/Qwen4-35B-A3B-GGUF` `56.38B`, `DeepSeek-V4.1-Flash-1214` SafeTensors/DSpark GGUF) on a free `70W` Google Colab **`NVIDIA Tesla T4`** (`15,360 MiB` GDDR6, `320 GB/s` peak / `243.7 GB/s` measured D2D `cudaMemcpy`, `2 vCPU`, `12.7 GiB` RAM, **`0 B` Swap**), with **zero neuron pruning, zero expert dropping, zero synthetic weight truncation, and zero cross-turn `ngram-mod` cheating**:

1. **Breaking `100 tok/s` Single-Stream on Real `56.38B` `Qwen4-35B-A3B` on a Free `70W` `Tesla T4` (`crates/vmem-gguf/cuda/vmem_sm75_iq_smem.cu` v6):**
   - Guided by `nsys --cuda-graph-trace=node` silicon attribution on `llama.cpp b13267`, `libvmem_sm75_iq_smem.so` (`v6`) replaces three Turing `sm_75` bottlenecks via a zero-alloc, CUDA-Graph-safe, `0`-byte-spill (`55–64` regs across all `11/11` kernels) 3-path `LD_PRELOAD` accelerator (auto-discovered by [`qwen4_driver.rs`](../crates/vmem-gguf/src/qwen4_driver.rs)):
     - **Path 1 (`vmem_q4k_b1_sy_persist`, `55` regs, `0 B` spill):** Accelerates the `286.06 MiB` `output.weight` (`248,320 x 2048` `Q4_K`) LM-head from `2.083 ms` (`137.3 GB/s` under `70W` TDP throttle) down to **`1.213 ms` (`235.8 GB/s` = `96.8%` of raw D2D `cudaMemcpy`, `1.72x` faster)**.
     - **Path 2 (Selective Tiled `dp4a` `MMQ` at `B >= 6`, `VMEM_MMQ_MODE=2`):** Routes dense `!ids && !fusion` `Q4_K` and large `Q5_K` (`ne01 >= 2048`) to `ggml_cuda_mul_mat_q` (`1.47x` faster on `Q4_K`) while keeping `Q8_0` and small `Q5_K` on `MMVQ` (avoiding the `1.73x` `stream_k_fixup` regression).
     - **Path 3 (`vmem_mul_mat_vec_q_moe_smem_v6`, `61–64` regs, `0 B` spill):** Caches `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ1_S`/`IQ1_M` quantization grids in `__shared__` memory (preserving Turing's full `64 KiB` L1 cache) and coalesces hot MoE experts with **straggler-free `VMEM_GROUP_MAX = 3` leader election** (`rank % 3 == 0`, single weight pass ALWAYS, `100.000%` `517/517`-char bit-exact parity).
   - **Live Verified End-to-End Throughput (`Qwen4-35B-A3B` `UD-IQ1_M` `20.81 GiB`, `0` pruning, `0` cross-turn n-gram):**
     - **`llama-bench`**: `pp6` **`163.44 ± 1.9 tok/s`** (`+62.6%` vs warm Stock `100.51`, `+134.5%` vs cold Stock `69.69`), `pp8` **`189.78 ± 0.3 tok/s`** (`+49.7%`), `tg32` (`B=1` `NO-SPEC`) **`58.71 ± 0.5 tok/s`** (`+18.6%` vs warm Stock `49.52`, `+35.1%` vs cold Stock `43.46`).
     - **Single-Stream `llama-server` (`-np 1`, pure `--spec-type draft-mtp`, `temp=0`, `cache_prompt=false`)**: **`105.26 tok/s` WARM (`88.20–96.98 tok/s` FRESH Run #1)** on `JSON-10obj` (`+24.5%..+36.0%` over Stock `77.37–84.56`), **`99.49 tok/s`** on `Math-Algo`, **`95.76 tok/s`** on `Edit-Refactor`, and **`85.04 tok/s`** on `Code-Rust`.
     - **Continuous Batching (`-np 32`, `NO-SPEC`)**: **`100.03 tok/s` decode / `119.86 tok/s` total** (`+7.6%` vs Stock `92.92 / 111.96`, `12,059 MiB` VRAM).
     - **Bandwidth Efficiency vs. `$40,000` NVIDIA `B200` (`8,000 GB/s`, `1,000W`):** Reaches **`40%–48%` of `B200` single-stream throughput (`146.6` NO-SPEC / `220.8` MTP) on `4%` of its memory bandwidth and `7%` of its power (`~10–12x` higher `tok/s` per `GB/s`)**.
2. **`VMem ApexAI` (`crates/vmem-ai`, 27th Workspace Crate — 100% Lossless `0`-Bit-Drop AI Engine):**
   - **`H-B&B` Exact `1,048,576`-Token (`1M`) Attention (`exact_1m_attn.rs`):** On real `DeepSeek-V4.1-Flash-1214` native geometry (`head_dim = 512`, `num_kv_heads = 1` = `2,048.0 MiB`/layer = `80.0 GiB` across 40 layers), provably skips **`99.93%` (`4,093/4,096`) KV pages** using a `17.06 MiB`/layer (`682.4 MiB` for all 40 layers) hierarchical envelope tree (`<= 0.5 ULP FP16` stop bound), executing in **`3.0580 ms`** on `Tesla T4` — **`63.94x` faster than unmodified `PyTorch 2.14.1+cu130 SDPA FP16` (`195.5306 ms`)** with **`Max Abs Diff = 0.00e0`** and **`Cosine = 1.00000000`** (`333.39x` CPU speedup: `3,275.67 -> 9.83 ms`).
   - **In-SRAM `Tiled-Warp DFloat11` (`TW-DF11`, `tw_df11.rs`):** Bit-exact (`65,536/65,536` all `u16` bit patterns verified) exponent Huffman + adaptive warp-tile compression on untouched `BF16` checkpoints: compresses real `Qwen4-35B-A3B` `MTP-BF16` (`264.12 -> 194.27 MiB`, **`11.77 bpw`**), `DeepSeek-V4.1-Flash-1214` SafeTensors (**`12.17 bpw`**, **`333.88 GB/s`** In-SRAM GEMM on T4), and `DeepSeek-V4.1-Flash-1214-DSpark` (`512.00 -> 387.14 MiB`, **`12.10 bpw`**), running **`1.03x` faster than raw `BF16` (`3.4834 vs 3.5895 ms`, `cos = 1.000000`)** while overlapping out-of-VRAM transfers via **`Dual-Queue Ping-Pong DMA || Compute` (`1.35x–1.52x` faster)**.
3. **Kernel-Atomic Linux Demand-Paging Fix (`crates/vmem-dimm/src/os_pager.rs` & `dimm.rs`):**
   - Eliminated a subtle multithreaded Linux `SIGSEGV` race where `mprotect(PROT_READ|PROT_WRITE)` exposed half-decoded zero pages to concurrent reader threads before `decode_into` finished: `os_publish_granule_atomic` now decodes into a private anonymous staging `mmap`, seals `PROT_READ` if read-only, and atomically swaps the page-table mapping onto `granule_addr` via `mremap(MREMAP_MAYMOVE | MREMAP_FIXED)`, paired with `thread_local!` stride tracking (`LAST_FAULT_GRANULE`) and pre-encode read-only freeze (`os_protect_ro`).

---

## 1. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph APEX["VMem ApexAI (crates/vmem-ai — 100% Lossless 0-Bit-Drop)"]
        DF11["TW-DF11 In-SRAM Codec<br/>(65,536/65,536 Bit-Exact BF16/FP16 | 11.6-12.2 bpw)"]
        HBB["H-B&B Exact 1M Attention<br/>(Hierarchical Min/Max Envelope | <= 0.5 ULP FP16 | 99.93% Skip)"]
        PING["Dual-Queue Ping-Pong DMA || Compute<br/>(1-Layer-Ahead MoE Prefetch | Direct-DMA .fls SHA-256)"]
        TREE["Exact-Tree-Spec Verifier<br/>(Single-Pass Batched Tree | 100% Greedy/Sampled Parity)"]
    end

    subgraph SM75["Turing SM75+ LD_PRELOAD Accelerator (vmem_sm75_iq_smem.cu v6 — 0 B Spill)"]
        P1["Path 1: vmem_q4k_b1_sy_persist<br/>(320-CTA Persistent s_y | 235.8 GB/s = 96.8% cudaMemcpy | 55 regs)"]
        P2["Path 2: Selective Tiled dp4a MMQ<br/>(B >= 6 Q4_K + Large Q5_K >= 2048 | Keeps Q8_0 on MMVQ)"]
        P3["Path 3: vmem_mul_mat_vec_q_moe_smem_v6<br/>(Shared IQ2/IQ1 LUT + Coalesced max-3 Group Split | 61-64 regs)"]
    end

    subgraph TIERS["Physical 3-Tier Memory Hierarchy (Free 70W Tesla T4 | 0 B Swap)"]
        VRAM["Tier 1: T4 GDDR6 VRAM (15.36 GiB)<br/>Active MoE + Attention + 17 MiB/L H-B&B Envelope"]
        RAM["Tier 2: Host RAM (12.7 GiB)<br/>Locked CPU_REPACK THP + H-B&B Full 1M KV Pool"]
        SSD["Tier 3: Shielded NVMe / .fls<br/>10.73 GiB PLE Engram (QD=16 + POSIX_FADV_RANDOM)"]
    end

    DF11 --> VRAM
    HBB --> VRAM
    HBB -.->|"Fetch only 0.07% active pages"| RAM
    PING <-->|"Async H2D Overlap (1.35x-1.52x)"| RAM
    PING <--> SSD
    TREE --> P1
    P1 --> VRAM
    P2 --> VRAM
    P3 --> VRAM
    RAM <-->|"QD=16 EngramAccelerator (365K tok/s warm)"| SSD
```

---

## 2. `VMem ApexAI` (`crates/vmem-ai`): 100% Lossless Ultra-Scale AI Primitives

Unlike lossy KV eviction (`H2O`, `StreamingLLM`, `SnapKV`) or heuristic quantization, every component in `crates/vmem-ai` preserves exact mathematical fidelity:

### 2.1 `H-B&B`: Exact Hierarchical Branch-and-Bound `1,048,576`-Token (`1M`) Attention
- **Algorithm ([`exact_1m_attn.rs`](../crates/vmem-ai/src/exact_1m_attn.rs)):** Partitions the `1,048,576`-token KV cache into `4,096` pages of `256` tokens (`HBB_PAGE_TOKENS = 256`). Each page maintains a compact coordinate-wise bounding envelope `(k_min, k_max) in R^D` (plus per-page `||V||_inf` norm bound) stored in GPU VRAM (`17.06 MiB` per layer for `D = 512`, i.e., `682.4 MiB` across all 40 layers vs. `80.0 GiB` raw KV).
- **Provable Upper-Bound Pruning (`<= 0.5 ULP FP16`):** Given query `q in R^D`, the exact maximum dot product over every token `t` in page `p` is tightly upper-bounded by:
  $$U_p(q) = \frac{1}{\sqrt{D}} \sum_{d=0}^{D-1} \max\big(q_d k^{\min}_{p,d},\; q_d k^{\max}_{p,d}\big)$$
  A lightweight GPU kernel scores all `4,096` page envelopes in **`0.0739 ms`** on `Tesla T4` and visits pages in descending `U_p(q)` order with online softmax `(m, l, o)`. Whenever the combined worst-case tail mass of all remaining unvisited pages satisfies:
  $$\frac{\sum_{p \in \mathcal{R}} |p| \cdot e^{U_p(q) - m} \cdot \|V_p\|_\infty}{l} \le \tau_{\text{FP16}} = 2^{-11}$$
  branch-and-bound halts **provably** — guaranteeing exact output within `0.5 ULP` of `FP16` (empirically **`Max Abs Diff = 0.00e0`, `Cosine = 1.00000000`** on `DeepSeek-V4.1-Flash-1214` `D=512`) and `100%` deterministic Needle-in-a-Haystack recovery (ranked `#0`).

### 2.2 `TW-DF11`: In-SRAM Tiled-Warp Lossless `BF16`/`FP16` (`0` Bits Lost)
- **Algorithm ([`tw_df11.rs`](../crates/vmem-ai/src/tw_df11.rs)):** Real LLM `BF16` weights concentrate `>95%` of their 8-bit exponents in `~16` values while mantissas and sign bits remain nearly uniform. `TW-DF11` splits each 16-bit weight into `(8-bit exponent, 8-bit sign+mantissa)`, Huffman-encodes the exponent plane per adaptive warp tile (`256`, `512`, or `1024` columns for fine-grained MoE compatibility) with a `LUT32` compact prefix table and per-tile bit-stream offsets, and decodes directly inside GPU `__local` SRAM / registers during GEMV/GEMM — writing `0` uncompressed `BF16` bytes back to global VRAM.
- **Exhaustive Proof:** Unit test `test_01_tw_df11_exhaustive_all_65536_bf16_and_fp16_bit_exact` verifies every single one of the **`65,536` possible `u16` bit patterns** (`-0.0`, all subnormals, all NaNs, `±Inf`) for both `BF16` and `FP16` with `0` bit flips.

### 2.3 Dual-Queue Ping-Pong `DMA || Compute` & Single-Pass Exact Tree Speculation
- **Dual-Queue Ping-Pong ([`multi_tier_stream.rs`](../crates/vmem-ai/src/multi_tier_stream.rs)):** Allocates a dedicated asynchronous DMA queue (`dma_queue` in OpenCL / `dma_stream` + `CudaPinnedBuffer` in CUDA PTX) alongside the compute queue so layer `L+1`'s compressed `TW-DF11` weights stream over PCIe while layer `L` executes in GPU SRAM (`1.35x–1.52x` wall-time reduction on discrete `Tesla T4` and `Radeon 520`, `Cosine = 1.000000`), backed by `SHA-256`-verified `.fls` MoE cold-tier prefetch.
- **Exact Tree Speculation ([`exact_spec_tree.rs`](../crates/vmem-ai/src/exact_spec_tree.rs)):** Verifies `K=16` suffix-tree speculative draft branches in a single batched pass using exact greedy / Leviathan-Chen rejection sampling (`100.000%` distribution-identical output, `1.31x` local speedup).

### 2.4 Live `Tesla T4` Verified Results on Real Frontier Checkpoints (`vmem-ai bench-real` & `bench-1m-exact`)

| Workload / Real Checkpoint on Google Colab `Tesla T4` (`15 GiB` GDDR6, `0 B` Swap) | Baseline Measurement | **`VMem ApexAI` Measurement** | Exactness / Parity | Verified Gain |
| :--- | :--- | :--- | :---: | :---: |
| **`DeepSeek-V4.1-Flash-1214` Exact `1M` Context (`1,048,576` tok, native `D=512`, `1` KV head = `2,048 MiB`/L)** | Unmodified `PyTorch 2.14.1+cu130 SDPA` (`FP16`): **`195.5306 ms`/L** (`40L = 80 GiB` -> OOM on T4); CPU Brute-Force: `3,275.67 ms` | **`H-B&B` Exact `1M`**: **`3.0580 ms`** (`0.0739 ms` Envelope + `2.9841 ms` Exact SRAM Flash), **`3/4,096` pages (`99.93%` skipped)**, **`17.06 MiB`/L (`682.4 MiB` / 40L)**; CPU: `9.83 ms` | **`Max Abs Diff = 0.00e0` · `Cos = 1.00000000` · Needle `#0`** | **`63.94x` vs PyTorch SDPA (`333.39x` CPU) · `120x` less VRAM** |
| **`Qwen4-35B-A3B` `MTP-BF16.gguf` (`3.51 GiB`, 8 untouched `BF16` matrices)** | Raw `BF16`: `264.12 MiB` (`16.00 bpw`); `16384x2048` `B=8`: `3.5895 ms`; Serial stream: `313.70 ms` | **`TW-DF11`**: **`194.27 MiB` (`11.77 bpw`, `1.36x` denser)**; In-SRAM GEMM `B=8`: **`3.4834 ms`** (`162.70 GB/s` @ `B=16`); Ping-Pong: **`206.13 ms`** | **`Bit-Exact = true` · `Cos = 1.000000`** | **`1.03x` faster than raw `BF16` · `1.52x` Ping-Pong** |
| **`DeepSeek-V4.1-Flash-1214` `model-00003-of-00048.safetensors` (`6.91 GiB` untouched `BF16`)** | Raw `BF16`: `16.00 bpw` | **`TW-DF11`**: **`12.17 bpw`**, In-SRAM GEMM **`333.88 GB/s`**, Ping-Pong **`1.35x`** | **`Bit-Exact = true` · `Cos = 1.000000`** | **`1.31x` denser · `333.88 GB/s` · `1.35x` Ping-Pong** |
| **`DeepSeek-V4.1-Flash-1214-DSpark.gguf` (`7.92 GiB`, untouched `BF16`)** | Raw `BF16`: `512.00 MiB` (`16.00 bpw`) | **`TW-DF11`**: **`387.14 MiB` (`12.10 bpw`; `11.63 bpw` on `attn_output_b`)**, Ping-Pong **`1.41x`**; OpenCL `HyperVRAM INT4` on `blk.0.attn_output_a` (`8192x4096`): **`1,121.77 GB/s`** (`0.1197 ms`) | **`TW-DF11 Bit-Exact = true` · `INT4 Cos = 0.997095`** | **`1.32x–1.38x` lossless · `1.41x` Ping-Pong · `1,121.8 GB/s` INT4** |
| **`Qwen4-35B-A3B` `10.729 GiB` (`160M`-row) `per_layer_token_embd.weight` (`vmem-gguf bench-engram`)** | Naive serial `QD=1` `pread`: `160.7 tok/s` | Cold `QD=16` LBA-coalesced: **`16,086.8 tok/s`** · Warm `AMAC+BDI`: **`364,995.5 tok/s`** | **`0.000000` error** | **`100.10x` Cold-SSD · `2,271.27x` Warm** |

---

## 3. Turing `SM75+` `vmem_sm75_iq_smem.cu` v6: Silicon Forensics & `>105 tok/s` Breakthrough

### 3.1 Four Hardware Root Causes Diagnosed via `nsys --cuda-graph-trace=node`

Profiling stock `llama.cpp b13267` on `Qwen4-35B-A3B` (`56.38B`, `UD-IQ1_M` `20.81 GiB` = `10.08 GiB` Shard 1 in VRAM + `10.73 GiB` `per_layer_token_embd` on Shielded SSD) on a `70W` Google Colab `Tesla T4` (`sm_75`, `40` SMs, clocks throttling `1,590 -> 885 MHz` under sustained load) uncovered four concrete microarchitectural bottlenecks:

1. **Global-Memory IQ LUT L1 Thrashing (`ggml-common.h:493`):** Stock `llama.cpp` places the `2–8 KiB` `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, and `IQ1_M` codebooks in `static const __device__` global memory. During multi-token Sparse-MoE `mul_mat_vec_q`, non-coalesced random grid lookups collide with weight/activation lines in Turing's `L1` cache, dragging effective MoE bandwidth down to `27.5–51 GB/s`.
2. **Per-Token Duplicate Expert Dequantization:** During `draft-mtp` speculative verification (`B = 5..8`), multiple tokens frequently route to the same hot expert (and always share the `shared_up`/`shared_gate` expert). Stock `mul_mat_vec_q` loads and dequantizes the same expert weights independently per token.
3. **`output.weight` `Q4_K` `B=1` LM-Head Bottleneck (`137.3 GB/s`):** Under `70W` TDP throttling, stock `mul_mat_vec_q<Q4_K, B=1>` executes the `286.06 MiB` (`248,320 x 2048`) `output.weight` projection in **`2.083 ms` (`137.3 GB/s`)** — burning **`>10 ms`** across every 5-step MTP draft round despite raw D2D `cudaMemcpy` sustaining **`243.7 GB/s` (`1.174 ms`)**.
4. **Sub-Optimal `MMVQ` vs. `MMQ` Boundary at `B = 6..8`:** Leaving dense `Q4_K` and large `Q5_K` (`ne01 >= 2048`) on `MMVQ` at `B = 6..8` limits throughput to `~76 GB/s`, whereas unconditionally routing *all* types (including `Q8_0` and small `512`-row `Q5_K`) to tiled `MMQ` triggers a `1.73x` `stream_k_fixup` regression on `Q8_0`.

### 3.2 `vmem_sm75_iq_smem.cu` v6 Three-Path Design & Zero-Spill `ptxas` Proof

1. **Path 1 — Persistent `320`-CTA `s_y`-Cached `Q4_K` `B=1` GEMV (`vmem_q4k_b1_sy_persist`):**
   - Triggered for `!ids && !fusion && src0->type == GGML_TYPE_Q4_K && B == 1 && ne00 <= 4096 && ne01 >= 2048` (controlled by `VMEM_Q4K_B1`, default `1`).
   - Loads `src1` (`Q8_1`, `~2.25 KiB` for `K=2048`) once into `__shared__ block_q8_1 s_y[]` across `8` warps/CTA (`320` persistent CTAs across `40` SMs), eliminates cross-warp sync/shared-reduction overhead via `1`-warp-per-row `warp_reduce_sum<32>`, and achieves **`1.213 ms` (`235.8 GB/s` = `96.8%` of raw `cudaMemcpy`, `1.72x` faster than stock's `2.083 ms`)** — saving **`~4.5–5.2 ms`** per 5-step `draft-mtp` round!
   - *Standalone Microbenchmark (`output.weight` `248,320 x 2048` = `286.06 MiB` on `Tesla T4`):*
     - Raw D2D `cudaMemcpy`: `1.174 ms` (`243.7 GB/s` hardware ceiling)
     - Stock `llama.cpp` under `70W` `nsys`: `2.083 ms` (`137.3 GB/s`)
     - Stock-like `W4` kernel: `1.372 ms` (`208.4 GB/s`)
     - **`vmem_q4k_b1_sy_persist` (`v6`)**: **`1.213 ms` (`235.8 GB/s`, `96.8%` of `cudaMemcpy`)**
2. **Path 2 — Selective Tiled `dp4a` `MMQ` (`B >= 6`, `VMEM_MMQ_MODE = 2`):**
   - Routes `!ids && !fusion` `Q4_K` (`14.35 -> 9.74 ms` = `1.47x` faster) and large `Q5_K` (`ne01 >= 2048`) at `B >= 6` to `ggml_cuda_mul_mat_q`, while explicitly keeping `Q8_0` and small `Q5_K` on `MMVQ`.
3. **Path 3 — Straggler-Free Coalesced Shared-LUT IQ2/IQ1 MoE (`vmem_mul_mat_vec_q_moe_smem_v6`):**
   - Loads the active `2–8 KiB` IQ codebook into `__shared__` memory (`<= 16 KiB` total shared memory, leaving Turing's full **`64 KiB` L1 cache** intact).
   - **Zero-Alloc, CUDA-Graph-Safe Coalescing with `VMEM_GROUP_MAX = 3`:** Performs a `~50 ns` in-CTA scan over `<= 64` routing `ids` (automatically tiling `ncols_dst` when `nchannels_dst * ncols_dst > 64`). When `m` tokens in the tile hit the same expert, slots whose expert-relative `rank % 3 == 0` elect themselves as parallel sub-group leaders taking `min(3, m - rank)` tokens; non-leaders exit immediately. Every CTA executes **strictly ONE weight-dequantization pass** over compile-time specialized `template <int M>` (`M in {1, 2, 3}`), eliminating both `v5`'s register spills and `v5.1`'s `595 us` hot-expert stragglers (`eff_cap >= 16`, `8` warps/CTA).
   - **Verified `nvcc --ptxas-options=-v` Compilation Proof (Live Colab T4 on `HEAD 2e439e9`):** **ALL `11 / 11` compiled kernels (`vmem_q4k_b1_sy_persist` + `10` fused/unfused `IQ2_XXS/IQ2_XS/IQ2_S/IQ1_S/IQ1_M` kernels) compile to `55–64 registers` with `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`!**

### 3.3 Iterative Ablation Evolution (`v1 -> v6`) on Real `Qwen4-35B-A3B` (`UD-IQ1_M`, `Tesla T4`)

| Iteration | Architectural Change | `pp6` (`llama-bench`) | `tg32` (`B=1`) | Single-Stream Peak (`JSON`, pure `draft-mtp`) | Diagnostic Insight / Why Advanced |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Stock `b13267`** | Unmodified `llama.cpp` (`-lm dio -lzm on -fa 1 -ctk q4_0 -ctv q4_0`) | `100.51` warm (`69.69` cold) | `49.52` warm (`43.46` cold) | `77.37–84.56 tok/s` | Baseline (`output.weight` `137 GB/s`, global IQ LUT thrash) |
| **`v1`–`v3`** | Shared-memory IQ LUT + persistent CTA + `s_y` cache (`406/406` bit-exact) | `138.2` | `51.8` | `91.4 tok/s` | Eliminated IQ LUT L1 thrash, but duplicate expert loads at `B>1` remained |
| **`v4`** | Selective `MMQ` (`VMEM_MMQ_MODE=2`) + `8`-warp CTA | `151.6` | `53.1` | `95.2 tok/s` | `Q4_K` `1.47x` faster at `B>=6`; avoided `Q8_0` `1.73x` `stream_k_fixup` regression |
| **`v5`** *(Rejected)* | Dynamic-loop coalescing (`float tmp[8]`) | Regressed | — | Regressed | `ptxas` revealed local-memory `STL`/`LDL` register spills |
| **`v5.1`** *(Rejected)* | Compile-time `template <int M>` up to `M=4`, `m<=8` single-CTA coalescing (`cap_x=11`) | `157.8` | `53.2` | `98.1 tok/s` | Eliminated spills, but `nsys` exposed `595 us` hot-expert `4+2` 2-pass stragglers |
| **`v6` (Shipped)** | **`VMEM_GROUP_MAX = 3` (`rank % 3 == 0` parallel split, `eff_cap >= 16`) + Path 1 `235.8 GB/s` `vmem_q4k_b1_sy_persist` (`0 B` spill on `11/11` kernels)** | **`163.44 ± 1.9`** (**`+62.6%` warm / `+134.5%` cold**) | **`58.71 ± 0.5`** (**`+18.6%` warm / `+35.1%` cold**) | **`105.26 tok/s` WARM** (**`88.20–96.98` FRESH #1**) | **Broke `100 tok/s` single-stream & `-np 32` `NO-SPEC` (`100.03` decode / `119.86` total)** |
| **`v6.1`** *(Rejected)* | Extended Path 1 persistent `s_y` to small `512`-row `Q5_K`/`Q8_0` | — | Regressed | `-3.3..-8.1 tok/s` | Stock split-K beats 1-warp/row on narrow `512`-row matrices; reverted to `v6` |

### 3.4 Complete Verified Live `Qwen4-35B-A3B` (`56.38B`) Benchmark Tables (`Tesla T4`, `0` Pruning)

#### A. `llama-bench` (`-lm dio -lzm on -fa 1 -ctk q4_0 -ctv q4_0 -ot per_layer_token_embd=CPU`)

| Test | Stock `b13267` (Warm / Cold) | **`VMem SM75 v6`** | Speedup (vs Warm / vs Cold) | Per-Batch Verify Latency |
| :--- | :---: | :---: | :---: | :---: |
| **`pp2`** | `46.76 tok/s` | **`65.36 tok/s`** | **`+39.8%`** | `30.6 ms` |
| **`pp4`** | `87.22 tok/s` | **`120.99 tok/s`** | **`+38.7%`** | `33.1 ms` |
| **`pp6`** | `100.51` (`69.69` cold) | **`163.44 ± 1.9 tok/s`** | **`+62.6%`** (`+134.5%` cold) | **`36.7 ms`** (`6`-token verify!) |
| **`pp8`** | `126.76 tok/s` | **`189.78 ± 0.3 tok/s`** | **`+49.7%`** | **`42.2 ms`** (`8`-token verify!) |
| **`tg32` (`B=1` `NO-SPEC`)** | `49.52` (`43.46` cold) | **`58.71 ± 0.5 tok/s`** | **`+18.6%`** (`+35.1%` cold) | `17.0 ms/tok` |

#### B. End-to-End `llama-server` Single-Stream (`-np 1`, pure `--spec-type draft-mtp`, `temp=0`, `cache_prompt=false`, `0` Cross-Turn `ngram-mod`) & Continuous Batching (`-np 32`, `NO-SPEC`)

| Benchmark Prompt / Mode | Spec Settings | Stock `b13267` | **`VMem SM75 v6`** | Acceptance (`acc`) | Verified Gain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`JSON-10obj` (WARM PLE)** | `draft-mtp` (`n=6, p=0.55`) | `77.37–84.56 tok/s` | **`105.26 tok/s`** | `96.0%` | **`+24.5%..+36.0%`** |
| **`JSON-10obj` (FRESH Run #1, cold PLE)** | `draft-mtp` (`n=6, p=0.55`) | `77.37 tok/s` | **`88.20–96.98 tok/s`** | `96.0%` | **`+14.0%..+25.3%`** |
| **`Math-Algo` (WARM PLE)** | `draft-mtp` (`n=5, p=0.50`) | `83.63–86.41 tok/s` | **`99.49 tok/s`** | `90.3%` | **`+15.1%..+19.0%`** |
| **`Edit-Refactor` (WARM PLE)** | `draft-mtp` (`n=5, p=0.50`) | `74.99–77.24 tok/s` | **`95.76 tok/s`** | `85.7%` | **`+24.0%..+27.7%`** |
| **`Code-Rust` (WARM PLE)** | `draft-mtp` (`n=5, p=0.50`) | `73.82–76.49 tok/s` | **`85.04 tok/s`** | `76.0%` | **`+11.2%..+15.2%`** |
| **Continuous Batching `-np 32` (`NO-SPEC`, `12,059 MiB` VRAM)** | `NO-SPEC` (`0` drafting) | `92.92` dec / `111.96` tot | **`100.03` dec / `119.86` tot** | N/A | **`+7.6%`** *(v2 warm reached `122.6 / 195.0`)* |

#### C. Parity, Precision & Reference Comparison vs. `$40,000` NVIDIA `B200`

- **Bit-Exactness Audit:**
  - `VMEM_Q4K_B1=0` (Paths 2 + 3 only): **`517 / 517` chars (`100.000%` Bit-Exact)** identical to stock `llama.cpp b13267`.
  - `VMEM_Q4K_B1=1` (Full `v6` default): matches **`278` chars (`~70` tokens, `>560,000` matrix multiplications)** identically before a `1e-7` single-ULP FP32 associativity tie-break (`1`-warp `warp_reduce_sum<32>` vs. stock `4`-warp cross-warp reduction). Operators requiring bit-for-bit FP32 reduction-order identity with stock can set `VMEM_Q4K_B1=0` at zero code change.
- **Hardware Bandwidth-Efficiency Perspective:** Unsloth's official benchmark of `Qwen4-35B-A3B` (`UD-Q4_K_XL`) on a `$40,000` `1,000W` **`NVIDIA B200`** (`8,000 GB/s` HBM3e — `25x` T4's peak bandwidth and `14.3x` its power) reports `146.6 tok/s` (`NO-SPEC`) and `220.8 tok/s` (built-in MTP `n=3`). On a free `70W` `Tesla T4` (`320 GB/s`), `VMem v6` delivers `58.71 tok/s` (`B=1` `NO-SPEC`) and **`105.26 tok/s`** (`draft-mtp`) — **`40%–48%` of `B200` throughput at `4%` of the memory bandwidth (`~10–12x` higher bandwidth efficiency per `GB/s`)**.

---

## 4. Exact Reproduction Build & Run Commands

### 4.1 Build & Verify `VMem ApexAI` (`crates/vmem-ai`)
```bash
# Run exhaustive 65,536-value BF16/FP16 TW-DF11, H-B&B 1M Attention, Ping-Pong & Tree-Spec tests:
cargo test -p vmem-ai --release -j 2 -- --test-threads=1

# Run full ApexAI benchmark suite (or target a real GGUF / SafeTensors checkpoint):
cargo run --release -p vmem-ai -- bench-all
cargo run --release -p vmem-ai -- bench-1m-exact --tokens 1048576 --dim 512 --needle 524288
cargo run --release -p vmem-ai -- bench-real /path/to/mtp-Qwen4-35B-A3B-BF16.gguf
```

### 4.2 Build & Run `libvmem_sm75_iq_smem.so` (`v6`, `~14s` on Colab T4)
```bash
# Compile against the matching llama.cpp (b13267) checkout:
nvcc -O3 -DNDEBUG -std=c++17 -arch=sm_75 -use_fast_math --ptxas-options=-v \
  --compiler-options '-fPIC -O3' -DGGML_USE_CUDA -DGGML_CUDA_USE_GRAPHS \
  -I$LLAMA_SRC/ggml/include -I$LLAMA_SRC/ggml/src -I$LLAMA_SRC/ggml/src/ggml-cuda \
  -c crates/vmem-gguf/cuda/vmem_sm75_iq_smem.cu -o /tmp/vmem_sm75_iq_smem.o

g++ -shared -o /tmp/libvmem_sm75_iq_smem.so /tmp/vmem_sm75_iq_smem.o \
  -L$LLAMA_BIN -L/usr/local/cuda/lib64 -l:libggml-cuda.so -l:libggml-base.so -lcudart -ldl -Wl,--no-as-needed

# Direct llama-server launch (or automatic via `vmem-gguf serve-qwen4` / `VMEM_SM75_IQ_SMEM_SO`):
LD_PRELOAD=/tmp/libvmem_sm75_iq_smem.so $LLAMA_BIN/llama-server \
  -m /path/to/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf \
  -ot per_layer_token_embd=CPU -lm dio -lzm on -fa 1 -ctk q4_0 -ctv q4_0 \
  -np 1 -c 4096 --spec-type draft-mtp --draft-max 6 --draft-p-min 0.55
```

Runtime environment overrides supported by `libvmem_sm75_iq_smem.so`:
- `VMEM_Q4K_B1=1|0` (default `1`; set `0` for `100.000%` FP32 reduction-order identity with stock)
- `VMEM_MMQ_MODE=0|1|2|3` (default `2`: `Q4_K` + large `Q5_K >= 2048` to `MMQ`)
- `VMEM_MMQ_MIN_B=6` (batch threshold for Path 2)
- `VMEM_V5_COALESCE=1|0` (default `1`: straggler-free `VMEM_GROUP_MAX = 3` coalescing)
- `VMEM_IQ_SMEM_CACHE_Y=1|0`, `VMEM_IQ_SMEM_GRID_X=64`, `VMEM_V4_NWARPS=8`

---

## 5. Honest Boundary Conditions, ABI Coupling & Rejected Experiments

1. **C++ ABI Coupling (`llama.cpp b13267`):** `vmem_sm75_iq_smem.cu` intercepts the mangled Itanium C++ symbol `_Z23ggml_cuda_mul_mat_vec_qR25ggml_backend_cuda_contextPK11ggml_tensorS3_S3_PS1_PK29ggml_cuda_mm_fusion_args_host` via `dlsym(RTLD_NEXT, ...)`. If upstream `llama.cpp` alters `ggml_cuda_mul_mat_vec_q`'s signature or `ggml_cuda_mm_fusion_args_host` layout, the `.so` must be recompiled against the updated headers (`~14s`).
2. **FP32 Associativity Tie-Break (`VMEM_Q4K_B1=1`):** Switching `output.weight` from 4-warp cross-warp reduction to 1-warp `warp_reduce_sum<32>` changes FP32 addition associativity at `~1e-7`, occasionally breaking an exact greedy logit tie after `~70+` tokens (`278` matching chars). Set `VMEM_Q4K_B1=0` when strict stock-identical reduction order is mandatory (`517/517` chars verified).
3. **`FRESH Run #1` vs. `WARM PLE` Honesty:** Because `Qwen4-35B-A3B`'s `10.73 GiB` `per_layer_token_embd` shard lives on NVMe/SSD (`0 B` Swap, `12.7 GiB` Host RAM), Turn 1 incurs cold SSD page reads (`88.20–96.98 tok/s` on `JSON-10obj`), whereas subsequent requests hitting hot vocabulary n-grams in Linux PageCache reach `105.26 tok/s` (`cache_prompt=false`, zero cross-turn `ngram-mod`).
4. **Six Audited Negative Results (Tested & Rejected on Live Silicon):**
   - `ngram-simple,draft-mtp` (`n=4, m=12/16`): dropped draft acceptance `93.7% -> 56.8%` and collapsed throughput `102 -> 56 tok/s`.
   - `ggml_cuda_mul_mat_q_few`: requires Ampere+ (`sm_80+`), unsupported on Turing `sm_75`.
   - Routing `Q8_0` or narrow `Q5_K` (`ne01 < 2048`) to `MMQ` at `B=6`: triggered `1.73x` `stream_k_fixup` regression.
   - `v5` dynamic-loop `float tmp[8]`: caused register spills (`STL`/`LDL` to local memory); fixed via compile-time `template <int M>`.
   - `v5.1` single-CTA `m <= 8` coalescing (`cap_x = 11`): created `595 us` hot-expert 2-pass stragglers; fixed by `VMEM_GROUP_MAX = 3` (`rank % 3 == 0`) + `eff_cap >= 16`.
   - `v6.1` extending `vmem_q_b1_sy_persist` to narrow `512`-row `Q5_K`/`Q8_0`: regressed `3.3–8.1 tok/s` vs `v6` because stock split-K wins narrow matrices.
5. **`H-B&B` Exact `1M` Attention Worst-Case Bound:** `H-B&B`'s `99.93%` page skip (`63.94x` speedup) relies on natural attention sparsity (peaked softmax mass / needle retrieval). Under an adversarial uniform-logit distribution where all `1,048,576` keys produce identical inner products with `q`, `H-B&B` gracefully visits every page (`0%` skipped) and preserves `100%` mathematical exactness at `~1.0x` full-scan cost.


---

## 6. Resonant-ColSlab (`v7` + RTL + `128`-Bit L2 Phase-CAM) Colab T4 Verification

Hardware and runtime verification on Google Colab `NVIDIA Tesla T4` (`sm_75`), `Verilator 5.020`, `Yosys 0.33`, and `llama.cpp b13267` (`fe1563f`, CUDA `13.0.88`) using `unsloth/Qwen4-35B-A3B-GGUF` (`56.38B` params, `UD-IQ1_M`, `20.80 GiB`), orchestrated by [`scripts/run_colab_resonant_v7.sh`](../scripts/run_colab_resonant_v7.sh):

### 6.1 Synthesizable RTL (`rtl/`) & Standalone Kernels (`crates/vmem-ai`)
- **RTL Simulation (`Verilator 5.020 -Wall`, `0` warnings / `0` errors):** `rtl/resonant_colslab_top.v`, `rtl/l2_phase_cam_unit.v`, `rtl/colslab_gate_abort_pe.v`, and `rtl/tb_resonant_colslab.cpp` passed with:
  `VERILATOR_RTL_PASS cam_scanned=4096 cam_hits_rtl=128 expected_hits=128 cam_pruned=96.88% | pe_total=1024 msb2_aborted=896 gate_aborted=0 delta_aborted=960 down_issued=64 ffn_burst_reduction=9.60x`.
- **Standard-Cell Synthesis (`Yosys 0.33`, `synth -top resonant_colslab_top; abc -g cmos2; opt_clean; stat`):** `0` memories, `11,660` logic cells (`344 $_DFFE_PN0P_`, `47 $_DFF_PN0_`, `4,620 $_NAND_`, `4,867 $_NOR_`, `1,782 $_NOT_`).
- **`vmem-ai` Test Suite (`cargo test -p vmem-ai --release -- --test-threads=1`):** `8 passed; 0 failed` (`4.57s`).
- **Standalone Phase-CAM + ColSlab Benchmarks (Tesla T4):**
  - `bench-resonant --vocab 65536 --dim 1024 --ffn 2048 --bits 128 --topk-pct 4`: `CUDA-PTX-sm75` Phase-CAM `2.9445 -> 0.1411 ms` (**`20.87x`**, **`271.26 GB/s`**, `Screen=0.0163 ms`, `Top-1=true`, `Top-5=40.0%`); `OpenCL-1.2` `19.19x` (`132.06 GB/s`, `Top-5=60.0%`); `CPU FWHT+POPCNT` `15.71x` (`5.97 GB/s`); `OpenCL ColSlab` `0.4805 -> 0.2543 ms` (`1.89x`, `GateAbort=75.1%`, `DownSkip=79.5%`, `Bus=1.57x`, `cos=0.999713`).
  - `bench-resonant-real Qwen4-35B-A3B-UD-IQ1_M` (`output.weight 248320x2048`, `--bits 128 --topk-pct 5`): `CUDA-PTX-sm75` `16.3530 -> 0.8555 ms` (**`19.12x`**, **`336.71 GB/s`**, **`Top1=true`**, **`Top5=100.0%`**, `12,416` candidates); `OpenCL-1.2` `30.0909 -> 1.8083 ms` (`16.64x`, `159.30 GB/s`, `Top5=100.0%`); `CPU FWHT+POPCNT` `1600.8089 -> 132.9501 ms` (`12.04x`, `Top5=100.0%`); `OpenCL ColSlab` `0.1363 -> 0.0952 ms` (`1.43x`, `GateAbort=35.7%`, `DownSkip=96.5%`, `Bus=1.41x`, `cos=0.988766`).

### 6.2 Live `vmem_sm75_iq_smem.cu` `v7` Profiling, Clocks & Greedy Parity (`Qwen4-35B-A3B-UD-IQ1_M`)
- **Compiler & Register Discipline (`nvcc -O3 -arch=sm_75 --ptxas-options=-v`):** `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` across every compiled kernel (`<= 64` registers on MoE kernels, `55` on `vmem_q4k_b1_sy_persist`, `9..62` on Phase-CAM kernels).
- **`nsys --cuda-graph-trace=node` (`-p 0 -n 16`, `17` tokens, `165` `cudaGraphLaunch` calls):** Exact-bounds `128`-bin `[gmin, gmax]` `128`-bit L2 Phase-CAM reduced `vmem_q4k_b1_sy_persist` from `101.71 ms` to `78.65 ms` (`1,356.5 us/tok` saved on `output.weight`); all `6` Phase-CAM runtime kernels totaled `153.98 us/tok` (**`8.81x` speedup on `output.weight`**).
- **End-to-End `llama-bench` (`-lm dio -lzm on -ngl 99 -ot per_layer_token_embd=CPU -fa 1 -ctk q4_0 -ctv q4_0 -p 8 -n 64`):**
  - *Controlled interleaved `1590 MHz P0`*: Stock `pp8=116.46 / 129.97`, `tg64=52.17 / 52.84`; `v6` `pp8=134.86 / 133.77`, `tg64=56.11 / 54.41`; lossless default **`v7-GA`** (`VMEM_GATE_ABORT=1 VMEM_GATE_TAU=0.025 VMEM_DOWN_ZERO_SKIP=1 VMEM_PHASE_CAM=0`) **`pp8=140.02 / 151.12` (`+18.1%` vs Stock)**, `tg64=54.89 / 54.82`; opt-in `v7 + Phase-CAM` hit `pp8=166.86±18.58 / tg64=60.13±0.32` at `10%`, `pp8=156.59±19.09 / tg64=57.23±0.25` at `15%`, and `pp8=147.25±5.87 / tg64=60.15±0.03` at `5%`.
  - *Variance note:* Under unboosted idle/585 MHz clocks or DirectIO Engram jitter (e.g. cold `-r 1` `-n 32` post-edit smoke), throughput drops to `56.60 pp8 / 39.06 tg32` (`v7` default) and `56.02 pp8 / 39.01 tg32` (`v7 + Phase-CAM 15%`), while `-lm mmap -lzm on` thrashes `20.8 GiB` in `12 GiB` Colab RAM (`40.37` Stock -> `41.59` `v7-GA` -> `43.30` `v7-CAM15`).
- **Greedy Parity & External `mtp-Q4_K` (`llama-server`, `--temp 0 -n 128`, `-lm dio -lzm on`):**
  - Built-in `draft-mtp --spec-draft-n-max 6 --spec-draft-p-min 0.55`: **`v7-GA` (`VMEM_PHASE_CAM=0`) matched Stock character-for-character across all 3 prompts** (`Warmup-Python`, `Warm-Coding`, `Warm-Math`). Under `128`-bit `Phase-CAM`, `5%` degenerated (`"WHY WHY"`) on real hidden states whereas **`15%` stayed coherent** (`prompt_tok/s=112.16` vs `63.81`, exact Rust match, slight variation + `88/191` vs `97/130` draft accept on Python/Math), so `enable_phase_cam` defaults to `false` (lossless) and `phase_cam_pct` defaults to `15` when `VMEM_PHASE_CAM=1` is opted in.
  - External `-md mtp-Qwen4-35B-A3B-Q4_K.gguf` (`--spec-draft-n-max 3 --spec-draft-p-min 0.55`, throttled `585 MHz P0`, `32.8–33.0 W`): `v6` scored `45.13 / 51.16 / 60.05 pred_tok/s` (`20.93 / 69.05 / 99.66 prompt_tok/s`, `89/96`, `89/99`, `89/94` draft acc) vs `v7-GA` **`55.29 / 60.43 / 56.65 pred_tok/s`** (**`30.13 / 122.52 / 99.63 prompt_tok/s`**, `87/99`, `89/98`, `88/95` draft acc).


---

## 7. `NVIDIA RTX PRO 6000 Blackwell` (`sm_120a`) & `Resonant-ColSlab v8` (`512`/`1024`-Bit L2 Phase-CAM)

Measured live inside a marimo molab notebook (`nb-q6hd8sz27er35r3q`) on **`NVIDIA RTX PRO 6000 Blackwell Server Edition`** (`sm_120a`, `94.97 GiB` VRAM, `188` SMs, `128.0 MiB` L2, `600.00 W` TDP, `2362–2370 MHz` SM / `12481 MHz` GDDR7, `nvcc 13.4.92` / `cudart 13.0.96`, `llama.cpp fe1563f36`) with **`unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ1_M` (`20.80 GiB` = `100%` VRAM, incl. `10.73 GiB` PLE)**:

- **Measured D2D Memory Bandwidth (`R+W`):** `1,363.8 GB/s` (`286 MiB`, `0.4195 ms`), `1,359.2 GB/s` (`1 GiB`), `1,372.8 GB/s` (`4 GiB`). During `llama-server` decode, power draw sat at **`~80–87 W / 600 W` (`~14%`)**, confirming `B=1` MoE decode is launch/latency-bound rather than compute- or power-bound.
- **`v8` Architecture Upgrades in [`crates/vmem-gguf/cuda/vmem_sm75_iq_smem.cu`](../crates/vmem-gguf/cuda/vmem_sm75_iq_smem.cu):**
  - **Device-capability auto-sizing (`cudaGetDeviceProperties`):** `q4k_grid_x = (cc >= 9) ? sm_count * 8 : 320` (`320` on T4, `1,504` on RTX PRO 6000; override via `VMEM_Q4K_GRID_X`), `cam_words = (l2 >= 32 MiB) ? 16 : 4` (`128b` on T4 `4 MiB` L2, **`512b` = `15.16 MiB` on Blackwell `128 MiB` L2**; override via `VMEM_CAM_BITS=128|512|1024`), plus optional `VMEM_MOE_MAX_B`.
  - **Multi-pass orthogonal `FWHT32` `Phase-CAM` (`CAM_WORDS = 4 / 16 / 32`):** Sequential passes keep `ptxas` at **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`score_v8<4>` `20` regs, `<16>`/`<32>` `40` regs; `build_v8<4/16/32>` `40` regs; `q8_to_phase_cam_v8` `38–40` regs; `q4k_b1` `40` regs; MoE `v6` `40–56` regs).
- **`llama-bench` (`-ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -r 3`, `NO-SPEC`):**
  - `Stock`: `pp8 661.76`, `pp512 3,554.21 ± 409.06`, `tg64 161.90 ± 2.85`, `tg128 165.98 ± 1.09`.
  - `v6` CTA sweep: `320` -> `tg128 168.69`; `752` -> `169.41`; `1504` -> `169.86`; `2256` -> **`170.06 ± 1.96`**.
  - `v7-GA [1504]`: `tg128 170.56 ± 1.64`; `v7+CAM15 [1504]` (`128b`): `174.31 ± 1.75`; `v7+CAM10 [1504]` (`128b`): **`174.55 ± 1.25` (`+5.2%`)**.
  - `v8_GA (auto 1504, CAM=0)`: `tg128 168.52 ± 3.25`; `v8_CAM512_15pct`: `tg64 169.33`, `tg128 173.03 ± 1.69`; `v8_CAM1024_15pct`: `173.64 ± 2.47`; `10pct`: `173.24 ± 1.80`; `5pct`: **`173.80 ± 1.56`**.
- **`llama-server` Speculative, Batching & `512`-Bit `Phase-CAM` Breakthrough (`WARM`, `temp=0`, `cache_prompt=false`):**
  - *`draft-mtp n=6` (`v8` session, `n_predict=192`):* `Stock` `JSON 352.54 (161/163)` · `Math 182.01 (130/197)` · `Edit 164.33 (122/191)` · `Code-Rust 268.58 (152/199)` vs **`v8_CAM512_15`**: **`JSON 355.35 (160/163)` · `Math 184.85 (129/204)` · `Edit 188.73 (127/173, +14.8%)` · `Code-Rust 271.60 (151/181)` (`4/4` wins over Stock; restored `draft-mtp` accept vs `128b` `146/176` / `255.43 tok/s`!)**. *(Earlier `v7` session peak for `Stock n=6` reached `379.23 tok/s` on `JSON-10obj`; `v8_CAM1024_5` hit `351.14 tok/s` `160/160` on `JSON-10obj` before the molab sandbox closed with HTTP `410`.)*
  - *`draft-mtp n=10` (`n_predict=256`):* `Stock` `291.53 / 216.41 / 161.79` vs **`v7_GA_q4kb0`** **`312.23 / 229.02 / 167.25`** (`3/3` wins). (`Stock_n12`: `331.35 / 228.98 / 174.65`).
  - *External `mtp-Q4_K n=3` (`n_predict=192`):* `Stock` `290.27 / 179.29 / 162.01 / 215.77` vs **`v7_GA_1504`** `281.65 /` **`190.16 / 177.16 / 272.31` (`+26.2%` Rust)**.
  - *`dflash` (`229.2 MiB`, `n_predict=256`):* `Stock n=8` `353.49 / 194.23 / 205.90 / 288.02`; `Stock n=12` `331.44 / 188.31 / 197.81 / 269.52` vs **`v7GA n=12`** **`354.64 / 199.05`** `/ 182.73 / 268.25`; `v7GA n=8` `352.24 / 196.30 / 183.39 / 265.10`.
  - *Continuous batching `-np 32 NO-SPEC` (`ctx=16384`):* `Stock` `338.73 agg_tok/s` (`84.26 W`), `v6_1504` `323.53` (`-4.5%`), **`v7_GA` `352.44 agg_tok/s` (`+4.0%`, `86.89 W`)**.
- **Boundaries & Unfinished (molab HTTP `410`):** On `n=6` greedy parity (`v7` session), `JSON-10obj` matched `100%` while `Math`/`Edit`/`Code-Rust` drifted at chars `103..372` even with `VMEM_Q4K_B1=0` (`-use_fast_math` + `Gate-Abort` + FP32 order). Remaining `v8_CAM1024_5` prompts, `v8_np32_moeB16`, `v8` parity printout, `vmem-ai` Blackwell run, and `UD-Q4_K_XL` (`33.75 GiB`) did not complete before sandbox expiry (`410`).
