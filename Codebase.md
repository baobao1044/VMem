# `Codebase.md` — VMem Master Memory Anchor, Capability Map & Command Reference

> **Purpose:** Compact, complete architectural map so any future session (especially after `/compact` or across fresh conversations) immediately recalls **every capability, crate, binary, SDK, CLI, driver, benchmark, and hard hardware/OS boundary** of **VMem — Virtual Memory** without re-scanning all 27 crates.

---

## 1. Identity, Licensing & Immutable Repo Invariants

- **Project:** **VMem — Virtual Memory** (`https://github.com/baobao1044/VMem`, default branch `main`).
- **Author & Copyright Holder:** **Bui Gia Bao (`@baobao1044`)** — `baobgg1` / `baobgg1@gmail.com`.
- **Dual License (`workspace.package.license`):**
  - `PolyForm-Noncommercial-1.0.0` ([`LICENSE`](LICENSE)): 100% free for personal, student, educational, and non-profit research with mandatory attribution ([`NOTICE`](NOTICE), [`CITATION.cff`](CITATION.cff)).
  - `LicenseRef-Commercial` ([`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)): Mandatory paid license for any commercial, corporate, SaaS/API, internal company R&D, or OEM use.
- **Zero External Dependency Invariant:**
  - **27 Rust crates** (`edition = "2021"`), **0 external `crates.io` dependencies** (verify in [`Cargo.lock`](Cargo.lock) and [`Cargo.toml`](Cargo.toml)).
  - **Strict Warning Hygiene:** Every crate, bin, and test must compile cleanly under `RUSTFLAGS="-D warnings"`.
  - **Supported Platforms:** Windows 10/11 `x86_64` and Ubuntu/Linux `x86_64` (AVX2 runtime dispatch with non-AVX2 `SSE2`/`Scalar` fallbacks).
- **Local Dev Environment Specifics (`d:\speed IO`):**
  - Host reference hardware: `Intel Core i5-8250U` (`11.87 GiB` DDR4-2400 Flex-Mode, Windows 11 Build `26100`), `Intel UHD 620`, `AMD Radeon 520`, `Samsung 870 EVO SATA SSD` (`C:\`).
  - Use `-j 2 --test-threads=1` on full `--workspace` builds/tests to respect tight local virtual commit headroom.
  - On Windows, stop running `vmem-dimm.exe` / `vmem-shell.exe` before recompiling (`LNK1104`).
  - Sandbox git push requires: `git -c http.sslBackend=openssl push ...`.

---

## 2. Five-Pillar Capability Map (27 Crates + SDKs + Drivers)

VMem is **not** a single "RAM cleaner" — it is a **5-pillar vertical memory, GPU/AI, storage, OS-swap, and shell system**:

### Pillar A — `HyperRAM`: Decompression-Free CPU SIMD Memory, Analytics & `W^X` JIT (17 Crates)

| Crate | Key Modules & Primitives | Exact Capabilities |
| :--- | :--- | :--- |
| [`crates/hyperram-simd`](crates/hyperram-simd/src/lib.rs) | `SimdForArray`, `SimdForSlopeArray`, `BytePlanePage`, `bdi_simd`, `fast_page_hash64`, `set_force_no_avx2` | 256-tuple Frame-of-Reference + 8-lane AVX2 bit-packing (`0..=32b`), zero-plane elision, linear slope deltas, runtime `VMEM_NO_AVX2=1` / `SSE2` / `Scalar` fallbacks |
| [`crates/hyperram-pool`](crates/hyperram-pool/src/lib.rs) | `#![forbid(unsafe_code)]`, `BdiPage`, `VirtualRamPool`, `PageId` | `100%` safe Rust 8-mode 4 KiB compressed page pool (`ZeroMask8`, `FloatExpSplit`, `BDI`), `Zero` & `Exact CoW` deduplication, lazy CLOCK eviction |
| [`crates/hyperram-win11`](crates/hyperram-win11/src/lib.rs) | `query_system_ram`, `SeLockMemoryPrivilege` 2 MiB large-page alloc, `ThreadAffinityGuard`, `[FG-PROTECTED]` reclaimer | Windows Win32 & Linux `/proc` hardware cache topology, Flex-Mode X-ray, safe foreground-shielded working-set reclamation |
| [`crates/hyperram-engine`](crates/hyperram-engine/src/lib.rs) | `#![forbid(unsafe_code)]`, `HyperRamSpillStore`, `HyperRamSpillReader`, CLI `hyperram-engine` | Unified 4-tier engine; `SHA-256` verified `.fls` spill/resave via `LeaFTL`; live `status`, `optimize [--dry-run|--apply]`, `benchmark-all` |
| [`crates/hyperram-profiler`](crates/hyperram-profiler/src/lib.rs) | `ProfilerSession`, `LatencyStats`, `run_sustained_profile`, `query_volume_disk_perf` | Win32 `pdh.dll` Intel RAPL energy (`3.6e-9 J/pWh`), `RDTSCP`, `QueryThreadCycleTime`, `IOCTL_DISK_PERFORMANCE`; Linux `powercap` RAPL + `/proc/diskstats` |
| [`crates/hyperram-algebra`](crates/hyperram-algebra/src/lib.rs) | `SplitPlanePfor`, `QuantizedVectorStore`, `Fp32VectorStore`, `Int8VectorStore` | Physical `8+4`-bit plane separation: AVX2 `vpsadbw` sum without `u32` unpacking, high-plane predicate pruning, `vpmaddubsw` `INT8` / `4+4` / `8+4` inner products |
| [`crates/hyperram-bitslice`](crates/hyperram-bitslice/src/lib.rs) | `BsiColumn`, `BitPlane256`, `harley_seal_popcnt_planes` | Vertical MSB-first BitWeaving-V 256-tuple bit-planes with early-exit mask pruning (`_mm256_testz_si256`) and Harley-Seal `POPCNT` |
| [`crates/hyperram-competitors`](crates/hyperram-competitors/src/lib.rs) | `AlpF64Column` (SIGMOD '24), `FsstSymbolColumn` (PVLDB '20), `FastLanes1024` (VLDB '23), `VortexCascadeColumn`, `NativeU8/16/32Column` | Vectorized in-repo SOTA columnar encodings & narrow baselines used for apples-to-apples duels |
| [`crates/hyperram-jit`](crates/hyperram-jit/src/lib.rs) | `X64Assembler`, `ExecutableBuffer`, `Win64Frame`, `JitSplitPlaneFilterSum`, `JitFusedExprU8`, `JitBitPackSum` | Strict `W^X` (`PAGE_READWRITE -> PAGE_EXECUTE_READ`, never `RWX`) runtime Win64/Linux assembler emitting 16-YMM VEX AVX2 + 4-byte `EVEX` (`AVX-512`) machine code |
| [`crates/hyperram-prefetch`](crates/hyperram-prefetch/src/lib.rs) | `CompactBdiArena`, `chase_amac_prefetched`, `ConcurrentRamPool` (`NUM_SHARDS=64`) | 3-stage `AMAC` state machine hiding dependent pointer-chase latency via `_mm_prefetch`; 64-shard linearizable cross-shard CoW RAM pool |
| [`crates/hyperram-adaptive`](crates/hyperram-adaptive/src/lib.rs) | `HardwareCostParams`, `estimate_codec_cost`, `AdaptiveBlockController`, `HeteroBlockController` | `<= 15 ms` micro-calibrator, 4-term cost model (`mem + compute + meta + migration`), 2-competitive Ski-Rental hysteresis against format thrashing |
| [`crates/hyperram-varpfor`](crates/hyperram-varpfor/src/lib.rs) | `VarWidthPforColumn`, `SpinParkPool` (`MAX_POOL_THREADS`), `set_force_no_avx2` | 13-width (`0..=32b`) adaptive `Dist C` encoding + `< 80 ns` cache-padded multi-thread worker pool |
| [`crates/hyperram-jit-fusion`](crates/hyperram-jit-fusion/src/lib.rs) | `JitFusedFilterGroupBySum`, `JitVarPforFilterGroupBySum`, `JitFusedFilterDotI8`, `DomainPresence256`, `FilterSynopsisIndex` | Zero-materialization `W^X` AVX2 fused operators (`Filter + GroupBy + Sum` up to 65,536 groups; `Filter + DotI8`) |
| [`crates/hyperram-sched`](crates/hyperram-sched/src/lib.rs) | `AmacAutoTuner`, `EnergyAwareScheduler`, `HeteroEnergyScheduler`, `detect_hetero_accelerators` | Live topology + out-of-L3 `(G, threads)` auto-tuner; live RAPL policy scheduler (`MaxThroughput`, `MinEnergy`, `MinEdp`, `SlaBounded`) |
| [`crates/hyperram-faiss-duel`](crates/hyperram-faiss-duel/src/lib.rs) | `HyperVectorV4` (`FwhtRotator` + `32x RaBitQ` + `AmacVamanaGraph` + `SpinParkVectorPool`), `HyperVectorV3`, `FaissFlatFp32/Sq8/Sq4/PqAdc/IvfSq8` | Quantized ANN search (`L2` & `InnerProduct`) with `32x` code compression vs FAISS equivalents at matched Iso-Recall |
| [`crates/hyperram-v2`](crates/hyperram-v2/src/lib.rs) | CLI `hyperram-v2` (`verify-v11`, `duel-competitors`, `adaptive-sim`, `apps`, `run-all`) | 60s sustained RAPL verifier, `4 GiB` progressive sweep, C:/D: SSD duel, `HyperColumnDB` (`50M` events), `HyperVectorKV` (`131K x 512d`) |
| [`crates/hyperram-v3`](crates/hyperram-v3/src/lib.rs) | CLI `hyperram-v3` (`bench-*`, `export-validation`, `run-all`), `HyperAlpHomomorphic`, `HyperSymbolOrderPreservingJit` | Master v5 analytics, `ClickBench 4M` zero-aux suite, `ALP`/`FSST` SOTA overthrow, validation exporter (`<= 140 MiB` commit guard) |

### Pillar B — `HyperVRAM`, `vmem-gguf` & `vmem-ai` (`ApexAI`): Zero-CUDA Multi-Vendor GPU & Frontier Lossless LLM Engine (3 Crates)

| Crate | Key Modules & Primitives | Exact Capabilities |
| :--- | :--- | :--- |
| [`crates/hyperram-vram`](crates/hyperram-vram/src/lib.rs) | `opencl` (`OpenCL.dll`/`libOpenCL.so.1`, `ClSvmBuffer`, dedicated `dma_queue`), `cuda_ptx` (`nvcuda.dll`/`libcuda.so.1`, `sm_52..sm_90+`, `dma_stream`, `CudaPinnedBuffer`), `Group32Int4Tensor`, `W4A8Block256Tensor`, `TmacBitSliceMatrix`, `QuestPageBoundsIndex`, `FwhtKiviQjlKvCache`, `gemv`, `kv_cache`, `cpu_kernels` | Dynamic zero-link OpenCL across **NVIDIA, AMD, Intel** + `sm_75` PTX (`dp4a`, `m16n8k8`, `m8n8k16`, `m8n8k32` QuaRot) + dual-queue async H2D/D2H DMA + CPU AVX2 fallback (never panics headless); fused `INT4` GEMV, `1.58b`/`2b` `T-MAC`, `2D GQA Split-KV` Flash-Decoding, `Quest` (`~90%` page skip), `FWHT-KIVI-QJL` (`14x+` KV); `63,488`-value `FP16` exact parity |
| [`crates/vmem-gguf`](crates/vmem-gguf/src/lib.rs) | `GgufFile`, `26 GgmlType` (`F32..Mxfp4`), `GgufBpeTokenizer`, `solve_three_tier_split`, `EngramAccelerator`, `RadixCowKvCache`, `AbsorbedMlaProjections`, `GatedDeltaNetConfig`, `Cpu/GpuCatsSwiGluFfn`, `CoalescedSub2BitTensor` (`TQ1_0`/`TQ2_0`), `qwen4_driver` (`apply_linux_ld_preload`), **`cuda/vmem_sm75_iq_smem.cu` v7**, CLI `vmem-gguf` | Zero-RAM GGUF v2/v3 parser; `0-ULP` `Kulisch i64` determinism; `S3-FIFO` 64B Row-Slab `Engram` SSD accelerator (`100.1x` cold / `2,271x` warm on real `10.73 GiB` PLE); 3-tier `Radix-CoW` prefix KV; `MLA`, `Gated-DeltaNet`, `CATS SwiGLU`; **`vmem_sm75_iq_smem.cu` v7** (`v6` `0 B` spill base + Path 1 v7 `VMEM_PHASE_CAM` GPU-built dynamic `[gmin,gmax]` `128`-bin `128`-bit `H32` Sign-CAM [`phase_cam_pct=15` opt-in default, `enable_phase_cam=false` lossless default] + Path 3 v7 `VMEM_GATE_ABORT` [`0.025`] & `VMEM_DOWN_ZERO_SKIP`, auto-preloaded via `VMEM_SM75_IQ_SMEM_SO` / `<llama_bin>/libvmem_sm75_iq_smem.so` / `/tmp/libvmem_sm75_iq_smem.so`); `run-qwen4` / `serve-qwen4` 3-tier overcommit |
| [`crates/vmem-ai`](crates/vmem-ai/src/lib.rs) + [`rtl/`](rtl/resonant_colslab_top.v) | `TwDf11Matrix` + `GpuTwDf11Matrix` (`LUT32`, adaptive `256/512/1024` warp tiles), `ExactKvPageTree` (H-B&B `1M` Attention, `D=64..512`), `SuffixTreeDrafter` + `verify_tree_*`, `ExactMoeTierStore`, **`L2PhaseCamIndex` + `ColSlabDeltaFfn` (`resonant_colslab.rs`)**, **`rtl/` Verilog (`l2_phase_cam_unit.v`, `colslab_gate_abort_pe.v`, `resonant_colslab_top.v`, `tb_resonant_colslab.cpp`)**, `UntouchedLlm`, CLI `vmem-ai` | **100% lossless AI primitives + `Resonant-ColSlab` digital non-von-Neumann kernels & RTL:** **In-SRAM `TW-DF11`** (`11.57–12.17 bpw`, `65,536/65,536` bit-exact `BF16`/`FP16`, `333.88 GB/s` on T4), **`H-B&B Exact 1M`** (`63.94x` vs PyTorch SDPA on `D=512` `DeepSeek-V4.1`, `99.93%` skipped), **Dual-Queue Ping-Pong** (`1.35x–1.52x`), **`Resonant-ColSlab`** (`CUDA-PTX-sm75` + OpenCL 1.2: `19.12x` / `336.71 GB/s` / `100%` Top-5 on `Qwen4` `output.weight` + `1.43x` `ColSlab`; **`Verilator 5.020 -Wall` `0` warnings** `9.60x` FFN burst / `96.88%` CAM pruned & **`Yosys 0.33 cmos2` `11,660` std cells, `0` memories**), and `bench-real` / `bench-resonant-real` |

### Pillar C — `FlashStream`: Zero-Wear Sequential Flash Storage & `WOM-v` (5 Crates)

| Crate | Key Modules & Primitives | Exact Capabilities |
| :--- | :--- | :--- |
| [`crates/vector-cdc`](crates/vector-cdc/src/lib.rs) | `chunk_boundaries_avx2_or_scalar`, `fast_hash64`, `CuckooDedupTable`, `sha256`, `PersistentWorkerPool` | Hashless AVX2 CDC (`4.35 GB/s`), lock-free Cuckoo dedup, hardware SHA-NI / AVX2 8-way `SHA-256`, flat persistent worker pool |
| [`crates/delta-lz`](crates/delta-lz/src/lib.rs) | `estimate_entropy` (`EntropyGate`), `compute_sketch` (`OdessSketch`), `ByteShuffleMode`, `encode_delta`, `compress_lz`, `compress_rans4`, `compress_cold_archive` | `< 5 us` Shannon entropy bypass (`EntropyGate`), AVX2 `vpshufb` `rol16/rol32` IEEE-754 exponent byte-shuffle (`BF16`/`FP32`), delta-first compression + LZ4 + 4-way interleaved `rANS` |
| [`crates/midas-store`](crates/midas-store/src/lib.rs) | `MidasClassifier` (`StreamTemp` 4-stream FDP), `SuperblockStreamWriter` (`2 MiB`), `LearnedIndex` (`LeaFTL`), `SuperblockFileReader` | `<= 16 MiB` bounded Win11 `CreateIoRing` (`FILE_FLAG_NO_BUFFERING`) & Linux `io_uring` (`O_DIRECT`) sequential superblocks (`WAF = 1.000`), `O(1)` lookup, multi-wave spill/reopen safe |
| [`crates/nand-womv`](crates/nand-womv/src/lib.rs) | `QlcNandSimulator`, `WomVPage`, `UsbTransferSim` | 4-bit QLC voltage-monotonic WOM-v overwrite simulator (`5+` adversarial / `12`-gen coset erase-free), FDP + Greedy GC endurance proving |
| [`crates/flashstream-engine`](crates/flashstream-engine/src/lib.rs) | `pack_dir`, `unpack_container`, `sync_dir`, `run_all_benchmarks`, CLI `flashstream-engine` | `.fls` container CLI (Zip-Slip & bomb guarded, `SHA-256` verified) + 5-bench SSD/USB/AI-checkpoint suite |

### Pillar D — `HyperDIMM` Slot-2 RAM, Visual ZRAM, SDKs & Ring-0 `vmem-zram` Swap Drivers (2 Crates + SDKs)

| Component | Key Modules & Primitives | Exact Capabilities |
| :--- | :--- | :--- |
| [`crates/vmem-zram`](crates/vmem-zram/src/lib.rs) + [`linux/vmem_zram_shim.c`](crates/vmem-zram/linux/vmem_zram_shim.c) | `#![no_std]` 64-stripe `4 KiB` swap codec (`TAG_ZERO`, `TAG_SAME64`, `TAG_BDI16`, `TAG_LZ4K`, `TAG_RAW4K`, `2.5 GiB` hard pool cap), `IOCTL_VMEM_ZRAM_QUERY_STATS` | Compiles to **`12.7 KB` Windows 11 x64 WDM `.sys`** (`kernel-sys`, zero `.rlib`, `0` panic paths, `0` AVX, `NtCreatePagingFile`) AND **Linux `5.15..7.x` `blk_mq` `.ko`** (`linux-ko`, beats native `zram.ko` 5/5) |
| [`crates/vmem-dimm`](crates/vmem-dimm/src/lib.rs) | **Slot-2 Core v2 (`dimm.rs`, `os_pager.rs`, `codec.rs`):** 64-stripe sharded `HyperDimm` (`CLOCK` + `thread_local!` `LAST_FAULT_GRANULE` stride fault-ahead + Linux atomic `os_publish_granule_atomic` `mremap`), 8-variant `CompressedGranule` (`Zero`..`Tier4FlashSpill`), 16-shard Auto-CoW Dedup, 3-way `dimm_memcpy`, `dimm_filter_sum_u32`<br>**`VMem HyperShift` (`hypershift.rs`, `injector.rs`):** `HyperShiftCoordinator`, stack-only `SuspendedSiblings` (`MAX_PAUSE_THREADS=256`, `ProcessHeap`-deadlock-free micro-pause), `transmute_existing_process_vmas`, MCP/compiler/service denylist (`python.exe` allowed)<br>**Session-0 Services & UI (`smart_reclaim.rs`, `kernel_tier.rs`, `gui.rs`):** `SeDebugPrivilege` + `Dịch vụ Windows & Nền` aggregation, clean Win11 theme + `UiAction::ElevateToAdmin`<br>**SDK/FFI (`ffi_alloc.rs`, [`include/vmem_dimm.h`](include/vmem_dimm.h), [`sdk/python/vmem_accel.py`](sdk/python/vmem_accel.py)) & `TurboFS`** | Zero-Admin `HyperShift` Desktop/Tray GUI (`0%` ZRAM, `SeDebugPrivilege` Session-0 Windows service sweep); deadlock-free live-process `vmem_dimm.dll` attach + parasitic `MEM_DECOMMIT` -> `HyperDIMM v2` transmutation (`-69.5%` WS & `-71.7%` Commit on `192 MiB` unhooked process); 64-stripe VEH/`SIGSEGV` Slot-2 RAM (`4–32 GiB`, atomic Linux `mremap` publication); PE64 IAT / `LD_PRELOAD` hook; multi-GB CSV/Log Cruncher |

### Pillar E — `VMem TurboFS` & Native Windows Explorer Context Menu (`WinRAR`-Style) *(Added locally post-`v5.3.1`)*

| Component | Key Primitives | Exact Capabilities |
| :--- | :--- | :--- |
| [`crates/vmem-dimm/src/turbo_fs.rs`](crates/vmem-dimm/src/turbo_fs.rs) | `scan_directory`, `turbo_search_tree`, `turbo_copy` (`Independent`/`InstantClone`/`CompressedWof`), `turbo_move`, `turbo_delete`, `smart_wof_compress`, `turbo_pack_vpk` / `turbo_unpack_vpk`, `run_explorer_benchmark`, `validate_safe_delete_target` | `FindFirstFileExW` (`FindExInfoBasic \| FIND_FIRST_EX_LARGE_FETCH`); ReFS `FSCTL_DUPLICATE_EXTENTS_TO_FILE` & NTFS `CreateHardLinkW` `O(1)` clone; directory-batched (`32` files/worker) + `4 MiB` double-buffered `FileEndOfFileInfo` copy; `NtSetInformationFile(64)` POSIX parallel delete (symlink/junction safe + protected OS root guard); `EntropyGate` + `wof.sys` (`FSCTL_SET_EXTERNAL_BACKING`) for **0% bloat on read**; sequential `.vpk` container (`VMEMVPK1`, `WAF=1.000`, `FNV-1a`, Zip-Slip guarded) |
| [`crates/vmem-dimm/src/shell_ext.rs`](crates/vmem-dimm/src/shell_ext.rs) & [`src/bin/vmem_shell.rs`](crates/vmem-dimm/src/bin/vmem_shell.rs) | `install_explorer_context_menu`, `uninstall_explorer_context_menu`, `set_win11_classic_context_menu`, `read_explorer_clipboard`, `run_explorer_shell_popup`, binary `vmem-shell.exe` | Zero-Admin `HKCU\Software\Classes` cascading `VMem Turbo ▶` right-click submenu (`*`, `Directory`, `Directory\Background`) — **0 DLL injection into `explorer.exe`**; reads native `Ctrl+C`/`Ctrl+X` (`CF_HDROP` + `Preferred DropEffect`); Win11 classic right-click toggle; `#![windows_subsystem = "windows"]` zero-console dark popup + `SHChangeNotify`; wired into Tab 2 (`2. Tích Hợp Explorer ⚡ (WinRAR)`) of [`gui.rs`](crates/vmem-dimm/src/gui.rs) |

---

## 3. Master Command Cheat Sheet

### Workspace Build, Static Check & Test
```powershell
$env:RUSTFLAGS = "-D warnings"
cargo check --workspace --all-targets -j 2
cargo test --workspace --release -j 2 -- --test-threads=1
cargo build --release -j 2 -p vmem-dimm -p vmem-gguf -p hyperram-v3 -p flashstream-engine -p hyperram-engine
```

### User App, ZRAM & Native Windows Explorer Integration (`vmem-dimm` & `vmem-shell`)
```powershell
vmem-dimm                                           # Start HyperShift Zero-ZRAM Tray & Explorer Control Center
vmem-dimm hypershift-test [--mib 192]               # Live unhooked process -> HyperDIMM v2 migration proof (0% ZRAM)
vmem-dimm gui --tray                                # Start silently in Windows System Tray
vmem-dimm explorer                                  # Open Tab 2 (Native Explorer Integration)
vmem-dimm shell install | uninstall | status        # Manage HKCU "VMem Turbo" right-click menu (0 Admin)
vmem-dimm shell classic-on | classic-off            # Show VMem Turbo directly on Win11 1st right-click
vmem-dimm explorer-bench [--files 1500 --large-mib 64]
vmem-dimm copy <src> <dst> [--clone | --wof]        # TurboCopy / O(1) Clone / Smart WOF
vmem-dimm move <src> <dst>                          # Atomic rename or verified cross-drive move
vmem-dimm delete <target>                           # NT POSIX parallel unlink (guarded)
vmem-dimm wof <target> [--xpress8k|--xpress16k|--lzx|--decompress]
vmem-dimm pack <src> <out.vpk> | unpack <in.vpk> <dst_dir>
vmem-dimm arena --gib 12                            # 12 GiB Slot-2 HyperDIMM vs OS RAM
vmem-dimm crunch --stream-gib 10                    # 10 GiB (894M rows) compressed SIMD cruncher
vmem-dimm run --gib 12 -- python.exe -c "..."       # PE64 IAT / LD_PRELOAD Slot-2 app hook
vmem-dimm driver status | build | install | uninstall
vmem-dimm linux-duel --mib 256                      # Linux vmem_zram.ko vs native zram.ko
python sdk/python/vmem_accel.py --self-test         # Verify C/Python shared library SDK
```

### AI/LLM (`vmem-gguf`, `vmem-ai`), Analytics (`hyperram-v3`), Storage (`flashstream-engine`) & Validation
```powershell
vmem-ai bench-all                                   # 1M Exact H-B&B, TW-DF11, Dual-Queue PingPong, Exact-Tree-Spec
vmem-ai bench-resonant [--vocab 65536 --dim 1024]     # L2 Phase-CAM + 128B Column-Slab + Gate-Abort + DeltaWave
vmem-ai bench-resonant-real <model.gguf>              # Real GGUF output.weight + SwiGLU Resonant-ColSlab audit
vmem-ai bench-1m-exact --tokens 1048576 --dim 512   # DeepSeek-V4.1 native D=512 1M Exact H-B&B (63.94x vs PyTorch SDPA)
vmem-ai bench-real <model.gguf_or_safetensors>      # Real untouched BF16 TW-DF11 + Dual-Queue Ping-Pong audit
vmem-ai inspect-gguf <model.gguf>
bash scripts/run_colab_resonant_v7.sh               # Verilator RTL + Yosys + CUDA PTX + SM75 v7 Qwen4-35B-A3B Colab runner
# Build SM75+ v6 CUDA accelerator (see docs/VMEM_APEXAI_SM75_ARCHITECTURE.md):
# nvcc -O3 -DNDEBUG -std=c++17 -arch=sm_75 -use_fast_math --ptxas-options=-v --compiler-options '-fPIC -O3' \
#   -DGGML_USE_CUDA -DGGML_CUDA_USE_GRAPHS -I$LLAMA_SRC/ggml/include -I$LLAMA_SRC/ggml/src -I$LLAMA_SRC/ggml/src/ggml-cuda \
#   -c crates/vmem-gguf/cuda/vmem_sm75_iq_smem.cu -o /tmp/vmem_sm75_iq_smem.o
# g++ -shared -o /tmp/libvmem_sm75_iq_smem.so /tmp/vmem_sm75_iq_smem.o -L$LLAMA_BIN -L/usr/local/cuda/lib64 -l:libggml-cuda.so -l:libggml-base.so -lcudart -ldl -Wl,--no-as-needed
hyperram-v3 run-all                                 # All 8 v5 suites (<=140 MiB commit each)
hyperram-v3 bench-dist-c | bench-jit-fusion | bench-amac-autotune | bench-energy-sched | bench-clickbench | bench-faiss-duel | bench-hypervram | bench-sota-duel
vmem-gguf demo-opencl | bench-sota-ai --quick
vmem-gguf inspect <model.gguf> [vram_mib] [ram_mib]
vmem-gguf bench-engram <model.gguf> [tokens] [io_threads]
vmem-gguf run-qwen4 <model.gguf> <llama_bin> "<prompt>" [n_predict] [vram_mib] [ram_mib]
vmem-gguf serve-qwen4 <model.gguf> <llama_bin> [127.0.0.1:8080] [ctx] [vram_mib] [ram_mib]
flashstream-engine pack <dir> <out.fls> | unpack <in.fls> <dir> | sync <dir> <old.fls> <new.fls> | benchmark-all
hyperram-engine status | optimize [--apply] | benchmark-all
hyperram-v2 run-all
python validation/run_independent_validation.py --skip-gpu --vmem-bin-dir target/release
```

---

## 4. Verified Headline Benchmarks (Observed Evidence Only)

- **Physical Host Baselines (`i5-8250U` DDR4-2400 + `Samsung 870 EVO` SATA SSD):**
  - `WinSAT mem`: `16.98 GB/s` · McCalpin `STREAM`: `11.99 GB/s` Copy / `11.10 GB/s` Triad · `LMbench`: `1.24 / 4.49 / 26.02 / 107.03 ns` (L1/L2/L3/DDR) · SATA `C:\`: `353.5 MB/s` W / `485.5 MB/s` R (`83.4 / 30.3 MB/s` RND4K).
- **CPU `HyperRAM` & `HyperDIMM`:**
  - `VarWidthPforColumn` (`Dist C`, 8T): **`301.16 GB/s`** (`6.22x` CR) · `SimdForArray`: `129.52 GB/s` (`144.70 GB/s` Turbo, **`2.51x` `GB/Joule`** 60s Intel RAPL).
  - `HyperDIMM` Arena: `12.0 GiB -> 457.5 MiB` (`26.9x`) at **`1,090.71 GB/s` `SUM`**, **`1,441.34 GB/s` `O(1)` CoW Fork** (Windows); **`1,664.45 GB/s` `SUM`**, **`4,400.95 GB/s` `CoW Fork`** (Ubuntu). Pure Ring-3 (`0x20000`) `4 GiB` verified at `893.70 GB/s` `SUM` and PE64 IAT `python` `225.5x` (`LD_PRELOAD` Python Linux: `8,135.4x`).
- **Independent Upstream Validation ([`validation/RESULTS_REPORT.md`](validation/RESULTS_REPORT.md)):**
  - Beats `DuckDB 1.3.2 / 2.0.1` by **`3.42x–1,971.16x`** across `ALP`, `FSST`, and `ClickBench 4M`.
  - Beats `Meta FAISS 1.16.1` (`IVF-SQ8`) up to **`3.91x`** (`357K–567K QPS` @ `~32x` `RaBitQ` code compression).
  - Beats `liblz4` / `zstd -9` / `C-Blosc2` on all 3 AI tensor/KV streams (**`2.38x–3.92x`** CR).
- **`HyperVRAM`, `vmem-gguf` & Turing `SM75+` `v6` (`Tesla T4 15 GiB`, Colab vs `PyTorch 2.14.1+cu130` & `llama.cpp b13267`):**
  - OpenCL `INT4` GEMV: **`0.0324 ms` (`1,036.39 GB/s`, `2.16x` vs `PyTorch FP16`)** and **`1,121.77 GB/s`** (`0.1197 ms`) on real `DeepSeek-V4.1` `blk.0.attn_output_a` (`8192x4096`); `1.58-Bit TQ1_0` T-MAC: **`0.0359 ms` (`934.16 GB/s`, `18.96x` CR)**; `GQA` KV Decode: **`0.0446 ms` (`5.17x` vs `PyTorch FP16`)**; `Gated-DeltaNet`: **`0.0188 ms` (`29.10x` vs `PyTorch FP16`)**.
  - **Live `Qwen4-35B-A3B` (`56.38B`, `UD-IQ1_M` `20.81 GiB`) with `vmem_sm75_iq_smem.cu` v6 (`0` pruning, `0` cross-turn `ngram-mod`, `0 B` spill on `11/11` kernels):** `output.weight` (`286 MiB`) **`1.213 ms` (`235.8 GB/s` = `96.8%` `cudaMemcpy`, `1.72x` vs stock `2.083 ms`)**; `llama-bench`: `pp2 65.36`, `pp4 120.99`, **`pp6 163.44 ± 1.9` (`+62.6%` warm / `+134.5%` cold)**, **`pp8 189.78 ± 0.3` (`+49.7%`)**, **`tg32 58.71 ± 0.5`** (`+18.6%` warm / `+35.1%` cold); single-stream `llama-server` (`-np 1`, pure `draft-mtp`): **`105.26 tok/s` WARM (`88.20–96.98` FRESH #1)** `JSON-10obj`, **`99.49`** `Math-Algo`, **`95.76`** `Edit-Refactor`, **`85.04`** `Code-Rust`; continuous batching `-np 32 NO-SPEC`: **`100.03` dec / `119.86` tot (`+7.6%`)**; `EngramAccelerator` on real `10.729 GiB` PLE: **`16,086.8 tok/s` (`100.10x` Cold-SSD) / `364,995.5 tok/s` (`2,271.27x` Warm AMAC)**.
  - **Live `Qwen4-35B-A3B` 3-Tier Overcommit (`0B` Swap):** `IQ2_S` `300.04 / 40.03 tok/s`, `IQ4_XS` (`29.84 GiB`) `168.47 / 17.22 tok/s`, `Qwen3.5-122B` (`34.12 GiB`) `0%` OOM.
- **`VMem ApexAI` (`crates/vmem-ai`, `0`-Bit-Drop Real Frontier Checkpoints on Live Colab `Tesla T4`):**
  - **`DeepSeek-V4.1-Flash-1214` Exact `1,048,576`-Token (`1M`) Attention (native `D=512`, `1` KV head = `2,048 MiB`/L):** **`3.0580 ms`** (`0.0739 ms` Envelope + `2.9841 ms` Exact SRAM Flash) = **`63.94x` faster than unmodified `PyTorch 2.14.1+cu130 SDPA FP16` (`195.5306 ms`)** (`333.39x` CPU: `3,275.67 -> 9.83 ms`), **`3/4,096` pages (`99.93%` skipped)**, **`17.06 MiB`/L (`682.4 MiB` / 40L vs `80 GiB` OOM)**, **`Max Abs Diff = 0.00e0`, `Cosine = 1.00000000`**.
  - **Real Untouched `BF16` `TW-DF11` (`65,536/65,536` bit-exact) + Dual-Queue Ping-Pong:** `Qwen4-35B-A3B` `MTP-BF16` (`3.51 GiB`): `264.12 -> 194.27 MiB` (**`11.77 bpw`**, `1.36x` denser, `3.4834 vs 3.5895 ms` = `1.03x` faster than raw `BF16`, **`1.52x`** Ping-Pong); `DeepSeek-V4.1` SafeTensors (`6.91 GiB`): **`12.17 bpw`**, **`333.88 GB/s`** In-SRAM, `1.35x` Ping-Pong; `DSpark.gguf` (`7.92 GiB`): **`12.10 bpw`** (`11.63 bpw` `attn_output_b`), `1.41x` Ping-Pong.
  - Local `i5-8250U` + `Radeon 520` + `UHD 620`: `H-B&B` `1M` (`D=64`): `1.1143 ms` UHD 620 (`248.8x` CPU); `TW-DF11` `11.57 bpw`; Ping-Pong `1.35x` R520; `Exact-Tree-Spec` `1.31x` (`100%` Bit-Exact); `Resonant-ColSlab` (`16384x512` `128-bit` CAM + `1024x512` ColSlab): `Radeon 520` `10.84x` CAM (`43.39 GB/s`) & `5.71x` ColSlab (`cos=0.999525`).
  - **Live Colab `Tesla T4` `Resonant-ColSlab` (`v7` + `rtl/` + `vmem-ai`):** `Verilator 5.020 -Wall` (`0` warnings, `cam_pruned=96.88%`, `ffn_burst_reduction=9.60x`) & `Yosys 0.33 cmos2` (`11,660` std cells, `0` memories); `vmem-ai bench-resonant-real` (`Qwen4` `output.weight 248320x2048`): `CUDA-PTX-sm75` **`16.3530 -> 0.8555 ms` (`19.12x`, `336.71 GB/s`, `Top5=100.0%`)**, `OpenCL ColSlab` **`1.43x`** (`cos=0.988766`); `vmem_sm75_iq_smem.cu v7` (`0 B` spill, `<=64` regs): `nsys` cuts `output.weight` `101.71 -> 78.65 ms` (`1,356.5 -> 153.98 us/tok` = **`8.81x`**, `165` `cudaGraphLaunch`), `1590 MHz P0` `-lm dio` `llama-bench` hits **`140.02/151.12 pp8` (`+18.1%`, `100%` greedy parity)** for lossless `v7-GA` (`VMEM_PHASE_CAM=0`), **`166.86 pp8 / 60.13 tg64`** (`10%`) & **`156.59 pp8 / 57.23 tg64`** (`15%`), and `llama-server` + `mtp-Q4_K` hits **`60.43 pred / 122.52 prompt tok/s`** at `585 MHz`.
- **Ring-0 Swap Drivers & `VMem TurboFS`:**
  - Win11 `vmem_zram.sys` (`12.7 KB`): **`16.63 GB/s`** Zero, **`8.87 / 9.88 GB/s`** `LZ4K` (`25.4x`), **`1,134,779` RND4K IOPS**, mounted `Y:\` `DiskSpd` **`10.33 GB/s`** (`21.3x` SATA), `7.9M` IRPs `0` BSOD, **`+7.0 GiB`** Committed (`stress-ng` `16.46 GiB` `0` errors).
  - Linux `7.0` `vmem_zram.ko`: **`19.36 GB/s` / `4.62M` IOPS**, beats `zram.ko` **5/5** (`1.77x` BDI vs `zram.ko` `1.00x`, `+284.5 MiB` `MemAvailable` via `process_madvise`).
  - `VMem TurboFS` (`1,501` files / `87.4 MiB` on `C:\` SATA SSD, Bit-exact PASS): `TurboScan` **`3.4 ms` (`12.55x`)**, `TurboCopy` **`303 MiB/s` (`3.17x`)**, `Clone O(1)` **`599 MiB/s` (`6.3x`)**, `TurboPack .vpk` **`413 MiB/s` (`4.31x`, `167.42x` CR)**, `Smart WOF` **`-90.5%`** disk (`0%` read bloat; `1.7 ms` live popup `-96.1%`), `TurboDelete` **`8,509` files/s (`1.38x`)**.

---

## 5. Hard Physical Laws, Trade-Offs & Implementation Pitfalls (Never Forget!)

1. **x86-64 MMU / Cache-Line Hardware Law (Why Unmodified App RAM Always Bloats `1:1` on Access):**
   - Arbitrary unmodified binaries execute native load/store instructions requiring **uncompressed `64 B` cache lines** from DRAM via `CR3`. Therefore NO software RAM compressor (`MemCompression`, `zram`, `vmem_zram.sys`, `EmptyWorkingSet`) can prevent an app's trimmed pages from expanding back to `1:1` once actively accessed.
   - True **non-bloating `0%` expansion** happens only in: (a) **Inside VMem's own compressed-domain engines & SDKs** (`HyperRAM` / `HyperVRAM` / `HyperDIMM` / `vmem-gguf`), (b) **Storage / `Smart WOF` / `FlashStream` / `.vpk` tiers** (reading decompresses a small `4–64 KiB` chunk transiently into L2 cache), or (c) **Hardware CXL 3.0 / DIMM memory controllers** between L3 and DRAM.
2. **Where Upstream Systems Tie or Win (Honesty Guardrails):**
   - High-entropy encrypted/CSPRNG data ($H > 7.65$): `EntropyGate` skips at `1.00x`.
   - Uncompressed `FAISS HNSW32` (`~8 MiB+` graph): faster QPS at high `nprobe >= 16` (`HyperVectorV4` trades for `32x` smaller RAM).
   - `Parquet-ZSTD` disk-only size (`20.2` vs `29.5 MiB` on ClickBench): smaller archive, cannot query directly without decompression.
   - `PyTorch` `cuBLAS` Tensor Cores: wins dense `M > 1` `FP16` GEMMs (`HyperVRAM` wins `M = 1` memory-bound LLM decoding at `7.1x–512x` lower VRAM).
   - Loopback SMB2 (`VMem TurboDrive` idea): capped at ~1–2 GB/s (beats SATA/USB, slower than NVMe Gen4).
3. **Windows Ring-3 & Win32/NTFS Gotchas Solved in Code:**
   - Protected `Memory Compression` rejects `OpenProcess` in Ring-3 -> read `WorkingSetSize` (`+144`) via `NtQuerySystemInformation(5)` ([`kernel_tier.rs`](crates/vmem-dimm/src/kernel_tier.rs)).
   - SAFER `0x20000` token keeps `TokenElevation = 1` -> verify real admin via `CheckTokenMembership` (`S-1-5-32-544`).
   - `EmptyWorkingSet` alone leaves pages in `Modified Page List` -> follow with `NtSetSystemInformation(80, &3, 4)` (`MemoryFlushModifiedList`, works in Ring-3).
   - `wof.sys` `FSCTL_SET_EXTERNAL_BACKING` needs `GENERIC_READ` + `FILE_SHARE_READ | FILE_SHARE_DELETE` (no write share); `FSCTL_DELETE_EXTERNAL_BACKING` returns `342` when already uncompressed.
   - NTFS parallel threads >8 without directory batching thrash MFT locks (`worker_count = cores.clamp(4, 8)`, batch `32` files, skip ReFS IOCTL probe on NTFS, skip EOF prealloc `< 128 KiB`).
   - Under Win11 `VBS=2` / HVCI, Ring-0 IMC DRAM counters are blocked by Hyper-V — rely only on sanctioned user counters (`pdh.dll` EMI RAPL, `RDTSCP`, `IOCTL_DISK_PERFORMANCE`).

4. **Turing `SM75+` CUDA & Linux Demand-Paging Gotchas Solved in `v5.5.0`:**
   - On Windows `HyperShift`, never heap-allocate inside `transmute_existing_process_vmas()` while sibling threads are suspended (`ProcessHeap` lock deadlock in `uv`/`python`/MCP runners): keep `SuspendedSiblings` stack-only (`MAX_PAUSE_THREADS = 256`), pre-allocate `BTreeMap`/`Vec` capacity + acquire `overlay_mutex()` outside the pause window, denylist `uv.exe`/`colab*.exe`/`mcp-*.exe`/`pip.exe` (keep `python.exe` allowed for `tests.rs`), and skip Defender PPL EXEs (`msmpeng.exe`, `nissrv.exe`, `mpdefendercoreservice.exe`) while enabling `SeDebugPrivilege` for Session-0 `svchost` sweeps.
   - `vmem_sm75_iq_smem.cu` (`v6` & `v7`) is ABI-coupled to `llama.cpp b13267`'s mangled `ggml_cuda_mul_mat_vec_q` symbol; `VMEM_Q4K_B1=1` can cause a `1e-7` FP32 tie-break after `~70` tokens (set `VMEM_Q4K_B1=0` for `517/517` stock reduction order). For `v7` `Phase-CAM`, always normalize across exact `[gmin, gmax]` `128`-bin histograms with `max_cand = nrows` (fixed spans/small caps truncate vocab IDs `>50k`), keep `enable_phase_cam = false` as lossless default (`phase_cam_pct = 15` coherent opt-in default since `5%` degenerates `"WHY WHY"` on real logits), use `-lm dio -lzm on` on `12 GiB` Colab hosts (avoids `20.8 GiB` `mmap` thrash), and track `nvidia-smi` clocks (`585 MHz` vs `1590 MHz P0`).
   - Never pass `LD_PRELOAD` on `nsys` itself (`rc=139`); use `nsys profile ... env LD_PRELOAD=... llama-bench`. Never route `Q8_0` / small `Q5_K` to `MMQ` (`1.73x` `stream_k_fixup` regression), never use dynamic `float tmp[8]` (spills registers), never coalesce `m > 3` in one CTA (`595 us` straggler), and never extend persistent `s_y` to `512`-row `Q5_K`/`Q8_0`.
   - On Linux `vmem-dimm`, never `mprotect(RW)` a live granule before `decode_into` completes — always decode into a private anonymous `mmap` stage and publish atomically via `mremap(MREMAP_MAYMOVE | MREMAP_FIXED)` (`os_publish_granule_atomic`) with `thread_local!` `LAST_FAULT_GRANULE`.

---

## 6. Current Git & CI State (`v5.5.2+` / `Resonant-ColSlab v7`)

- **Git `HEAD` (`de48242+`):** Clean 27-crate workspace + `rtl/` on `main` (local post-edit checks pass under `RUSTFLAGS="-D warnings"`: `cargo check --workspace --exclude vmem-dimm -j 1`, `vmem-dimm --release --lib` `8/8`, `vmem-ai --release` `8/8`; note `cargo build -p vmem-dimm` on Windows cannot overwrite `target\release\vmem_dimm.dll` while host MCP child processes still map the old DLL). GitHub Actions workflows (`ci.yml`, `benchmark.yml`, `independent-validation.yml`) trigger automatically on push.
- **Latest Landed Components (`v5.5.2` + `Resonant-ColSlab v7`):**
  - **`Resonant-ColSlab` (`crates/vmem-ai/src/resonant_colslab.rs`, `rtl/`, `crates/vmem-gguf/cuda/vmem_sm75_iq_smem.cu` v7, [`scripts/run_colab_resonant_v7.sh`](scripts/run_colab_resonant_v7.sh)):** Verilator `5.020 -Wall` (`0` warnings) & Yosys `0.33` (`11,660` std cells) CMOS RTL + CUDA PTX/OpenCL kernels (`19.12x` on `Qwen4` `output.weight`) + `0`-spill `v7` CUDA runtime (`8.81x` `output.weight` under `nsys`, `+18.1% pp8` greedy-identical `v7-GA`, coherent `15%` opt-in `Phase-CAM`).
  - **`vmem-dimm` Hardening (`ded6d0b`, `8a79b4d`, `99b9a0d`, `ce5d512`):** `SuspendedSiblings` stack-only micro-pause fixing `SuspendThread`+`ProcessHeap` deadlocks + MCP/Colab denylist, `SeDebugPrivilege` Session-0 Windows service sweep (`Dịch vụ Windows & Nền`), and clean Win11 `gui.rs`.
  - **Documentation Monograph:** [`docs/VMEM_APEXAI_SM75_ARCHITECTURE.md`](docs/VMEM_APEXAI_SM75_ARCHITECTURE.md) (incl. Section 6 `v7` + RTL Colab verification) + synced `README.md`, `PAPER.md`, `PAPER_VI.md`, `CHANGELOG.md`, `Codebase.md`.
