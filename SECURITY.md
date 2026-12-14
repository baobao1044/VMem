# Security Policy — VMem — Virtual Memory

- **Project**: **VMem — Virtual Memory** (`HyperRAM`, `HyperVRAM`, and `FlashStream`)
- **Author & Security Maintainer**: **Bui Gia Bao** ([`@baobao1044`](https://github.com/baobao1044))
- **Official Repository**: <https://github.com/baobao1044/VMem>
- **Direct Security Contact**: `baobgg1@gmail.com` (Email ID: `baobgg1`) | GitHub [`@baobao1044`](https://github.com/baobao1044)

---

## 1. Supported Versions

Because **VMem — Virtual Memory** operates directly at the hardware-OS boundary (runtime x86-64 AVX2 JIT emission, SIMD raw-pointer algebra, Win32 working-set FFI, dynamic GPU OpenCL drivers, and `2 MiB` raw superblock storage), security and memory-safety fixes are prioritized on the unified v3.0 workspace release line:

| Version | Workspace Scope | Security Support Status |
| :--- | :--- | :--- |
| **`5.4.x` (`main`)** | Unified 26-crate workspace (`HyperRAM v1–v5`, `HyperDIMM v2`, `HyperShift`, `TurboFS`, `HyperVRAM`, `FlashStream`) | **Actively Supported** |
| `< 5.0.0` | Earlier prototypes & legacy ZRAM prototypes | Superseded by `5.4.x` |

Note that **VMem — Virtual Memory** has **zero external `crates.io` dependencies** (`100%` pure Rust `std`), eliminating third-party supply-chain dependency vulnerabilities by architectural design.

---

## 2. In-Scope Systems Security Boundaries

We treat memory-safety, privilege, and cryptographic-integrity issues across the following four low-level subsystems as **in-scope security vulnerabilities**:

### 2.1 Runtime `W^X` Machine-Code JIT Buffers (`hyperram-jit`, `hyperram-jit-fusion`)
- Any violation or bypass of strict **`W^X` (`Write XOR Execute`)** page transitions (`VirtualAlloc` `PAGE_READWRITE = 0x04` during code emission -> `VirtualProtect` `PAGE_EXECUTE_READ = 0x20` + `FlushInstructionCache` prior to execution -> deterministic `VirtualFree(..., 0, MEM_RELEASE)` on `Drop`).
- Any path capable of allocating or leaving pages in `PAGE_EXECUTE_READWRITE` (`0x40`).
- Any x86-64 / 3-byte VEX encoding defect, RIP-relative 32-byte aligned constant displacement miscalculation, or violation of the **Microsoft Windows x64 ABI** (clobbering non-volatile GPRs `rbx, rbp, rsi, rdi, r12..r15`, clobbering non-volatile vector registers `xmm6..xmm15`, stack misalignment, or missing `vzeroupper`).

### 2.2 AVX2 / FMA3 `unsafe` SIMD Bounds & Virtual Memory Pool (`hyperram-simd`, `hyperram-algebra`, `hyperram-bitslice`, `hyperram-varpfor`, `hyperram-pool`, `hyperram-prefetch`, `vector-cdc`)
- Out-of-bounds vector loads/stores (`_mm256_loadu_si256`, `_mm256_i32gather_epi32`), tail-block buffer over-reads, unaligned pointer UB, or integer overflow in `SplitPlane`, `VarWidthPFOR`, `BitSlice`, `BDI` cache-line addressing, or `AMAC` ring-buffer state machines.
- Concurrency hazards, race conditions, or reference-count corruption in `VirtualRamPool`'s 64-shard Copy-on-Write (`CoW`) page table or Tier-4 cold-page spill/fault path.
- Missing runtime CPU feature guards (`is_x86_feature_detected!("avx2")` / `"fma"`) causing `SIGILL` / `STATUS_ILLEGAL_INSTRUCTION` on pre-AVX2 x86-64 processors.

### 2.3 Win32 `kernel32.dll` / `user32.dll` / `pdh.dll` FFI & OS Working-Set Guardrails (`hyperram-win11`, `hyperram-profiler`)
- Win32 `HANDLE` or `PDH_HQUERY` leaks across normal or error paths, invalid struct layouts (`#[repr(C)]`), or unchecked Win32 FFI buffer lengths.
- Bypass of fail-closed safety invariants in `hyperram-win11` / `hyperram-engine optimize`, including:
  - Modification of any process working set when `--apply` is **not** explicitly passed (`optimize` must always default to read-only `--dry-run`);
  - Trimming of the active foreground window process (`[FG-PROTECTED]`) or protected critical Windows system processes (`smss.exe`, `csrss.exe`, `wininit.exe`, `services.exe`, `lsass.exe`, `winlogon.exe`, `dwm.exe`, `svchost.exe`, `MemCompression`, `System`, `Registry`, `Secure System`).

### 2.4 Dynamic `OpenCL.dll` GPU Buffers & FlashStream Container Integrity (`hyperram-vram`, `flashstream-engine`, `midas-store`, `delta-lz`)
- Out-of-bounds GPU global/local work-item indexing or host-to-device `ClBuffer` size mismatches in `HyperVRAM` OpenCL 1.2 kernels (`INT4` GEMV and Flash-Decoding `INT4` KV-Cache), or unsafe `LoadLibraryA`/`GetProcAddress` handling when `OpenCL.dll` is absent or exposes 0 GPU platforms.
- Path-traversal (`../`, absolute drive injection, symlink escape) during `flashstream-engine unpack` / `sync` of untrusted `.fls` containers, malformed `.fls` header/LZ/delta decompression memory exhaustion, or bypass of per-chunk SHA-256 verification.

---

## 3. Responsible Disclosure Procedure

**Please DO NOT report exploitable memory-safety bugs, `W^X` JIT escapes, path-traversal issues, or crash PoCs in public GitHub Issues or Pull Requests.**

Instead, please report suspected vulnerabilities privately to **Bui Gia Bao (`@baobao1044`)** using either channel below:

1. **Direct Security Email (Primary)**:
   Send an email to **`baobgg1@gmail.com`** (Email ID: `baobgg1`) with the subject line:
   `[SECURITY][VMem] <Crate Name>: <Concise Vulnerability Summary>`
2. **GitHub Private Vulnerability Reporting**:
   Submit a private advisory via the **Security -> Report a vulnerability** tab on <https://github.com/baobao1044/VMem/security>.

### What to Include in Your Report
- Affected crate(s), file path(s), and function/line numbers (e.g., `crates/hyperram-jit/src/wx_mem.rs`);
- Host environment (`Windows 10/11` build, CPU model/AVX2 flags, `rustc --version`, and OpenCL GPU driver version if applicable);
- Minimal, deterministic Rust reproduction test or malformed `.fls` / query input demonstrating the boundary violation; and
- Assessment of impact (e.g., OOB read, `W^X` invariant violation, Win64 ABI clobber, `.fls` unpack path traversal, or DoS panic on untrusted input).

### Response Timeline & Coordinated Disclosure
- **Initial Acknowledgment**: Within **48 hours** of receipt.
- **Technical Triage & Reproduction**: Within **5 business days**.
- **Patch & Regression Test Release**: Target **7–14 days** depending on severity, accompanied by full credit to the reporter in the release advisory and `SECURITY.md` acknowledgments (unless anonymity is requested).

### Safe Harbor for Good-Faith Security Research
Good-faith security research conducted on your own local machines against **VMem — Virtual Memory** purely to identify, verify, and privately report security or memory-safety defects to **Bui Gia Bao (`@baobao1044`)** is explicitly authorized as a permitted non-commercial research activity under [`LICENSE`](LICENSE).
