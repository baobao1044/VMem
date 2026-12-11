# Contributing to VMem — Virtual Memory & Contributor License Agreement (CLA)
# Hướng Dẫn Đóng Góp & Thỏa Thuận Cấp Phép Người Đóng Góp

- **Project**: **VMem — Virtual Memory** (`HyperRAM`, `HyperVRAM`, and `FlashStream`)
- **Maintainer & Exclusive Copyright Holder**: **Bui Gia Bao** ([`@baobao1044`](https://github.com/baobao1044))
- **Repository**: <https://github.com/baobao1044/VMem>
- **Contact**: GitHub [`@baobao1044`](https://github.com/baobao1044) | Email: `baobgg1@gmail.com` (Email ID: `baobgg1`)

---

## 1. Bilingual Summary / Tóm Tắt Song Ngữ (EN / VI)

### English Overview
Contributions that strengthen the mathematical rigor, hardware portability, memory safety, or measured systems performance of **VMem — Virtual Memory** are welcome. Because VMem is a **zero-dependency pure-Rust systems codebase** distributed under a **Dual-License model** ([PolyForm Noncommercial 1.0.0](LICENSE) + [VMem Commercial Enterprise License](LICENSE-COMMERCIAL.md)), every Pull Request **must** satisfy two non-negotiable gates:
1. **Strict Systems Engineering Standards**: `0` external crates (`std` only, Rust 2021), `0` compiler warnings (`RUSTFLAGS="-D warnings"`), strict `W^X` (`PAGE_READWRITE` -> `PAGE_EXECUTE_READ`) and Win64 x64 ABI non-volatile register canary verification, bit-exact scalar fallbacks, and 100% honest, out-of-L3 hardware benchmarks.
2. **Mandatory Contributor License Agreement (CLA — Section 3 below)**: Submitting a Pull Request constitutes your legally binding grant allowing **Bui Gia Bao (`@baobao1044`)** to distribute and sublicense your contribution under **both** the free non-commercial academic license **and** paid commercial enterprise licenses.

### Tóm Tắt Tiếng Việt
Chào mừng các đóng góp cải tiến nền tảng toán học, độ an toàn bộ nhớ và hiệu năng phần cứng thực tế cho **VMem — Virtual Memory**. Vì VMem là kiến trúc hệ thống **100% Rust thuần (`0` crate phụ thuộc ngoài)** được phân phối theo mô hình **Bản quyền Kép** ([PolyForm Noncommercial 1.0.0](LICENSE) cho mục đích phi thương mại/học thuật và [Giấy phép Thương mại Doanh nghiệp](LICENSE-COMMERCIAL.md) có thu phí), mọi Pull Request **bắt buộc** tuân thủ hai nguyên tắc cốt lõi:
1. **Tiêu chuẩn Kỹ thuật Hệ thống Nghiêm ngặt**: Tuyệt đối **không** thêm bất kỳ thư viện ngoài nào từ `crates.io` (chỉ dùng `std`, Rust 2021), **0 cảnh báo biên dịch** (`RUSTFLAGS="-D warnings"`), kiểm định nghiêm ngặt bất biến `W^X` (`PAGE_READWRITE` -> `PAGE_EXECUTE_READ`) cùng canary thanh ghi bất biến Win64 ABI (`rbx..r15`, `xmm6..xmm15`), có nhánh scalar đối chiếu chính xác từng bit (bit-exact), và đo kiểm phần cứng thực tế trung thực ngoài bộ đệm L3 (báo cáo trung thực cả kết quả âm / giới hạn biên).
2. **Thỏa thuận Cấp phép Người Đóng góp Bắt buộc (CLA — Mục 3 bên dưới)**: Khi gửi Pull Request, người đóng góp đồng ý cấp cho tác giả **Bui Gia Bao (`@baobao1044`)** quyền vĩnh viễn, không hủy ngang, toàn cầu và miễn phí bản quyền để phân phối và cấp phép lại phần đóng góp đó theo **cả hai** nhánh: nhánh phi thương mại (`PolyForm Noncommercial 1.0.0`) **và** nhánh thương mại doanh nghiệp có thu phí (`LICENSE-COMMERCIAL.md`).

---

## 2. Engineering & Systems Coding Standards

### 2.1 Zero External Crates (`std`-Only Purity)
- Every crate in `crates/*` **must keep `[dependencies]` completely free of external `crates.io` packages** (only internal workspace sibling path dependencies are permitted).
- All hashing (SHA-256), SIMD vector kernels (AVX2/FMA3), JIT x86-64 machine-code emission, Win32/PDH system calls (`kernel32.dll`, `user32.dll`, `pdh.dll`), and dynamic GPU driver bindings (`OpenCL.dll`) must be implemented directly in pure Rust `edition = "2021"`.

### 2.2 Zero Warnings & SPDX Attribution Header
- Every Pull Request must compile with **zero warnings and zero errors** under:
  ```powershell
  $env:RUSTFLAGS="-D warnings"
  cargo check --workspace --all-targets -j 2
  ```
- Every crate entry file (`src/lib.rs` and `src/main.rs`) must preserve the canonical 3-line SPDX & copyright header at line 1:
  ```rust
  // SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
  // VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
  // Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.
  ```

### 2.3 `W^X` JIT Memory Invariants & Microsoft Win64 ABI Canary Checks
Any change touching runtime machine-code generation (`crates/hyperram-jit`, `crates/hyperram-jit-fusion`) **must** enforce all of the following safety invariants:
- **Strict `W^X` (`Write XOR Execute`)**: Memory pages must be allocated with `PAGE_READWRITE` (`0x04`) during byte emission, transitioned one-way via `VirtualProtect` to `PAGE_EXECUTE_READ` (`0x20`) followed immediately by `FlushInstructionCache` prior to execution, and released deterministically via `VirtualFree(..., 0, MEM_RELEASE)` on `Drop`. `PAGE_EXECUTE_READWRITE` (`0x40`) is **strictly forbidden** and must remain asserted against via `VirtualQuery`.
- **Microsoft Windows x64 ABI Compliance & Canary Tests**: Emitted kernels may mutate **only** Win64 volatile GPRs (`rax`, `rcx`, `rdx`, `r8`, `r9`, `r10`, `r11`) and volatile vector registers (`ymm0..ymm5`), must execute `vzeroupper` before `ret` to avoid AVX-SSE transition penalties, and **must be verified by unit-test ABI canary harnesses** proving zero clobbering of non-volatile GPRs (`rbx`, `rbp`, `rsi`, `rdi`, `r12..r15`) and non-volatile XMM registers (`xmm6..xmm15`).

### 2.4 SIMD / GPU Safety, Headless CI Resilience & Commit Discipline
- **Bit-Exact Scalar Fallbacks**: Every `unsafe` AVX2/FMA3 intrinsic kernel or OpenCL 1.2 GPU kernel must dynamically probe hardware support at runtime (`is_x86_feature_detected!("avx2")`, `list_opencl_gpus()`) and include a deterministic scalar reference implementation verified bit-exact (or within documented IEEE-754 FMA tolerance for FP32 reductions) in unit tests.
- **Headless CI Safety**: On headless CI runners where 0 OpenCL GPUs are present (such as GitHub Actions `windows-latest` VMs), tests must print an explicit CI notice and verify the CPU AVX2/scalar paths cleanly rather than panicking on missing GPU hardware.
- **Bounded Memory Footprint**: Keep per-test memory peaks bounded (`<= 140–178 MiB`), execute test suites compatible with `-j 2` and `--test-threads=1`, and automatically clean up temporary directories (`bench_tmp`) on exit.

### 2.5 Honest, Falsifiable Systems Benchmarking
- All performance claims must be measured on real hardware with working sets strictly exceeding L3 cache capacity (e.g., `32 MiB–256 MiB` vs `6 MiB` L3) or physical SSD `sync_all()` commit barriers.
- **Never fabricate, extrapolate, or cherry-pick numbers.** Whenever a baseline (such as `NativeU8`, `FastLanes-1024`, or low-probe `FaissIvfSq8`) outperforms VMem in a specific regime, document the negative result and microarchitectural root cause honestly.

---

## 3. Mandatory Individual & Corporate Contributor License Agreement (CLA)

> **LEGAL NOTICE — BINDING AGREEMENT UPON SUBMISSION**: PLEASE READ THIS CONTRIBUTOR LICENSE AGREEMENT CAREFULLY BEFORE SUBMITTING ANY PULL REQUEST, PATCH, CODE, DOCUMENTATION, OR OTHER MATERIAL ("CONTRIBUTION") TO **VMEM — VIRTUAL MEMORY**. BY OPENING A PULL REQUEST OR OTHERWISE SUBMITTING A CONTRIBUTION TO THIS REPOSITORY, YOU ACCEPT AND AGREE TO BE LEGALLY BOUND BY THE FOLLOWING TERMS.

### 3.1 Definitions
- **"Project Owner"** means **Bui Gia Bao** (`@baobao1044`, `https://github.com/baobao1044`, `baobgg1@gmail.com`), the original author and exclusive copyright and intellectual property steward of **VMem — Virtual Memory**.
- **"You" (or "Contributor")** means the individual person or legal entity submitting a Contribution to the Project. If You are an employee, contractor, or agent submitting a Contribution within the scope of Your employment or engagement, **"You"** includes both the submitting individual and Your employer/principal.
- **"Contribution"** means any original work of authorship, including source code, assembly/JIT routines, OpenCL kernels, mathematical proofs, benchmarks, tests, build scripts, or documentation, intentionally submitted by You to the Project Owner for inclusion in **VMem — Virtual Memory** (via GitHub Pull Request, commit, issue patch, or direct electronic communication).

### 3.2 Broad Dual-License Copyright Grant & Relicensing Authority
You hereby grant (and, to the maximum extent permitted by applicable law, assign a co-extensive commercial and non-commercial exploitation right) to **Bui Gia Bao (`@baobao1044`)** and his successors, assigns, and commercial/non-commercial licensees a **perpetual, irrevocable, worldwide, no-charge, royalty-free, transferable, non-exclusive copyright license, with the unrestricted right to sublicense and relicense through multiple tiers**, to reproduce, prepare derivative works of, publicly display, publicly perform, modify, distribute, and commercially or non-commercially exploit Your Contribution and any derivative works thereof under **ALL** of the following licensing models:
1. The **PolyForm Noncommercial License 1.0.0** (as set forth in [`LICENSE`](LICENSE)), or any successor non-commercial, academic, or open-source license selected at the sole discretion of **Bui Gia Bao**; **AND**
2. Any **paid, proprietary, closed-source, OEM, SaaS, Startup, or Enterprise Commercial Licenses** (as described in [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)) executed by **Bui Gia Bao (`@baobao1044`)** with third-party commercial customers, **without any obligation to notify You, obtain Your further consent, account to You, or share any licensing revenue or royalties with You**.

To the fullest extent permitted by applicable law (including Vietnamese Intellectual Property Law and international moral-rights treaties), You irrevocably waive and agree never to assert against **Bui Gia Bao** or his non-commercial or commercial licensees any moral rights (*quyền nhân thân* regarding modification or commercial bundling) that would impede the formatting, refactoring, combination, or commercial licensing of Your Contribution within **VMem — Virtual Memory**.

### 3.3 Irrevocable Patent License
You hereby grant to **Bui Gia Bao (`@baobao1044`)**, and to all recipients and commercial or non-commercial licensees of software distributed by **Bui Gia Bao**, a **perpetual, irrevocable, worldwide, no-charge, royalty-free, transferable, sublicensable patent license** to make, have made, use, offer to sell, sell, import, and otherwise transfer Your Contribution, where such license applies to any patent claims licensable by You (now or in the future) that are necessarily infringed by Your Contribution alone or by the combination of Your Contribution with **VMem — Virtual Memory**.

### 3.4 Representations, Warranties & Employer Clearance
By submitting a Contribution, You represent and warrant that:
1. Each Contribution is Your **100% original creation** (not copied from GPL/AGPL/LGPL, proprietary third-party code, leaked source, or incompatible third-party repositories);
2. You are legally entitled to grant the Dual-License Copyright and Patent rights above;
3. If Your employer or university claims intellectual property rights in works created by You, You have received explicit written permission from such employer or institution to make the Contribution under this CLA on their behalf, or they have waived all such rights in writing; and
4. Your Contribution introduces **zero external `crates.io` dependencies** and zero undisclosed third-party encumbrances.

### 3.5 CLA Sign-Off in Pull Requests
Please include the following attestation line in your Pull Request description:

```text
I have read CONTRIBUTING.md and hereby agree to the VMem — Virtual Memory Contributor License Agreement (CLA), granting Bui Gia Bao (@baobao1044) perpetual rights to distribute and sublicense my contribution under both PolyForm Noncommercial 1.0.0 and paid VMem Commercial Enterprise Licenses.
```
