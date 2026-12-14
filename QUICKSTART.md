# VMem v5.3.1 — Production Quickstart (Visual Stealth ZRAM & Zero-Admin Slot-2 Accelerator)

**Author & Copyright Holder:** **Bui Gia Bao (`@baobao1044`)** — [`https://github.com/baobao1044/VMem`](https://github.com/baobao1044/VMem)  
**License:** Free for personal, student & non-profit academic research with mandatory attribution ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`CITATION.cff`](CITATION.cff)). Commercial/corporate use requires a paid license ([`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)).

---

## 1. Zero-Admin Desktop & System-Tray App (Windows 10/11 `x86_64`)

**No Administrator / UAC prompt. No kernel driver installation. UEFI Secure Boot stays ON. 100% safe alongside Riot Vanguard / EasyAntiCheat / BattlEye.**

1. Download **`vmem-v5.3.1-x86_64-windows.zip`** from [**GitHub Releases**](https://github.com/baobao1044/VMem/releases/tag/v5.3.1) and extract it to any folder (keep `vmem-dimm.exe` and `vmem_dimm.dll` together).
2. Double-click **`vmem-dimm.exe`**:
   - **Real-Time Visual Stealth ZRAM Swapper (For Everyday Running Apps):** Continuously detects idle/cold sub-processes (`Chrome`, `Edge`, `VS Code`, `language_server`, `Discord`, etc.) with live before/after ZRAM progress bars (`-37%` to `-96%`) and silently pushes cold pages into Windows In-RAM ZRAM (`MemCompression`, plus 1-click **Turbo Flush / Ring-0 `VMemZRam0`** when desired), keeping Task Manager RAM light with `0%` SSD wear and `~3.7 MB` footprint.
   - **Slot-2 Logical RAM & Logical Bandwidth Engine (`+24.0 GB` Logical Space · `800–1,860+ GB/s` SIMD):**
     - **Drag & Drop any `.exe`** directly onto the VMem window (or click **`+ Chạy .exe (+24G)`**) to launch it transparently with `vmem_dimm.dll` demand-paged Slot-2 compressed memory.
     - **Drag & Drop any file or folder** onto the VMem window (or click **`+ Ghim File RAM`**) to pin datasets into compressed Slot-2 RAM (`0 MB` SSD swap wear).
     - Click **`⚡ Test 4 GB Logic`** anytime to verify `4.0 GiB -> ~153 MiB` (`26.9x`) and `>900 GB/s` compressed-domain SIMD bandwidth live on your CPU (`AVX2` or `128-bit SSE2` fallback).
   - Closing the window (`X`) minimizes VMem quietly to the **Windows System Tray**.

*(Tiếng Việt: Giải nén `vmem-v5.2.0-x86_64-windows.zip`, bấm đúp **`vmem-dimm.exe`** là chạy ngay với **0% quyền Admin, 0 driver nhân, giữ nguyên Secure Boot & Anticheat**. Kéo-thả trực tiếp file `.exe` hoặc thư mục dữ liệu vào cửa sổ VMem để bơm Thanh RAM Logic Slot-2 `+24 GB` & băng thông SIMD nén `800–1,600+ GB/s`!)*

---

## 2. Zero-Admin CLI Accelerator (Windows & Linux `x86_64`)

```powershell
# 1. Transparently launch ANY heavy app (Python, Node.js, data tool, CLI) with 16 GiB Slot-2 Logical RAM:
#    - Windows: User-mode PE64 IAT hook via vmem_dimm.dll (0% Admin)
#    - Linux:   User-mode LD_PRELOAD via libvmem_dimm.so (0% root)
./vmem-dimm run --gib 16 -- python -c "b = bytearray(512 * 1024**2); print('Allocated:', len(b))"

# 2. Crunch a multi-GiB log/CSV/telemetry file (or synthetic 10 GiB stream) in compressed SIMD registers:
./vmem-dimm crunch --stream-gib 10

# 3. Benchmark 4..12 GiB Slot-2 Demand-Paged Arena vs Native OS RAM on your machine:
./vmem-dimm arena --gib 4
```

---

## 3. Drop-In Production SDKs (Python · C / C++ · Rust)

### A. Python 3 (`0` `pip` packages — pure `stdlib` `ctypes`)

```python
from sdk.python.vmem_accel import VMemArena, VMemU32Array

# 1. Self-test & live hardware bandwidth check:
#    python sdk/python/vmem_accel.py --self-test

# 2. Compressed-domain SIMD array (e.g. 67M uint32 = 256 MiB logical in ~9.5 MiB physical RAM):
col = VMemU32Array.from_u32([100_000 + (i & 7) for i in range(1_000_000)])
total = col.sum_u64()                        # 800 - 1,600+ GB/s in-register SIMD (0 decompression writeback!)
hits = col.count_ge(100_006)                 # Algebraic predicate pushdown on compressed granules
clone = col.fork_cow()                       # O(1) Copy-on-Write writable clone (>1,400 GB/s, 0 extra RAM)
clone[0] = 999_999                           # Mutates ONLY the single touched 64 KiB CoW granule!
assert col[0] == 100_000 and clone[0] == 999_999

# 3. Raw 64-bit demand-paged compressed byte arena (exposes ctypes buffer / pointer):
with VMemArena(reserve_bytes=4 * 1024**3) as arena:
    buf = arena.alloc_buffer(64 * 1024**2)   # 64 MiB virtual view, demand-paged in 64 KiB compressed granules
    buf[0] = 0x5A
    arena.squeeze()                          # Re-pack hot pages back into Tier-2 compressed RAM (0 MB hot RSS)
```

### B. C99 / C++17 (`include/vmem_dimm.h` + `vmem_dimm.dll` / `libvmem_dimm.so`)

```c
#include "include/vmem_dimm.h"
#include <stdio.h>

int main(void) {
    VMemDimmHandle *h = vmem_dimm_create(4ULL << 30, 32ULL << 20); // 4 GiB logical, 32 MiB hot window
    uint8_t *ptr = vmem_dimm_alloc_zeroed(h, 256ULL << 20);        // 256 MiB unified 64-bit pointer!
    ptr[0] = 42;                                                   // Hardware VEH/SIGSEGV demand-paged
    vmem_dimm_squeeze(h);                                          // Compress hot window -> 0 B hot RSS

    VMemDimmStats st;
    vmem_dimm_stats(h, &st);
    printf("Logical: %llu MiB -> Physical: %llu KiB (%.1fx)\n",
           (unsigned long long)(st.allocated_logical_bytes >> 20),
           (unsigned long long)(st.total_physical_bytes >> 10),
           st.effective_compression_ratio);
    vmem_dimm_destroy(h);
    return 0;
}
```

### C. Rust (`#[global_allocator]` or Explicit `HyperDimm`)

```rust
use vmem_dimm::HyperDimmGlobalAlloc;

// Route large allocations (>= 1 MiB) automatically into Slot-2 Demand-Paged Compressed RAM:
#[global_allocator]
static GLOBAL: HyperDimmGlobalAlloc = HyperDimmGlobalAlloc::new();
```

---

## 4. Optional Ring-0 OS Kernel Swap Drivers (For Systems Researchers)

When you explicitly want OS-wide `Committed` / `MemAvailable` kernel swap expansion (requires Admin/`TestSigning` on Windows or `root` + kernel headers on Linux):

- **Windows 11 (`vmem_zram.sys`, `12.7 KB` `#![no_std]` 64-Stripe WDM Driver — `16.63 GB/s`, `1.13M` 4K IOPS):**
  ```powershell
  ./vmem-dimm driver build
  ./vmem-dimm driver install
  ```
- **Ubuntu / Linux `6.x–7.x` (`vmem_zram.ko`, `#![no_std]` 64-Stripe `blk_mq` Driver — `19.36 GB/s`, `4.62M` 4K IOPS, beats native `zram.ko` across 5/5 workloads):**
  ```bash
  sudo ./vmem-dimm driver build
  sudo ./vmem-dimm driver duel --mib 256 --threads 4
  sudo ./vmem-dimm driver boost-avail --alloc-mib 768
  ```
