# Báo Cáo Thực Nghiệm Toàn Diện — HyperRAM v1.1 + v2 (`hyperram-v2`)

> **Mọi số liệu trong báo cáo này được đo đạc trực tiếp 100% trên phần cứng thật** bằng công cụ `hyperram-v2` (`cargo run --release --manifest-path "d:\speed IO\crates\hyperram-v2\Cargo.toml" -- run-all`), sử dụng `hyperram_profiler` (Intel RAPL `pdh.dll`, `RDTSCP`, `APERF/MPERF`, `K32GetProcessMemoryInfo`, `GetProcessIoCounters`, `IOCTL_DISK_PERFORMANCE`) với kỷ luật chống phân trang nghiêm ngặt (`drop()` tuần tự giữa mỗi bài đo, kiểm tra `PageFaultDelta` và `FreePhys`).
>
> Trong phần đối đầu với các đối thủ (`duel-competitors`), báo cáo ghi nhận **trung thực cả điểm thắng lẫn điểm thua** (ví dụ các trường hợp `NativeU8Column`, `FastLanes-1024`, hoặc `VortexCascade` vượt trội hơn).

---

## 1. Suite 1: `verify-v11` — Kiểm Chứng Phần Cứng Toàn Diện

### 1.1. Kiểm Chứng Nhiệt & Năng Lượng RAPL Liên Tục 60 Giây (`512 MiB` Logical, 8T AVX2)

Cấu hình: 8 shard `SplitPlanePfor` (`512.0 MiB` logical, `200.0 MiB` vật lý = **2.56x**), chạy liên tục **60.60 giây** ở mức tải tối đa 8 luồng AVX2, đối chiếu với cửa sổ tham chiếu `Raw Vec<u32>` AVX2 8 luồng trong **10.18 giây**.

| Chỉ số đo đạc | `SplitPlanePfor` 8T (60.60s) | `Raw Vec<u32>` AVX2 8T (10.18s) | Tỷ lệ / So sánh |
| :--- | :---: | :---: | :---: |
| **Logical Bandwidth (Mean / Min / Max / StdDev)** | **35.07** / 18.26 / 41.87 / 5.14 GB/s | **12.94** / 9.59 / 14.38 / 1.50 GB/s | **2.71x** nhanh hơn |
| **Physical DRAM Bandwidth (Mean)** | 13.70 GB/s (tỷ lệ phys/log 0.391x) | 12.94 GB/s (tỷ lệ 1.000x) | Khai thác bão hòa DRAM |
| **Xung nhịp CPU hiệu dụng (`APERF/MPERF`)** | 1.732 GHz | 1.679 GHz | Ổn định nhiệt 60s |
| **RAPL DRAM Energy / Power** | 173.89 J (2.87 W avg) | 28.95 J (2.84 W avg) | — |
| **RAPL Core PP0 Energy / Power** | 416.61 J (6.87 W avg) | 62.45 J (6.14 W avg) | — |
| **RAPL Package Energy / Power** | 690.01 J (11.39 W avg) | 107.40 J (10.55 W avg) | — |
| **Hiệu suất Năng lượng (`Logical GB / Pkg J`)** | **3.079 GB/J** | **1.225 GB/J** | **2.51x** tiết kiệm năng lượng |
| **Wall-Cycles / Tuple** | **0.1977** | **0.5197** | **2.63x** ít chu kỳ hơn |
| **Page Faults (trong suốt cửa sổ)** | 149,835 | 9,256 | Không có disk swap |

### 1.2. Mở Rộng Quy Mô Dữ Liệu (`128 MiB -> 512 MiB -> 1 GiB -> 2 GiB -> 4 GiB` Logical)

Để bảo vệ giới hạn RAM trống của máy chủ (`~1.6–1.8 GiB` vật lý khả dụng), `Raw Vec<u32>` chỉ chạy tối đa ở `512 MiB`; ở mức `4 GiB` logical, `SplitPlanePfor` chạy theo cửa sổ streaming `512 MiB` (`200.0 MiB` vật lý đỉnh) và `VirtualRamPool` nén BDI + CoW cư trú hoàn toàn trong `47.7 MiB`.

| Quy mô Logical | Engine | Ingest (GB/s) | Scan / Read | Physical RAM (MiB) | `PageFaultDelta` |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **128 MiB** | `Raw Vec<u32> 8T` | 0.61 | 12.94 GB/s | 128.0 | 32,873 |
| **128 MiB** | `SplitPlanePfor 8T` | 0.55 | 25.67 GB/s | 50.0 | 12,886 |
| **128 MiB** | `VirtualRamPool (BDI)` | 1.73 | 33.07 Mops/s | 1.5 | 638 |
| **512 MiB** | `Raw Vec<u32> 8T` | 1.21 | 16.33 GB/s | 512.0 | 131,369 |
| **512 MiB** | `SplitPlanePfor 8T` | 0.96 | 53.75 GB/s | 200.0 | 39,119 |
| **512 MiB** | `VirtualRamPool (BDI)` | 2.68 | 29.01 Mops/s | 6.0 | 2,802 |
| **1 GiB** | `SplitPlanePfor 8T` | 0.93 | 54.44 GB/s | 400.0 | 74,066 |
| **1 GiB** | `VirtualRamPool (BDI)` | 2.10 | 30.03 Mops/s | 11.9 | 5,591 |
| **2 GiB** | `SplitPlanePfor 8T` | 1.06 | **70.79 GB/s** | 800.0 | 144,065 |
| **2 GiB** | `VirtualRamPool (BDI)` | 3.18 | 27.99 Mops/s | 23.9 | 11,178 |
| **4 GiB** | `SplitPlanePfor (Stream)` | 1.20 | **61.05 GB/s** | 200.0 | 296,043 |
| **4 GiB** | `VirtualRamPool (BDI)` | 3.57 | 32.08 Mops/s | **47.7** | 22,568 |

### 1.3. Truy Vết Con Trỏ Phụ Thuộc Ngoài L3 (`64 MiB` = `16,384` Trang)

Tất cả 4 cơ chế trên `VirtualRamPool`/`CompactBdiArena` (`26.12 MiB` vật lý = **2.45x** nén so với `64.00 MiB` Raw) đều cho **checksum bit-exact `0xDBF883B3A3CBBFB1`**:

| Engine | P50 (ns) | P90 (ns) | P99 (ns) | P99.9 (ns) | Mean (ns) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Raw Vec<u64> (64 MiB)` | 112.5 | 128.1 | 309.4 | 519.5 | 120.3 |
| `Serial VirtualRamPool` | 226.6 | 314.1 | 691.6 | 2873.6 | 266.6 |
| `Serial CompactBdiArena` | 201.6 | 251.6 | 479.8 | 980.5 | 218.4 |
| `AMAC Prefetch (GROUP=8)` | **50.8** | **53.9** | 121.6 | 232.3 | **52.9** |
| `AMAC Prefetch (GROUP=16)` | **47.7** | 69.5 | **117.0** | **166.1** | 53.3 |

> **Kết quả:** `AMAC Prefetch (GROUP=16)` nhanh hơn **`2.36x`** ở P50 (`47.7 ns` so với `112.5 ns`) và **`3.13x`** ở P99.9 (`166.1 ns` so với `519.5 ns`) so với ngay cả `Raw Vec<u64>` dù dữ liệu đang nén 2.45x!

### 1.4. Tranh Chấp Đa Luồng 64-Shard Copy-on-Write (`ConcurrentRamPool`)

| Tải công việc | 1T (Mops/s) | 4T (Mops/s) | 8T (Mops/s) | Write P50 (1T / 8T ns) | Write P99 (1T / 8T ns) | CoW Detaches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `95% Read / 5% Write` | 7.19 | 14.53 | **16.47** | 1448.3 / 2379.5 | 2232.2 / 6430.1 | 0 |
| `50% Read / 50% Write` | 1.14 | 3.13 | **3.24** | 1351.7 / 2378.4 | 3271.7 / 7655.6 | 0 |
| `100% CoW Detach` | 0.52 | **1.07** | 0.80 | 1431.1 / 2456.1 | 3583.4 / 57653.4 | 4,032 |

### 1.5. Đối Đầu SSD Vật Lý (`C:` & `D:`, `16 MiB` Flush An Toàn, Tự Dọn Dẹp) + `QlcNandSimulator`

| Ổ đĩa vật lý | `4,096 x 4 KB` Random `sync_all()` | `FlashStream 8 x 2 MB` Superblock `sync_all()` | Tăng tốc | `DiskWriteOps` (4KB vs 2MB) |
| :--- | :---: | :---: | :---: | :---: |
| **Drive `C:` (SSD SATA)** | 7.26 s (2.20 MB/s) | **0.12 s (138.83 MB/s)** | **63.0x** | 8,297 ops (53.88 MiB) vs **38 ops (16.23 MiB)** |
| **Drive `D:` (USB/Ngoài)** | 7.56 s (2.12 MB/s) | **0.37 s (43.16 MB/s)** | **20.4x** | 8,715 ops (49.96 MiB) vs **23 ops (16.04 MiB)** |

- **Kiểm chứng `QlcNandSimulator`:** Baseline `WAF = 1.605` (`210` lần xóa khối) so với FDP + WOM-v **`WAF = 1.000`** (`0` lần xóa khối, `1,980` lần ghi đè tại chỗ WOM-v).

### 1.6. Kiểm Toán Commit / Page Fault / I/O Trên Windows 11 (`32 MiB VirtualRamPool`)

- **Pre-Trim:** `WS = 16.43 MiB` | `Commit = 10.28 MiB` | `PF = 1,373,579`
- **Post-Trim (`trim_current_process_working_set`):** `WS = 0.08 MiB` (thu hồi `17.23 MB -> 69.6 KB`) | `Commit = 10.28 MiB` | `IOWrite_Delta = 0 B`
- **Re-Accessed (kiểm chứng bit-exact 100%):** `WS = 2.06 MiB` | `PF_Delta = 508` | `IOWrite_Delta = 0 B` (không ghi xuống đĩa!).

---

## 2. Suite 2: `duel-competitors` — Đấu Trường `256 MiB` Logical (`42.6x` L3, 1T & 8T + RAPL)

### 2.1. Phân phối A: Uniform 8-bit `[0..255]` (`sum_u64` & `count_ge(230)`)

| Đối thủ | RAM Vật lý (Tỷ lệ) | 1T (GB/s, Pkg J) | 8T (GB/s, Pkg J) |
| :--- | :---: | :---: | :---: |
| `NativeU8Column` | **64.0 MiB (4.00x)** | 54.58 GB/s (0.685 J) | 60.84 GB/s (0.592 J) |
| `NativeU16Column` | 128.0 MiB (2.00x) | 24.57 GB/s (0.979 J) | 31.91 GB/s (1.072 J) |
| `NativeU32Column` | 256.0 MiB (1.00x) | 12.51 GB/s (2.109 J) | 18.56 GB/s (1.874 J) |
| `HyperRAM v1 (SimdForArray)` | 67.2 MiB (3.81x) | 47.90 GB/s (**0.471 J**) | 58.60 GB/s (0.629 J) |
| `FastLanes-1024` | 65.2 MiB (3.92x) | 51.70 GB/s (0.794 J) | 65.83 GB/s (0.689 J) |
| `BitWeaving-V (BsiColumn)` | 68.0 MiB (3.76x) | 28.80 GB/s (1.170 J) | 53.51 GB/s (0.783 J) |
| `VortexCascade` | 65.0 MiB (3.94x) | 43.05 GB/s (0.829 J) | 55.86 GB/s (0.879 J) |
| **`HyperRAM v2 SplitPlanePfor`** | 100.0 MiB (2.56x) | 52.21 GB/s (0.498 J) | **68.05 GB/s (0.542 J)** |
| **`HyperRAM v2 JIT (BitPack8)`** | **64.0 MiB (4.00x)** | **54.59 GB/s** (0.676 J) | **67.93 GB/s** (0.584 J) |

- **Điểm thua trung thực (Dist A Selective Filter `x >= 230`):** `NativeU8 count_ge(230)` đạt **56.08 GB/s (1T) / 71.54 GB/s (8T)**, thắng `W^X JitFusedExprU8` (`42.39 GB/s 1T / 56.74 GB/s 8T`) vì `JitFusedExprU8` kiểm tra đầy đủ 3 vị từ (`>= lo`, `<= hi`, `& mask == pat`) mỗi vòng lặp thay vì 1 phép so sánh đơn.

### 2.2. Phân phối B: 12-bit Offset `[100_000..104_095]` (`sum_u64`)

| Đối thủ | RAM Vật lý (Tỷ lệ) | 1T (GB/s, Pkg J) | 8T (GB/s, Pkg J) |
| :--- | :---: | :---: | :---: |
| `NativeU8Column` | N/A | Tràn 8-bit | Tràn 8-bit |
| `NativeU16Column (+base)` | 128.0 MiB (2.00x) | 26.12 GB/s (1.685 J) | 36.07 GB/s (1.056 J) |
| `NativeU32Column` | 256.0 MiB (1.00x) | 13.09 GB/s (2.198 J) | 19.26 GB/s (2.236 J) |
| `HyperRAM v1 (SimdForArray)` | 99.2 MiB (2.58x) | 29.47 GB/s (1.268 J) | **46.19 GB/s (0.676 J)** |
| `FastLanes-1024` | 97.2 MiB (2.63x) | 27.89 GB/s (1.175 J) | 43.52 GB/s (1.140 J) |
| `BitWeaving-V (BsiColumn)` | 100.0 MiB (2.56x) | 20.77 GB/s (1.299 J) | 38.96 GB/s (1.262 J) |
| `VortexCascade` | 97.0 MiB (2.64x) | 22.72 GB/s (1.542 J) | 41.90 GB/s (0.761 J) |
| **`HyperRAM v2 SplitPlanePfor`** | 100.0 MiB (2.56x) | **32.93 GB/s (0.827 J)** | 39.30 GB/s (1.032 J) |
| **`HyperRAM v2 W^X JIT (8+4)`** | **96.0 MiB (2.67x)** | **31.77 GB/s** (0.830 J) | **44.91 GB/s** (0.784 J) |

### 2.3. Phân phối C: Skewed + 0.5% 32-bit Outliers (`sum_u64`)

| Đối thủ | RAM Vật lý (Tỷ lệ) | 1T (GB/s, Pkg J) | 8T (GB/s, Pkg J) |
| :--- | :---: | :---: | :---: |
| `NativeU8 / NativeU16` | N/A | Tràn 8/16-bit | Tràn 8/16-bit |
| `NativeU32Column` | 256.0 MiB (1.00x) | 12.68 GB/s (2.916 J) | 16.23 GB/s (2.433 J) |
| `HyperRAM v1 (SimdForArray)` | 202.8 MiB (1.26x) | 6.97 GB/s (4.325 J) | 17.26 GB/s (2.420 J) |
| **`FastLanes-1024 (PFOR)`** | **67.2 MiB (3.81x)** | **44.81 GB/s (0.979 J)** | **64.49 GB/s (0.371 J)** |
| `BitWeaving-V (BsiColumn)` | 203.5 MiB (1.26x) | 9.55 GB/s (3.240 J) | 22.52 GB/s (1.972 J) |
| **`VortexCascade`** | **66.9 MiB (3.83x)** | **43.41 GB/s (0.801 J)** | **53.95 GB/s (0.643 J)** |
| `HyperRAM v2 SplitPlanePfor` | 101.6 MiB (2.52x) | 33.09 GB/s (1.010 J) | 45.59 GB/s (1.045 J) |

> **Điểm thua trung thực:** Trên phân phối lệch với 0.5% ngoại lệ 32-bit, **`FastLanes-1024 (PFOR)`** và **`VortexCascade`** thắng cả về tỷ lệ nén (`3.81x–3.83x` vì dùng 8-bit base + patch thay vì 8+4 cố định `2.52x`) lẫn tốc độ (`64.49 GB/s` 8T và `0.371 J` so với `45.59 GB/s` và `1.045 J` của `SplitPlanePfor`). Trong khi đó, `HyperRAM v1` và `BsiColumn` tụt xuống `~1.26x` vì không có cơ chế tách ngoại lệ thưa.

### 2.4. Phân phối D: Lọc Chọn Lọc `x >= T` (1%, 10%, 50%) + Fused Filter-Sum

| Độ chọn lọc | Đối thủ tiêu biểu | 1T (GB/s, Pkg J) | 8T (GB/s, Pkg J) |
| :--- | :--- | :---: | :---: |
| **1% (`>= 104055`)** | `NativeU16` / `NativeU32` | 25.59 / 12.19 GB/s | 36.25 / 17.79 GB/s |
| **1%** | **`FastLanes-1024 count_ge`** | **25.96 GB/s (1.116 J)** | **46.85 GB/s (0.801 J)** |
| **1%** | `BitWeaving-V Bsi count_ge` | 21.55 GB/s (1.269 J) | 43.14 GB/s (1.139 J) |
| **1%** | `W^X JIT Fused Filter-Count / Sum` | 16.92 / 16.32 GB/s | 37.93 / 36.81 GB/s |
| **10% (`>= 103686`)** | `FastLanes-1024 count_ge` | 20.97 GB/s (1.727 J) | 41.24 GB/s (0.712 J) |
| **10%** | **`W^X JIT Fused Filter-Count / Sum`** | **22.67 / 23.43 GB/s** | **43.86 / 40.11 GB/s (0.645 J)** |
| **50% (`>= 102048`)** | `FastLanes-1024 count_ge` | 20.50 GB/s (1.360 J) | 41.01 GB/s (0.599 J) |
| **50%** | **`W^X JIT Fused Filter-Count / Sum`** | **30.24 / 29.30 GB/s (0.721 J)** | **44.81 / 42.32 GB/s (0.602 J)** |

> **Nhận xét trung thực:** Ở mức chọn lọc rất thấp (1%), `FastLanes-1024` (`46.85 GB/s` 8T) và `BitWeaving-V` (`43.14 GB/s` 8T) nhanh hơn `SplitPlane` JIT (`37.93 GB/s`) do `SplitPlane` vẫn phải quét toàn bộ mặt phẳng `high_nibbles` và gọi nhánh biên 256-phần tử; nhưng từ mức **10%–50%** trở lên và đặc biệt khi cần **Fused Filter-Sum**, `W^X JIT` vươn lên dẫn đầu (`30.24 GB/s` 1T, `44.81 GB/s` 8T).

---

## 3. Suite 3: `adaptive-sim` — Mô Phỏng Chi Phí & Ski-Rental 2-Cạnh Tranh

Hiệu chỉnh phần cứng thực tế (`3.40 ms`): `DRAM_BW = 12.18 GB/s`, `L3_BW = 55.19 GB/s`, `Unpack = 0.246 ns/elem`, `Homomorphic = 0.028 ns/elem`.

| Giai đoạn (180 Epochs) | `Static-Raw` (ms) | `Static-Comp` (ms) | `Naive-Greedy` (ms, Mig) | `Ski-Rental` (ms, Mig) |
| :--- | :---: | :---: | :---: | :---: |
| **1. Write-Burst (40)** | 5.388 | 986.924 | 5.388 (0) | 5.388 (0) |
| **2. Point-Lookup (40)** | 9.197 | 28.535 | 9.184 (1) | 9.197 (0) |
| **3. Selective-Analytics (40)** | 17.704 | 5.186 | 4.586 (1) | 5.001 (2) |
| **4. Adversarial Ping-Pong (40)** | 0.539 | 16.045 | 18.149 (**40**) | **1.310 (1)** |
| **5. High-RAM-Pressure Spill (20)** | 2.931 | 13.128 | 1.935 (1) | 12.915 (20 / 10 evictions) |
| **TỔNG CỘNG** | **35.759** | **1049.817** | **39.242 (43 mig)** | **37.084 (23 mig)** |

> Trong pha 4 (**Adversarial Ping-Pong**), `Naive-Greedy` bị dao động chuyển đổi liên tục **40 lần** (`18.149 ms`), trong khi `AdaptiveBlockController` chỉ chuyển **1 lần** (`1.310 ms`, nhanh hơn **13.85x**). Ở pha 5 (`ram_pressure_ratio = 0.94 > 0.90`), cơ chế xả khẩn cấp kích hoạt `10` lần tràn sang `FlashStreamCold`.

---

## 4. Suite 4: `apps` — Hai Ứng Dụng Thực Tế với RAPL Energy

### 4.1. App A (`HyperColumnDB` — `50,000,000` Sự Kiện, `953.7 MiB` Logical, 8T AVX2)

- **Dung lượng vật lý:** Raw Columnar = `953.7 MiB` $\to$ `HyperColumnDB` = **`318.9 MiB`** (**nén `2.99x`**).

| Truy vấn | Engine | Độ trễ (ms/q) | Logical GB/s | Pkg Energy (mJ/q) | DRAM Energy (mJ/q) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Q1: Full Time-Series Agg (2 cols)** | `Raw Columnar` | 24.82 | 16.12 | 329.60 | 72.25 |
| **Q1: Full Time-Series Agg (2 cols)** | **`HyperColumnDB`** | **12.23 (2.03x)** | **32.71** | **137.62 (2.39x)** | **35.06 (2.06x)** |
| **Q2: 0.5% SLA Breach (`>=9950 us`)** | `Raw Columnar` | 18.43 | 10.85 | 251.14 | 44.24 |
| **Q2: 0.5% SLA Breach (`>=9950 us`)** | **`HyperCol JIT`** | **4.65 (3.96x)** | **43.02** | **47.56 (5.28x)** | **13.10 (3.38x)** |
| **Q3: Windowed Device Rollup (10%)** | `Raw Columnar` | 24.91 | 16.06 | 311.81 | 71.41 |
| **Q3: Windowed Device Rollup (10%)** | **`HyperColumnDB`** | **11.98 (2.08x)** | **33.39** | **109.98 (2.84x)** | **34.16 (2.09x)** |

### 4.2. App B (`HyperVectorKV` — `131,072 x 512-dim` Vectors = `256 MiB` FP32 Eq., Top-10 Search)

| Vector Store | Phys RAM (MiB) | `Recall@10` | Latency (ms/q) | Eff BW (GB/s) | Pkg (mJ/q) | DRAM (mJ/q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP32 AVX2 Baseline` | 256.00 (1.0x) | 1.000 | 29.72 | 9.03 | 297.12 | 68.21 |
| `INT8 AVX2 Baseline` | 64.50 (4.0x) | 0.963 | 9.20 | 29.17 | 87.86 | 16.69 |
| `HyperRAM v2 4-bit Plane` | **33.00 (7.8x)** | 0.688 | **5.24** | **51.26** | **54.46** | **9.56** |
| `HyperRAM v2 8+4-bit Full` | 97.00 (2.6x) | **1.000** | 14.70 | 18.26 | 210.22 | 30.90 |
| **`HyperRAM v2 8+4 Pruned128`** | **97.00 (2.6x)** | **1.000** | **8.23 (3.61x)** | **32.62** | **115.76 (2.57x)** | **16.94 (4.03x)** |

> **`HyperRAM v2 8+4 Pruned128`** đạt **Recall@10 = 1.000** tuyệt đối (vượt `INT8` `0.963`), nhanh hơn **`FP32` `3.61x`**, tiết kiệm **`2.64x`** RAM, và giảm **`4.03x`** năng lượng DRAM!
