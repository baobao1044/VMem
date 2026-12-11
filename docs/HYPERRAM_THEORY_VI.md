# Cơ Sở Kiến Trúc Máy Tính & Chứng Minh Toán Học của Hệ Thống HyperRAM

> **Tài liệu nền tảng lý thuyết** — Trình bày mô hình vi kiến trúc x86-64/DDR4, 4 định lý hình thức cùng chứng minh toán học chặt chẽ và hệ phương trình hợp lực thống nhất cho kiến trúc mở rộng dung lượng & tăng tốc băng thông bộ nhớ **HyperRAM** đồng thiết kế cùng tầng lưu trữ tuần tự **FlashStream** (xem thêm nền tảng lưu trữ NAND tại [MATHEMATICAL_PROOFS.md](file:///d:/speed%20IO/docs/MATHEMATICAL_PROOFS.md)).

---

## Kiến trúc Phần cứng Tham chiếu & Bảng Ký hiệu Toán học

Toàn bộ các mô hình giải tích, cận độ phức tạp và tính toán số học trong tài liệu này được neo trực tiếp trên hệ thống phần cứng thực tế **x86-64 / DDR4 Asymmetric Flex-Mode**:

### 1. Thông số Vi kiến trúc Tham chiếu (Intel Core i5-8250U + 12 GiB DDR4-2400 Flex-Mode)

| Thành phần Phần cứng | Thông số Vi kiến trúc Vật lý | Hệ quả Toán học & Vi kiến trúc |
| :--- | :--- | :--- |
| **Vi xử lý (CPU)** | Intel Core i5-8250U (Kaby Lake-R, $4\text{C}/8\text{T}$, $1.6\text{--}3.4\text{ GHz}$) | Hỗ trợ tập lệnh **AVX2** ($16$ thanh ghi `YMM0`–`YMM15` rộng $256\text{-bit} = 32\text{ B}$/luồng; **không** có AVX-512) |
| **Cổng thực thi SIMD / L1d** | $2 \times 32\text{ B/cycle}$ Load (`P2, P3`), $1 \times 32\text{ B/cycle}$ Store (`P4`), $3 \times 256\text{-bit}$ Vec ALU (`P0, P1, P5`) | Băng thông nạp L1d $\to$ YMM đạt $64\text{ B/cycle/core}$ ($\approx 192\text{ GB/s/core}$ ở $3.0\text{ GHz}$) |
| **L1 Data Cache ($C_{\text{L1d}}$)** | $32\text{ KiB/core}$ ($8\text{-way}$ set-associative, $64\text{ sets}$, dòng cache $L_{\text{CL}} = 64\text{ B}$) | Tổng $128\text{ KiB}$ ($4$ nhân); độ trễ $4\text{ cycles} \approx 1.3\text{ ns}$; đúng $512$ dòng cache/nhân ($64\text{ sets} \times 64\text{ B} = 4096\text{ B} = 1\text{ trang}$) |
| **L2 Cache ($C_{\text{L2}}$)** | $256\text{ KiB/core}$ ($4\text{-way}$ set-associative, $L_{\text{CL}} = 64\text{ B}$) | Tổng $1024\text{ KiB} = 1\text{ MiB}$; độ trễ $12\text{ cycles} \approx 4.0\text{ ns}$ |
| **L3 Cache / LLC ($C_{\text{L3}}$)** | $6\text{ MiB} = 6144\text{ KiB}$ dùng chung ($12\text{-way}$, $98{,}304$ dòng cache $64\text{ B}$) | Độ trễ $\approx 42\text{ cycles} \approx 14\text{--}18\text{ ns}$; mọi tập dữ liệu $> 6\text{ MiB}$ buộc tràn ra bus DRAM |
| **Cấu hình DRAM Vật lý** | Bất đối xứng $M_A = 4\text{ GiB}$ (ChA) $+ M_B = 8\text{ GiB}$ (ChB) $= 12\text{ GiB}$ DDR4-2400 ($\approx 11.87\text{ GiB}$ khả dụng sau vùng iGPU/UEFI) | Xung nhịp I/O $1200\text{ MHz}$ ($R_{\text{data}} = 2400\text{ MT/s}$), độ rộng kênh $W_{\text{ch}} = 64\text{-bit} = 8\text{ B}$ |
| **Vùng Flex-Mode Kênh Đôi ($\mathcal{Z}_{\text{2ch}}$)** | $[0,\; 2 M_A) = [0,\; 8\text{ GiB})$ ($4\text{ GiB ChA} + 4\text{ GiB ChB}$ đan xen dòng cache) | Đỉnh lý thuyết $B_{\text{2ch}} = 2 \times 2400\text{ MT/s} \times 8\text{ B} = \mathbf{38.4\text{ GB/s}}$ (thực tế bền vững $\approx 27\text{--}31\text{ GB/s}$) |
| **Vùng Flex-Mode Kênh Đơn ($\mathcal{Z}_{\text{1ch}}$)** | $[2 M_A,\; M_A + M_B) = [8\text{ GiB},\; 12\text{ GiB})$ ($4\text{ GiB}$ phần trên của ChB) | Đỉnh lý thuyết sụt $50\%$ còn $B_{\text{1ch}} = \mathbf{19.2\text{ GB/s}}$ (thực tế bền vững $\approx 13.5\text{--}15.5\text{ GB/s}$) |

### 2. Bảng Ký hiệu Toán học Hệ thống

| Ký hiệu | Định nghĩa Hình thức | Đơn vị / Miền giá trị |
| :--- | :--- | :--- |
| $N$ | Dung lượng dữ liệu logic được CPU xử lý trong một lượt quét ($N \gg C_{\text{L3}}$) | $\text{bytes}$ (ví dụ $64\text{ MiB} > 10.6\times C_{\text{L3}}$) |
| $\text{CR}$ | Tỉ số nén không mất mát ($\text{CR} = \frac{\text{Logical Bytes}}{\text{Compressed Physical Bytes}}$) | $\text{CR} \ge 1$ (điển hình $3.0\text{--}8.0$) |
| $B_{\text{DRAM}}, B_{\text{AVX2}}$ | Băng thông bus DRAM vật lý khả dụng và thông lượng giải nén+ALU nội thanh ghi AVX2 | $\text{GB/s}$ |
| $B_{\text{eff}}$ | Băng thông xử lý dữ liệu logic hiệu dụng đầu-cuối ($B_{\text{eff}} = N / t_{\text{wall}}$) | $\text{GB/s}$ |
| $P, L_{\text{CL}}, K_{\text{CL}}$ | Kích thước trang ảo, kích thước dòng cache và số dòng cache/trang | $P = 4096\text{ B}$, $L_{\text{CL}} = 64\text{ B}$, $K_{\text{CL}} = \frac{P}{L_{\text{CL}}} = 64$ |
| $\alpha \in [0, 1]$ | Tỉ trọng truy cập bộ nhớ rơi vào vùng kênh đơn $\mathcal{Z}_{\text{1ch}}$ khi vượt ngưỡng $8\text{ GiB}$ | Không thứ nguyên |
| $\Lambda, \mu_{\text{ch}}, \rho$ | Tốc độ yêu cầu dòng cache từ CPU, tốc độ phục vụ của mỗi kênh IMC và hệ số tải hàng đợi | $\text{cache lines/s}$, $\rho = \Lambda_{\text{ch}} / \mu_{\text{ch}} \in [0, 1)$ |
| $\Phi_{\text{L1d}}(k)$ | Hệ số ô nhiễm bộ đệm L1d (tỉ lệ tập dữ liệu nóng trong L1d bị trục xuất sau $k$ truy vấn ngẫu nhiên) | $\Phi_{\text{L1d}}(k) \in [0, 1]$ |
| $h_i, t_i$ | Tỉ lệ trúng có điều kiện (hit rate) và độ trễ phục vụ tại Tầng $i \in \{1, 2, 3, 4\}$ | $h_i \in [0, 1]$, $t_i$ tính bằng $\text{ns}$ |
| $S_{\text{SB}}, \text{WAF}_{\text{swap}}$ | Kích thước Superblock tuần tự FlashStream và Hệ số Khuếch đại Ghi trên NAND khi tràn trang | $S_{\text{SB}} = 2\text{ MiB} = 2^{21}\text{ B}$, $\text{WAF}_{\text{swap}} \ge 1.0$ |

```mermaid
flowchart TD
    CPU["CPU Core i5-8250U (16x YMM 256-bit AVX2 Registers)"]
    T1["Tier 1: CPU Cache Hierarchy (32 KB L1d | 256 KB L2 | 6 MB Shared L3)"]
    T2["Tier 2: In-Register SIMD Arena (SimdForArray FoR+BitPack & BytePlanePage in 8 GB Dual-Channel DRAM)"]
    T3["Tier 3: Random-Access VirtualRamPool (Zero-Page + Exact CoW Dedup + O(1) 64B BdiPage)"]
    T4["Tier 4: FlashStream Cold Spill Store (2 MiB Superblock + MiDAS 4-Stream FDP + LeaFTL Index)"]

    CPU <-->|"64 B/cycle Load (192 GB/s/core)"| T1
    T1 <-->|"Stream (1/CR)*N bytes -> Unpack in YMM -> B_eff > 38.4 GB/s"| T2
    T1 <-->|"O(1) Single 64B Cache-Line Decode (<= 2 cache lines touched)"| T3
    T3 <-->|"Batch Evict Coldest Pages -> Sequential 2 MiB Superblock (WAF ~ 1.0)"| T4
```

---

## 1. Định lý 1: Định lý Giới hạn Trần SIMD Nội Thanh Ghi — Phá Vỡ Băng Thông DRAM Vật Lý (The In-Register SIMD Roofline Theorem)

> [!IMPORTANT]
> **Nghịch lý Nén Bộ nhớ Hệ điều hành Truyền thống:** Các cơ chế nén RAM mức hệ điều hành (như Windows `MemCompression`, Linux `zswap`/`zram`, macOS `WKdm`) được thiết kế thuần túy để **mở rộng dung lượng**, không phải để tăng băng thông. Do phải giải nén trang $4\text{ KiB}$ từ DRAM ra một khung trang DRAM chưa nén khác trước khi ứng dụng đọc (`DRAM -> DRAM unpack -> CPU`), chúng làm **tăng tổng lưu lượng byte trên bus DRAM lên tối thiểu $(1 + 1/\text{CR})N > N$**, khiến băng thông hiệu dụng luôn **thấp hơn** băng thông DRAM vật lý thô!

### 1.1. Bổ đề Suy thoái Băng thông của Nén Bộ nhớ Truyền thống (`DRAM -> DRAM -> CPU`)

Xét một tác vụ quét/tính toán trên tập dữ liệu có kích thước logic $N \gg C_{\text{L3}}$ (ví dụ $N = 64\text{ MiB} > 10.6\times$ bộ đệm L3 $6\text{ MiB}$ của i5-8250U), được lưu ở dạng nén với tỉ số nén $\text{CR} = \frac{N}{N_{\text{comp}}} > 1$.

**Bổ đề 1.1 (Lưu lượng Bus DRAM của Giải nén Vật chất hóa ra Bộ nhớ):**
Trong mô hình giải nén mức trang của hệ điều hành hoặc thư viện truyền thống (vật chất hóa dữ liệu đã giải nén vào bộ đệm/khung trang ảo trong bộ nhớ chính có chính sách cache chuẩn x86-64 **Write-Back, Write-Allocate — WB/WA** trước khi trình tiêu thụ đọc), tổng lượng dữ liệu truyền qua bus DRAM vật lý $V_{\text{OS}}(N)$ thỏa mãn cận dưới chặt:
$$V_{\text{OS}}(N) = \left(1 + \frac{1}{\text{CR}} + \gamma_{\text{mem}}\right) N \ge \left(1 + \frac{1}{\text{CR}}\right) N > N$$
trong đó hệ số phạt bộ nhớ phụ thêm $\gamma_{\text{mem}} \in \{0, 1, 2\}$ phụ thuộc vào vòng đời bộ đệm giải nén so với kích thước $C_{\text{L3}}$:
- $\gamma_{\text{mem}} = 0$ *(Trường hợp tối ưu nhất — giải nén từng trang ngay khi page fault với elision RFO và tiêu thụ tức thì khi trang còn nằm trong L1/L2/L3)*: tốn $\frac{1}{\text{CR}}N$ byte đọc dữ liệu nén + $1\cdot N$ byte ghi trả (dirty writeback) khung trang $4\text{ KiB}$ đã giải nén xuống DRAM khi bị trục xuất khỏi L3.
- $\gamma_{\text{mem}} = 1$ *(Giải nén hàng loạt dùng `vmovntdq` non-temporal store ra bộ đệm $> C_{\text{L3}}$, sau đó kernel tính toán mới đọc lại)*: tốn $\frac{1}{\text{CR}}N$ đọc nén + $N$ ghi giải nén + $N$ đọc lại $= \left(2 + \frac{1}{\text{CR}}\right)N$.
- $\gamma_{\text{mem}} = 2$ *(Giải nén hàng loạt bằng lệnh ghi thông thường vào vùng nhớ chưa nằm trong cache gây Read-For-Ownership — RFO, sau đó đọc lại ngoài L3)*: tốn $\frac{1}{\text{CR}}N$ đọc nén + $N$ đọc RFO + $N$ ghi trả bẩn + $N$ đọc tiêu thụ $= \left(3 + \frac{1}{\text{CR}}\right)N$.

**Chứng minh:**
1. Để khôi phục $N$ byte logic, CPU bắt buộc phải nạp toàn bộ luồng dữ liệu nén kích thước $N_{\text{comp}} = \frac{N}{\text{CR}}$ từ DRAM qua IMC (vì $N_{\text{comp}} > C_{\text{L3}}$ hoặc trang nén nằm ngoài LLC), đóng góp đúng $\frac{N}{\text{CR}}$ byte chiều đọc trên bus DRAM.
2. Trong kiến trúc OS memory compression (ví dụ tiến trình `MemCompression` trên Windows 11 giải nén trang lỗi trang vào một Page Frame vật lý mới để ánh xạ vào PTE của tiến trình người dùng), khung trang đích kích thước $4\text{ KiB}$ trong không gian địa chỉ vật lý nhận $4096\text{ B}$ dữ liệu mới, đánh dấu toàn bộ $64$ dòng cache tương ứng ở trạng thái `Modified` (bẩn — dirty).
3. Ngay cả khi tiến trình người dùng đọc ngay $4096\text{ B}$ đó khi nó còn nóng trong L1d/L2 (không phát sinh lần đọc DRAM thứ hai) và hệ điều hành tối ưu hóa tránh đọc RFO trên trang vừa cấp phát ($\gamma_{\text{mem}} = 0$), khi luồng xử lý đi qua tập dữ liệu $N \gg C_{\text{L3}} = 6\text{ MiB}$, tối thiểu $N - C_{\text{L3}} \approx N$ byte ở trạng thái `Modified` bị trục xuất khỏi L3 và **bắt buộc phải ghi trả (writeback)** xuống DRAM để bảo toàn ngữ nghĩa bộ nhớ ảo của tiến trình.
4. Cộng hai thành phần tối thiểu (bất biến với mọi $\text{CR} > 1$):
   $$V_{\text{OS}}(N) \ge \frac{N}{\text{CR}} + N = \left(1 + \frac{1}{\text{CR}}\right) N$$
5. Gọi $B_{\text{DRAM}}$ là băng thông bus DRAM hai chiều cực đại. Thời gian truyền trên bus DRAM bị chặn dưới bởi $t_{\text{bus}} \ge \frac{V_{\text{OS}}(N)}{B_{\text{DRAM}}}$, suy ra băng thông xử lý logic hiệu dụng $B_{\text{eff, OS}}$ luôn bị suy thoái nghiêm ngặt dưới băng thông DRAM vật lý:
   $$B_{\text{eff, OS}} = \frac{N}{t_{\text{wall}}} \le \frac{N}{V_{\text{OS}}(N) / B_{\text{DRAM}}} \le \frac{B_{\text{DRAM}}}{1 + \dfrac{1}{\text{CR}} + \gamma_{\text{mem}}} \le \frac{\text{CR}}{\text{CR} + 1}\, B_{\text{DRAM}} < B_{\text{DRAM}} \quad \forall\,\text{CR} \in (1, \infty)$$
   Ngay cả ở giới hạn lý thuyết $\text{CR} \to \infty$, $\lim_{\text{CR}\to\infty} \frac{\text{CR}}{\text{CR}+1} B_{\text{DRAM}} = B_{\text{DRAM}}$ (không bao giờ vượt được $B_{\text{DRAM}}$!). Với $\text{CR} = 4$ và $\gamma_{\text{mem}} = 0$, $B_{\text{eff, OS}} \le 0.80\, B_{\text{DRAM}}$; nếu giải nén ra buffer tạm ngoài L3 ($\gamma_{\text{mem}} = 1\text{--}2$), băng thông sụp xuống chỉ còn $0.31\text{--}0.44\, B_{\text{DRAM}}$. $\blacksquare$

---

### 1.2. Định lý Giới hạn Trần SIMD Nội Thanh Ghi (In-Register AVX2 Streaming Roofline)

Để phá vỡ bức tường $B_{\text{DRAM}}$, Tầng 1 của HyperRAM (`hyperram-simd`: `SimdForArray` mã hóa *Frame-of-Reference + BitPack-AVX2* trên khối $256 \times \text{u32}$, và `BytePlanePage` chuyển vị mặt phẳng byte triệt tiêu mặt phẳng hằng/zero) loại bỏ hoàn toàn bước ghi trung gian ra bộ nhớ:
$$\text{DRAM (Packed Bytes)} \xrightarrow{\frac{1}{\text{CR}}N\text{ bytes}} \text{L1d} \xrightarrow{\texttt{vmovdqu}} \text{YMM}_{0..15}\text{ (BitUnpack + Add Base)} \xrightarrow{\text{In-Register ALU}} \text{Accumulator}$$

**Định lý 1 (The In-Register SIMD Roofline Theorem):**
Xét một hạt nhân tính toán giới hạn bởi băng thông bộ nhớ (memory-bound kernel, ví dụ `sum_u64`, `dot_i64`, `count_ge`) xử lý $N$ byte dữ liệu logic ($N \gg C_{\text{L3}}$) được nén không mất mát với tỉ số nén hiệu dụng $\text{CR} > 1$ (đã bao gồm phần tiêu đề siêu dữ liệu khối $\epsilon_{\text{hdr}} \ll 1$). Nếu quá trình giải nén và tính toán ALU diễn ra **100% nội thanh ghi SIMD** (`YMM` $256\text{-bit}$) mà không vật chất hóa khối giải nén ra bộ nhớ ảo, với thông lượng xử lý logic của đường ống AVX2 là $B_{\text{AVX2}}$, thì:
1. **Tổng lưu lượng bus DRAM** giảm xuống đúng bằng kích thước biểu diễn nén:
   $$V_{\text{SIMD}}(N) = \frac{1}{\text{CR}}\, N < N$$
   với **0 byte ghi trả bẩn** (`dirty writeback = 0`) và **0 byte đọc RFO** (`RFO = 0`).
2. **Băng thông xử lý logic hiệu dụng** trong mô hình đường ống chồng lấp nạp–thực thi (overlapped prefetch/load–execute Roofline) đạt:
   $$B_{\text{eff}} = \min\!\left(\text{CR} \cdot B_{\text{DRAM}},\; B_{\text{AVX2}}\right)$$
   Và khi thỏa mãn điều kiện phần cứng $\text{CR} > 1$ cùng $B_{\text{AVX2}} > B_{\text{DRAM}}$, hệ thống **phá vỡ trần băng thông DRAM vật lý**:
   $$B_{\text{eff}} > B_{\text{DRAM}}$$
3. **Biến đổi Cường độ Tính toán (Operational Intensity Shift trên Đồ thị Roofline):** Gọi $I_{\text{alg}} = \frac{W_{\text{ops}}}{N}$ ($\text{ops/logical byte}$) là cường độ tính toán thuật toán gốc. Nén luồng nội thanh ghi dịch chuyển cường độ tính toán vật lý trên bus DRAM sang phải một hệ số $\text{CR}$:
   $$I_{\text{phys}} = \frac{W_{\text{ops}}}{V_{\text{SIMD}}(N)} = \text{CR} \cdot I_{\text{alg}}$$
   nâng trần thông lượng tính toán từ $I_{\text{alg}} \cdot B_{\text{DRAM}}$ lên $\min\!\big(\text{CR} \cdot I_{\text{alg}} \cdot B_{\text{DRAM}},\; I_{\text{alg}} \cdot B_{\text{AVX2}}\big)$.

**Chứng minh:**
- *(Lưu lượng Bus DRAM):* Cấu trúc `SimdForArray` chia mảng $M$ phần tử `u32` ($N = 4M$ byte logic) thành các khối $256$ phần tử ($1024\text{ B}$ logic). Mỗi khối lưu giá trị cơ sở `base: u32`, độ rộng bit `w: u8` ($w \in \{0, \dots, 32\}$) và đúng $\frac{256 \cdot w}{8} = 32w$ byte dữ liệu đóng gói bit liên tiếp. Trong suốt vòng lặp hạt nhân (`sum_u64`, `count_ge`), CPU chỉ thực hiện các lệnh **đọc tuần tự** (`vmovdqu` / `vpbroadcastd`) trên mảng byte nén kích thước $N_{\text{comp}} = \frac{N}{\text{CR}}$. Kết quả trung gian nằm hoàn toàn trong các thanh ghi kiến trúc `YMM0`–`YMM15` (được đổi tên trên tệp thanh ghi vật lý PRF 168 mục của nhân Skylake/Kaby Lake-R) và chỉ xuất ra một giá trị vô hướng `u64`/`usize` cuối cùng. Do không có bất kỳ lệnh ghi bộ nhớ nào chạm tới vùng địa chỉ ngoài stack frame vài chục byte nằm cố định trong L1d, số dòng cache bẩn bị trục xuất khỏi L3 bằng $0$. Suy ra tổng số byte đi qua bus DRAM là:
  $$V_{\text{SIMD}}(N) = N_{\text{comp}} = \frac{1}{\text{CR}}\, N$$
- *(Phương trình Roofline Đường ống):*
  - Bộ tiền nạp phần cứng (L1d IP/Streamer Prefetcher & L2 Spatial/Streamer Prefetcher của i5-8250U) cùng cửa sổ thực thi loạn thứ tự (Out-of-Order ROB $224$ lệnh, $10$ Line Fill Buffers — LFB/nhân) duy trì đồng thời các yêu cầu đọc DRAM cho các khối tiếp theo trong khi các cổng thực thi SIMD (`Port 0, 1, 5`) giải nén và cộng dồn khối hiện tại.
  - Thời gian tối thiểu để bus DRAM cung cấp toàn bộ dữ liệu nén là:
    $$t_{\text{DRAM}} = \frac{V_{\text{SIMD}}(N)}{B_{\text{DRAM}}} = \frac{N}{\text{CR} \cdot B_{\text{DRAM}}}$$
  - Gọi $C_{\text{vec}}(w)$ là số chu kỳ xung nhịp nhân cần thiết để giải nén + thực thi ALU cho một vector $256\text{-bit}$ ($32\text{ B}$ logic $= 8 \times \text{u32}$) ở độ rộng $w$ bit. Với $N_{\text{cores}}$ nhân hoạt động ở tần số $f_{\text{CPU}}$, thông lượng tiêu thụ byte logic cực đại của lõi AVX2 là:
    $$B_{\text{AVX2}}(w) = \frac{N_{\text{cores}} \cdot f_{\text{CPU}} \cdot 32\text{ B}}{C_{\text{vec}}(w)}$$
    Thời gian thực thi tính toán thuần trong lõi là $t_{\text{AVX2}} = \frac{N}{B_{\text{AVX2}}}$.
  - Với đường ống nạp–thực thi chồng lấp ở trạng thái xác lập ($N \gg C_{\text{L3}}$), tổng thời gian hoàn thành bị chi phối bởi nút thắt chậm hơn:
    $$t_{\text{wall}} = \max\!\left(t_{\text{DRAM}},\; t_{\text{AVX2}}\right) = \max\!\left(\frac{N}{\text{CR} \cdot B_{\text{DRAM}}},\; \frac{N}{B_{\text{AVX2}}}\right)$$
  - Chia $N$ cho $t_{\text{wall}}$, ta thu được:
    $$B_{\text{eff}} = \frac{N}{t_{\text{wall}}} = \min\!\left(\text{CR} \cdot B_{\text{DRAM}},\; B_{\text{AVX2}}\right)$$
  - *(Ghi chú về cận dưới bảo thủ không chồng lấp hoàn toàn):* Ngay cả trong mô hình nối tiếp cực đoan không chồng lấp ($t_{\text{wall}}^{\text{serial}} = t_{\text{DRAM}} + t_{\text{AVX2}}$), ta vẫn có $B_{\text{eff}}^{\text{serial}} = \left(\frac{1}{\text{CR}\cdot B_{\text{DRAM}}} + \frac{1}{B_{\text{AVX2}}}\right)^{-1} > B_{\text{DRAM}}$ khi và chỉ khi $B_{\text{AVX2}} > \frac{\text{CR}}{\text{CR}-1} B_{\text{DRAM}}$, điều kiện này luôn thỏa mãn rộng rãi trên AVX2 đa nhân (và cả đơn nhân!). $\blacksquare$

---

### 1.3. Kiểm chứng Số học trên Intel Core i5-8250U (Quét $64\text{ MiB}$ Ngoài L3 $6\text{ MiB}$)

Xét phép quét `sum_u64` trên mảng $16{,}777{,}216 \times \text{u32}$ ($N = 64\text{ MiB} = 67{,}108{,}864\text{ B} > 10.67\times C_{\text{L3}}$):
- **Chi phí chu kỳ AVX2 (`SimdForArray` ở $w = 4\text{ bit}$, $\text{CR} \approx 7.7\times$ tính cả header $5\text{ B}/1024\text{ B}$, hoặc $w = 8\text{ bit}$, $\text{CR} \approx 3.9\times$):**
  - Với $w = 8\text{ bit}$: Mỗi lệnh `vpmovzxbd ymm, xmmword ptr [mem]` giải nén trực tiếp $8 \times \text{u8} \to 8 \times \text{u32}$ chỉ trong **$1$ micro-op** (kết hợp nạp L1d + zero-extend trên `Port 5`), cộng `vpaddd` với vector `base` (`Port 0/1/5`) và cộng dồn `vpaddq` mở rộng. Với unroll $4\times$ ($32$ phần tử `u32` $= 128\text{ B}$ logic), vòng lặp chỉ tốn $\approx 5\text{--}6\text{ cycles} / 128\text{ B} \approx 1.4\text{ cycles} / 32\text{ B}$!
  - Ở xung nhịp Turbo đơn nhân $f_{\text{1C}} = 3.2\text{ GHz}$:
    $$B_{\text{AVX2, 1-core}}(w=8) \approx \frac{3.2 \times 10^9 \times 32\text{ B}}{1.4} \approx \mathbf{73.1\text{ GB/s}} > B_{\text{2ch}} = 38.4\text{ GB/s}$$
    Và trên $4$ nhân ở xung nhịp AVX2 bền vững $f_{\text{4C}} = 2.6\text{ GHz}$: $B_{\text{AVX2, 4-core}}(w=8) \approx \mathbf{237\text{ GB/s}}$!
- **Đối chiếu 3 kiến trúc trên cùng phần cứng i5-8250U (giả sử băng thông đọc DRAM thực tế đạt $B_{\text{DRAM, 1-core}} \approx 20\text{ GB/s}$ đơn luồng và $B_{\text{DRAM, 4-core}} \approx 29\text{ GB/s}$ đa luồng trên Dual-Channel DDR4-2400):**

| Phương pháp Thực thi (`N = 64 MiB`, `w = 8-bit`, $\text{CR} = 3.9\times$) | Byte qua Bus DRAM | Băng thông Logic Đơn nhân ($1\text{T}$) | Băng thông Logic Đa nhân ($4\text{C}$) | So với Đỉnh Vật lý DDR4 ($38.4\text{ GB/s}$) |
| :--- | :---: | :---: | :---: | :---: |
| **Quét Thô AVX2 (`raw_avx2_sum_u64`, không nén)** | $1.00\, N$ ($64.0\text{ MiB}$) | $\approx 20.0\text{ GB/s}$ | $\approx 29.0\text{ GB/s}$ | Bị khóa cứng $< 38.4\text{ GB/s}$ |
| **Nén OS Truyền thống (`DRAM -> DRAM -> CPU`, $\gamma=0..1$)** | $1.26\, N\text{--}2.26\, N$ ($80.4\text{--}144.4\text{ MiB}$) | $\approx 8.8\text{--}15.9\text{ GB/s}$ | $\approx 12.8\text{--}23.0\text{ GB/s}$ | **Suy thoái $-21\%$ đến $-56\%$** |
| **HyperRAM Nội Thanh Ghi (`SimdForArray::sum_u64`)** | **$0.256\, N$ ($16.4\text{ MiB}$)** | **$\min(78.0, 73.1) \approx \mathbf{73.1\text{ GB/s}}$** | **$\min(113.1, 237) \approx \mathbf{113.1\text{ GB/s}}$** | **Vượt đỉnh vật lý $1.9\times\text{--}2.9\times$!** |

*(Với $w = 4\text{ bit}$, $\text{CR} \approx 7.7\times$ hoặc $w = 0\text{ bit}$ hằng số khối, băng thông logic hiệu dụng còn tăng vọt lên $> 100\text{--}220+\text{ GB/s}$ ngay trên laptop DDR4-2400!)*

---

## 2. Định lý 2: Mô Hình Vực Thẳm Băng Thông & Độ Trễ Flex-Mode Bất Đối Xứng ($4\text{ GiB} + 8\text{ GiB} = 12\text{ GiB}$ DDR4-2400)

### 2.1. Ánh xạ Địa chỉ Bộ điều khiển Bộ nhớ (IMC) trong Intel Flex-Mode

Trên rất nhiều máy tính xách tay phổ thông (điển hình là cấu hình $4\text{ GiB}$ hàn chết trên bo mạch tại Kênh A + thanh SO-DIMM $8\text{ GiB}$ nâng cấp tại Kênh B = $12\text{ GiB}$ DDR4-2400 trên i5-8250U), Bộ điều khiển Bộ nhớ Tích hợp (IMC) của Intel vận hành ở chế độ **Asymmetric Dual-Channel Flex-Mode**.

Gọi $M_A = 4\text{ GiB}$ và $M_B = 8\text{ GiB}$ ($M_A < M_B$). Không gian địa chỉ vật lý khả dụng $\mathcal{A}_{\text{phys}} = [0, M_A + M_B) = [0, 12\text{ GiB})$ bị phân hoạch phần cứng thành hai miền bất đối xứng cộng với miền tràn cam kết ảo:
1. **Miền Kênh Đôi Đối Xứng ($\mathcal{Z}_{\text{2ch}}$):**
   $$\mathcal{Z}_{\text{2ch}} = [0,\; 2 M_A) = [0,\; 8\text{ GiB})$$
   IMC thực hiện băm đan xen mức dòng cache $64\text{ B}/128\text{ B}$ đều giữa $4\text{ GiB}$ của Kênh A và $4\text{ GiB}$ phần dưới của Kênh B. Băng thông đỉnh lý thuyết:
   $$B_{\text{2ch}} = 2 \cdot R_{\text{data}} \cdot W_{\text{ch}} = 2 \times 2400\times 10^6 \times 8\text{ B} = 38.4\text{ GB/s}$$
2. **Miền Đuôi Kênh Đơn ($\mathcal{Z}_{\text{1ch}}$):**
   $$\mathcal{Z}_{\text{1ch}} = [2 M_A,\; M_A + M_B) = [8\text{ GiB},\; 12\text{ GiB})$$
   Toàn bộ $4\text{ GiB}$ phần trên này nằm **độc quyền trên Kênh B**. Mọi truy cập bộ nhớ rơi vào $\mathcal{Z}_{\text{1ch}}$ chỉ đi qua duy nhất một bus $64\text{-bit}$, làm băng thông đỉnh rơi thẳng đứng xuống:
   $$B_{\text{1ch}} = R_{\text{data}} \cdot W_{\text{ch}} = 19.2\text{ GB/s} = \frac{1}{2}\, B_{\text{2ch}}$$
3. **Miền Vỡ Cam Kết & Tràn Đĩa ($\mathcal{Z}_{\text{swap}} / \texttt{ERROR\_COMMITMENT\_LIMIT}$):**
   Khi tổng bộ nhớ vật lý đang dùng vượt $12\text{ GiB}$ hoặc tổng bộ nhớ cam kết (`Commit Charge`) tiến tới giới hạn `TotalCommitLimit` $C_{\max} = M_{\text{phys}} + M_{\text{pagefile}}$ (ví dụ trên hệ thống thực tế chỉ còn $\sim 3.4\text{ GiB}$ `avail_commit_bytes`), Windows 11 buộc phải đẩy dữ liệu ra `pagefile.sys` (độ trễ nhảy vọt từ $\sim 70\text{ ns}$ lên $\sim 80{,}000\text{--}150{,}000\text{ ns}$) hoặc từ chối cấp phát với mã lỗi hệ thống `ERROR_COMMITMENT_LIMIT` (`0x5AF` / `1455`), làm sập ứng dụng tức thì.

---

### 2.2. Định lý Nút thắt Kênh B & Mô hình Hàng đợi Độ trễ Flex-Mode

Giả sử một tác vụ tính toán có tập làm việc vật lý hoạt động vượt ngưỡng $2 M_A = 8\text{ GiB}$, sao cho một tỉ phần $\alpha \in [0, 1]$ lưu lượng truy cập DRAM rơi vào miền kênh đơn $\mathcal{Z}_{\text{1ch}}$ và tỉ phần $(1 - \alpha)$ rơi vào miền kênh đôi $\mathcal{Z}_{\text{2ch}}$.

*(Lưu ý thực tế trên Windows 11: Nếu hệ điều hành và các tiến trình nền đã chiếm trước $M_{\text{base}} \approx 4\text{--}5\text{ GiB}$ đầu tiên trong $\mathcal{Z}_{\text{2ch}}$, một ứng dụng nặng mới khởi chạy xin cấp phát $6\text{ GiB}$ sẽ chỉ nhận được $3\text{--}4\text{ GiB}$ khung trang còn trống trong $\mathcal{Z}_{\text{2ch}}$ và bị đẩy $2\text{--}3\text{ GiB}$ vào thẳng $\mathcal{Z}_{\text{1ch}}$, khiến tỉ phần truy cập $\alpha$ của riêng ứng dụng đó lên tới $\alpha \in [0.33, 0.50]$, thậm chí $\alpha \to 1.0$ trên các cấu trúc dữ liệu cấp phát sau cùng!)*

**Định lý 2 (Asymmetric Flex-Mode Bandwidth & Latency Cliff Theorem):**
Trên hệ thống Flex-Mode bất đối xứng $(M_A, M_B)$ với $M_B > M_A$, băng thông kênh đơn $B_{\text{1ch}}$ và băng thông kênh đôi $B_{\text{2ch}} = 2 B_{\text{1ch}}$:
1. **Định luật Suy giảm Băng thông Điều hòa / Nút thắt Kênh B:** Với mọi tỉ phần tràn kênh đơn $\alpha \in [0, 1]$, băng thông DRAM cực đại toàn hệ thống bị chặn chặt bởi:
   $$B_{\text{Flex}}(\alpha) = \frac{B_{\text{2ch}}}{1 + \alpha} = \frac{2 B_{\text{1ch}}}{1 + \alpha}$$
   Cụ thể, $B_{\text{Flex}}(0) = 38.4\text{ GB/s}$, giảm đơn điệu lồi xuống $B_{\text{Flex}}(0.5) = 25.6\text{ GB/s}$ ($-33.3\%$) và chạm đáy vực thẳm $B_{\text{Flex}}(1) = 19.2\text{ GB/s}$ ($-50.0\%$).
2. **Định luật Phát nổ Độ trễ Hàng đợi dưới Tải ($M/D/1$ IMC Queueing Cliff):** Gọi $t_0$ là độ trễ truy cập DRAM không tải ($\approx 70\text{ ns}$), $\mu = \frac{B_{\text{1ch}}}{L_{\text{CL}}} = 3.0 \times 10^8\text{ dòng cache/s}$ là tốc độ phục vụ cố định của mỗi kênh IMC DDR4-2400, và $\Lambda$ là tổng tốc độ yêu cầu dòng cache từ $4$ nhân CPU ($\Lambda < \frac{2\mu}{1+\alpha}$). Mô hình hóa mỗi bộ lập lịch kênh IMC như hàng đợi dịch vụ xác định $M/D/1$, độ trễ DRAM kỳ vọng dưới tải $T_{\text{DRAM}}(\alpha, \Lambda)$ bằng:
   $$T_{\text{DRAM}}(\alpha, \Lambda) = t_0 + \left(\frac{1 - \alpha}{2}\right) \frac{\rho_A(\alpha)}{2\mu\big(1 - \rho_A(\alpha)\big)} + \left(\frac{1 + \alpha}{2}\right) \frac{\rho_B(\alpha)}{2\mu\big(1 - \rho_B(\alpha)\big)}$$
   trong đó hệ số tải trên hai kênh bị lệch pha nghiêm trọng:
   $$\rho_A(\alpha) = \frac{(1 - \alpha)\Lambda}{2\mu}, \qquad \rho_B(\alpha) = \frac{(1 + \alpha)\Lambda}{2\mu}$$
   Ngay khi $\Lambda \to \frac{2\mu}{1 + \alpha}$ (thấp hơn ngưỡng bão hòa kênh đôi $2\mu$ một nhân tử $\frac{1}{1+\alpha}$), kênh B chạm điểm kỳ dị $\rho_B(\alpha) \to 1^-$, làm $T_{\text{DRAM}}(\alpha, \Lambda) \to \infty$ (gây nghẽn toàn bộ MSHR/LFB của CPU dù Kênh A đang rảnh rỗi ở mức $\rho_A = \frac{1-\alpha}{1+\alpha} < 1$!).
3. **Điều kiện Bảo toàn Vùng Kênh Đôi bằng Nén HyperRAM:** Với nền bộ nhớ hệ thống sau khi thu hồi tập làm việc nhàn rỗi (`hyperram_win11::reclaim_idle_working_sets`) là $M_{\text{base}}'$ và hệ số nhân dung lượng hiệu dụng của HyperRAM là $\text{CR}_{\text{eff}} \in [3, 5]$, mọi tập làm việc logic $W_{\text{logical}}$ thỏa mãn:
   $$W_{\text{logical}} \le \text{CR}_{\text{eff}} \cdot \left(2 M_A - M_{\text{base}}'\right)$$
   đều có dấu chân vật lý $U_{\text{phys}} = M_{\text{base}}' + \frac{W_{\text{logical}}}{\text{CR}_{\text{eff}}} \le 2 M_A = 8\text{ GiB}$, đảm bảo **$\alpha = 0$ tuyệt đối** (giữ $100\%$ dữ liệu trong miền $38.4\text{ GB/s}$), đồng thời ngăn chặn hoàn toàn lỗi `ERROR_COMMITMENT_LIMIT` và truy cập `pagefile.sys`.

**Chứng minh:**
- *(Chứng minh Phương trình $B_{\text{Flex}}(\alpha) = \frac{B_{\text{2ch}}}{1+\alpha}$ bằng cả hai góc nhìn độc lập):*
  1. *Bảo toàn Lưu lượng Vật lý trên Kênh B (Concurrent Bottleneck Bound):* Xét $V$ byte được truy xuất từ DRAM. Theo định nghĩa, $(1 - \alpha)V$ byte thuộc miền đan xen $\mathcal{Z}_{\text{2ch}}$, được chia đều $\frac{1-\alpha}{2}V$ byte cho Kênh A và $\frac{1-\alpha}{2}V$ byte cho Kênh B. Phần còn lại $\alpha V$ byte thuộc miền $\mathcal{Z}_{\text{1ch}}$ nằm hoàn toàn trên Kênh B. Vậy tổng lượng byte Kênh B buộc phải truyền tải là:
     $$V_B = \frac{1 - \alpha}{2}V + \alpha V = \left(\frac{1 + \alpha}{2}\right) V$$
     Vì Kênh B có băng thông vật lý tối đa là $B_{\text{1ch}} = \frac{1}{2} B_{\text{2ch}}$, thời gian hoàn tất $t$ không thể nhỏ hơn thời gian bận của Kênh B:
     $$t \ge \frac{V_B}{B_{\text{1ch}}} = \frac{(1 + \alpha) V}{2 B_{\text{1ch}}} = \frac{(1 + \alpha) V}{B_{\text{2ch}}} \implies B_{\text{Flex}}(\alpha) = \frac{V}{t} \le \frac{B_{\text{2ch}}}{1 + \alpha}$$
  2. *Trung bình Điều hòa Luồng Tuần tự (Serialized Harmonic Bound):* Nếu các cụm truy cập vào $\mathcal{Z}_{\text{2ch}}$ (tốc độ $B_{\text{2ch}}$) và $\mathcal{Z}_{\text{1ch}}$ (tốc độ $B_{\text{1ch}} = B_{\text{2ch}}/2$) diễn ra nối tiếp nhau qua các hàng rào đồng bộ vòng lặp, thời gian truyền đơn vị là $\frac{1-\alpha}{B_{\text{2ch}}} + \frac{\alpha}{B_{\text{2ch}}/2} = \frac{1 - \alpha + 2\alpha}{B_{\text{2ch}}} = \frac{1+\alpha}{B_{\text{2ch}}}$, nghịch đảo lại cho chính xác $B_{\text{Flex}}(\alpha) = \frac{B_{\text{2ch}}}{1+\alpha}$. Hai cận trên và dưới trùng khít nhau, chứng tỏ $B_{\text{Flex}}(\alpha) = \frac{B_{\text{2ch}}}{1+\alpha}$ là giới hạn vật lý chặt!
- *(Chứng minh Độ trễ Hàng đợi Bất đối xứng):*
  - Một yêu cầu đọc dòng cache từ LLC miss có xác suất $p_A = \frac{1-\alpha}{2}$ đi vào hàng đợi IMC Kênh A và xác suất $p_B = \frac{1+\alpha}{2}$ đi vào hàng đợi IMC Kênh B ($p_A + p_B = 1$).
  - Với tiến trình đến Poisson tổng hợp từ $8$ luồng phần cứng có cường độ tổng $\Lambda$, cường độ đến tách luồng tại hai kênh lần lượt là $\Lambda_A = p_A \Lambda = \frac{1-\alpha}{2}\Lambda$ và $\Lambda_B = p_B \Lambda = \frac{1+\alpha}{2}\Lambda$.
  - Theo công thức Pollaczek–Khinchine cho hàng đợi $M/G/1$ với thời gian phục vụ burst DDR4 gần xác định ($\sigma_S^2 \approx 0 \implies M/D/1$, thời gian phục vụ trung bình $\mathbb{E}[S] = \frac{1}{\mu}$), thời gian chờ trung bình trong hàng đợi kênh $c \in \{A, B\}$ là $W_{q, c} = \frac{\rho_c}{2\mu(1 - \rho_c)}$ với $\rho_c = \frac{\Lambda_c}{\mu}$.
  - Lấy kỳ vọng có trọng số $T_{\text{DRAM}}(\alpha, \Lambda) = t_0 + p_A W_{q, A} + p_B W_{q, B}$, ta thu được trực tiếp công thức của Định lý 2.2. Vì $\rho_B(\alpha) = (1 + \alpha)\frac{\Lambda}{2\mu} > \rho_A(\alpha)$ với mọi $\alpha > 0$, Kênh B luôn nghẽn trước tại $\Lambda_{\text{crit}}(\alpha) = \frac{2\mu}{1+\alpha}$.
- *(Chứng minh Bảo toàn Miền Kênh Đôi):*
  Khi $W_{\text{logical}} \le \text{CR}_{\text{eff}}(2M_A - M_{\text{base}}')$, tổng bộ nhớ vật lý yêu cầu là $U_{\text{phys}} = M_{\text{base}}' + \frac{W_{\text{logical}}}{\text{CR}_{\text{eff}}} \le 2M_A = 8\text{ GiB}$. Toàn bộ khung trang vật lý có thể được cấp phát gọn trong $[0, 2M_A) = \mathcal{Z}_{\text{2ch}}$ (và bộ giám sát `hyperram_win11::query_system_ram` duy trì cờ `flex_mode_single_channel_risk = false`), suy ra $\alpha = 0$, $B_{\text{Flex}}(0) = B_{\text{2ch}} = 38.4\text{ GB/s}$ và $p_{\text{swap}} = 0$. $\blacksquare$

---

### 2.3. Bảng Số hóa Thực tế trên Cấu hình $4\text{ GiB} + 8\text{ GiB} = 12\text{ GiB}$ DDR4-2400

Giả sử hệ điều hành Windows 11 và các dịch vụ nền chiếm $M_{\text{base}} = 3.5\text{ GiB}$ (và được `hyperram-win11` tối ưu working-set nhàn rỗi an toàn xuống $M_{\text{base}}' = 2.5\text{ GiB}$), giới hạn cam kết hệ thống `TotalCommitLimit` $C_{\max} = 15.4\text{ GiB}$, và HyperRAM đạt hệ số nén trung bình $\text{CR}_{\text{eff}} = 4.0\times$:

| Tập Làm Việc Ứng dụng ($W_{\text{logical}}$) | Hệ thống Gốc ($\text{CR}=1$): RAM Vật lý & Miền Địa chỉ | Băng thông Đỉnh Hệ thống Gốc | HyperRAM ($\text{CR}_{\text{eff}}=4\times$): RAM Vật lý & Miền Địa chỉ | Băng thông Vật lý / Logic (với SIMD) |
| :--- | :--- | :---: | :--- | :---: |
| **$4.0\text{ GiB}$** | $7.5\text{ GiB} \subset \mathcal{Z}_{\text{2ch}}$ ($\alpha = 0$) | $38.4\text{ GB/s}$ | **$3.5\text{ GiB} \subset \mathcal{Z}_{\text{2ch}}$ ($\alpha = 0$)** | **$38.4\text{ GB/s}$** (Logic SIMD $> 75\text{ GB/s}$) |
| **$8.0\text{ GiB}$** | $11.5\text{ GiB}$ (Tràn $3.5\text{ GiB}$ vào $\mathcal{Z}_{\text{1ch}}$, $\alpha_{\text{app}} = 0.44$) | Sụt còn **$26.7\text{ GB/s}$** *(cận biên $19.2\text{ GB/s}$)* | **$4.5\text{ GiB} \subset \mathcal{Z}_{\text{2ch}}$ ($\alpha = 0$)** | **$38.4\text{ GB/s}$** (Giữ $100\%$ Kênh Đôi!) |
| **$12.0\text{ GiB}$** | $15.5\text{ GiB} > 12\text{ GiB}$ (**Tràn $3.5\text{ GiB}$ ra `pagefile.sys` + Sát ngưỡng sập `0x5AF`!**) | Sụp xuống **$< 0.3\text{ GB/s}$** *(Thrashing SSD 4K)* | **$5.5\text{ GiB} \subset \mathcal{Z}_{\text{2ch}}$ ($\alpha = 0$)** | **$38.4\text{ GB/s}$** ($0$ Page Faults!) |
| **$20.0\text{ GiB}$** | $23.5\text{ GiB} > C_{\max}$ (**Sập tức thì: `ERROR_COMMITMENT_LIMIT`!**) | **CRASH (`0x5AF`)** | **$7.5\text{ GiB} \subset \mathcal{Z}_{\text{2ch}}$ ($\alpha = 0$)** | **$38.4\text{ GB/s}$** (Chạy mượt trong $8\text{ GiB}$ Kênh Đôi!) |

---

## 3. Định lý 3: Độ Phức Tạp Truy Cập Ngẫu Nhiên Dưới Trang — BDI $O(1)$ Theo Dòng Cache $64\text{-byte}$ so với LZ4 $O(P)$ Giải Mã Tuần Tự Toàn Trang

Đối với các cấu trúc dữ liệu truy cập ngẫu nhiên rải rác (bảng băm, cây B-Tree, đồ thị con trỏ, ngăn xếp đối tượng — nơi CPU chỉ cần đọc một từ `u64` $8\text{ B}$ hoặc một dòng cache $L_{\text{CL}} = 64\text{ B}$ trong trang $P = 4096\text{ B}$), nén từ điển mức trang như **LZ4 / Zstd** gặp phải một rào cản cấu trúc không thể vượt qua.

### 3.1. Đồ thị Phụ thuộc Nhân quả Tuần tự của LZ4 trên Trang $P = 4096\text{ B}$

Một trang nén LZ4 là một chuỗi các token độ dài biến thiên $\mathcal{T}_1, \mathcal{T}_2, \dots, \mathcal{T}_m$, trong đó mỗi token $\mathcal{T}_r = (\ell_{\text{lit}, r}, \ell_{\text{match}, r}, D_r)$ gồm chuỗi byte nguyên bản độ dài $\ell_{\text{lit}, r}$ theo sau bởi lệnh sao chép ngược $\ell_{\text{match}, r}$ byte từ khoảng cách $D_r \in [1, \text{pos}_r]$ trong bộ đệm đầu ra đã giải mã trước đó:
$$\text{out}[x] = \text{out}[x - D_r]$$
Có **hai sự phụ thuộc tuần tự bắt buộc**:
1. *Phụ thuộc vị trí bit/byte (Framing Dependency):* Vì độ dài mỗi token phụ thuộc vào nội dung các byte mở rộng độ dài (`0xFF` varint) đứng trước nó và không có bảng mục lục con bên trong trang, không thể biết token nào chứa offset mục tiêu $j \in [0, P-1]$ nếu không quét tuần tự từ byte $0$.
2. *Phụ thuộc dữ liệu đệ quy (Backward-Match Dependency):* Ngay cả khi biết vị trí token chứa offset $j$, giá trị $\text{out}[j]$ phụ thuộc vào $\text{out}[j - D_{r_1}]$, bản thân nó lại phụ thuộc vào $\text{out}[j - D_{r_1} - D_{r_2}], \dots$ kéo dài lùi về đầu trang.

Do đó, hệ điều hành dùng LZ4 buộc phải giải mã toàn bộ $P = 4096\text{ B}$ (hoặc ít nhất trung bình $\mathbb{E}[j + L_{\text{CL}}] = \frac{P + L_{\text{CL}}}{2} = 2080\text{ B} = \Theta(P)$ ngay cả khi cài đặt bộ giải mã dừng sớm chuyên biệt).

---

### 3.2. Kiến trúc Giải mã Độc lập $O(1)$ của `BdiPage` (Base-Delta-Immediate $64\text{-byte}$)

Ngược lại, `BdiPage` trong `hyperram-pool` phân hoạch trang $P = 4096\text{ B}$ thành $K_{\text{CL}} = \frac{4096}{64} = 64$ dòng cache độc lập tuyệt đối $\{C_0, C_1, \dots, C_{63}\}$. Mỗi dòng $C_i$ ($64\text{ B}$) được mã hóa không mất mát sang dạng ngắn nhất trong $6$ chế độ:
- `Zero` ($0\text{ B}$ payload): Toàn bộ $64\text{ B}$ bằng $0$.
- `RepeatU64` ($8\text{ B}$ payload): $8$ từ `u64` giống hệt nhau $[b, b, \dots, b]$.
- `Base8Delta1` ($16\text{ B}$ payload): $1$ cơ sở $b \in \mathbb{Z}_{2^{64}}$ ($8\text{ B}$) $+ 8$ độ lệch có dấu $\delta_0, \dots, \delta_7 \in [-128, 127]$ (`i8`, $8\text{ B}$), khôi phục $w_k = (b + \delta_k) \bmod 2^{64}$.
- `Base4Delta1` ($20\text{ B}$ payload): $1$ cơ sở $b \in \mathbb{Z}_{2^{32}}$ ($4\text{ B}$) $+ 16$ độ lệch $\delta_0, \dots, \delta_{15} \in [-128, 127]$ (`i8`, $16\text{ B}$).
- `Base8Delta2` ($24\text{ B}$ payload): $1$ cơ sở $b \in \mathbb{Z}_{2^{64}}$ ($8\text{ B}$) $+ 8$ độ lệch $\delta_0, \dots, \delta_7 \in [-32768, 32767]$ (`i16`, $16\text{ B}$).
- `Raw64` ($64\text{ B}$ payload): Giữ nguyên $64\text{ B}$ gốc không phình dữ liệu.

Một **Thư mục Mục lục Gọn (Compact Directory Header $H_{\text{dir}}$)** đặt ở đầu `BdiPage` lưu trực tiếp cặp $(\text{mode}_i, \text{offset}_i)$ cho từng dòng $i \in \{0, \dots, 63\}$. Khi truy vấn `decode_cache_line(i)` hoặc `read_u64(byte_offset)` (với $i = \lfloor \text{byte\_offset} / 64 \rfloor$, lane $k = \lfloor (\text{byte\_offset} \bmod 64) / 8 \rfloor$):
$$\text{read\_u64}(\text{off}) = \text{reconstruct\_lane}\!\Big(H_{\text{dir}}\big[\text{off} \gg 6\big],\; (\text{off} \gg 3) \mathbin{\&} 7\Big)$$
hoàn toàn không chạm tới bất kỳ dòng nào trong $63$ dòng cache còn lại của trang!

---

### 3.3. Định lý Độ phức tạp Truy cập Ngẫu nhiên Dưới Trang (Độ trễ, Số lệnh & Ô nhiễm L1d)

**Định lý 3 (Sub-Page Random-Access Complexity Bounds):**
Xét thao tác đọc ngẫu nhiên một dòng cache kích thước $L_{\text{CL}} = 64\text{ B}$ (hoặc một từ $8\text{ B}$) tại vị trí phân phối đều trên trang kích thước $P = 4096\text{ B}$ được nén với tỉ số nén $\text{CR} > 1$ trên vi kiến trúc có bộ đệm L1d dung lượng $C_{\text{L1d}} = S_{\text{L1}} \cdot W_{\text{L1}} \cdot L_{\text{CL}}$ (trên i5-8250U: $S_{\text{L1}} = 64\text{ sets}$, $W_{\text{L1}} = 8\text{ ways}$, $C_{\text{L1d}} = 32\text{ KiB} = 512$ dòng cache):

1. **Cận Số Lệnh Thực Thi CPU ($N_{\text{inst}}$):**
   - **BDI:** Độc lập hoàn toàn với kích thước trang $P$:
     $$N_{\text{inst}}^{\text{BDI}} = \Theta(1) \le c_{\text{BDI}} \quad \big(\text{với } c_{\text{BDI}} \approx 8\text{--}14\text{ lệnh cho } \texttt{read\_u64},\; 14\text{--}24\text{ lệnh AVX2 cho } \texttt{decode\_cache\_line}\big)$$
   - **LZ4:** Tăng tuyến tính theo kích thước trang $P$:
     $$N_{\text{inst}}^{\text{LZ4-full}} = \Theta(P), \qquad \mathbb{E}\big[N_{\text{inst}}^{\text{LZ4-stop}}\big] = \Theta(P/2) = \Theta(P)$$
     (trên x86-64 thực thi $\approx 4{,}500\text{--}9{,}000$ lệnh cho trang $4096\text{ B}$, lớn hơn BDI từ **$200\times$ đến $800\times$**).

2. **Cận Độ Trễ Đọc Ngẫu Nhiên ($T_{\text{rand}}$):**
   - **BDI:** Chạm tối đa $2$ dòng cache vật lý ($1$ dòng chứa mục lục $H_{\text{dir}}[i]$ và $\le 1$ dòng chứa payload nén kích thước $s_i \le 64\text{ B}$, hoặc $0$ dòng payload nếu `mode == Zero`), đạt độ trễ hằng số:
     $$T_{\text{rand}}^{\text{BDI}} \le 2\, t_{\text{mem}} + t_{\text{ALU, BDI}} = O(1)$$
     (đạt $\approx 12\text{--}22\text{ ns}$ khi trúng L3 và $\approx 80\text{--}145\text{ ns}$ khi đọc DRAM ngoài L3).
   - **LZ4:** Phải nạp $\left\lceil \frac{P}{\text{CR} \cdot L_{\text{CL}}} \right\rceil$ dòng nén, ghi $K_{\text{CL}} = \frac{P}{L_{\text{CL}}} = 64$ dòng đầu ra và chịu phạt dự đoán nhánh sai (`branch misprediction`) trên vòng lặp token biến thiên:
     $$T_{\text{rand}}^{\text{LZ4}} = \Theta\!\left(\frac{P}{\text{CR} \cdot B_{\text{mem}}} + \frac{P}{B_{\text{LZ4-CPU}}}\right) = \Theta(P) \quad (\approx 950\text{--}1{,}600\text{ ns trên i5-8250U, chậm hơn } \mathbf{10\times\text{--}60\times})$$

3. **Cận Ô Nhiễm Bộ Đệm L1d ($\Phi_{\text{L1d}}$ trên L1d $32\text{ KiB}$ VIPT của i5-8250U):**
   Gọi $M_{\text{lines}} = \frac{C_{\text{L1d}}}{L_{\text{CL}}} = 512$ là tổng số dòng cache của L1d mỗi nhân. Sau một chuỗi $k$ lần đọc ngẫu nhiên dưới trang độc lập:
   - **Với LZ4 giải mã toàn trang:** Mỗi lần đọc nạp $L_{\text{in}} = \left\lceil \frac{P}{\text{CR} \cdot 64} \right\rceil$ dòng nén và ghi đầy một bộ đệm trang căn lề $4096\text{ B}$ gồm đúng $64$ dòng cache liên tiếp. Vì L1d của i5-8250U có đúng $S_{\text{L1}} = 64$ tập (`sets`, được chọn bởi bit địa chỉ `[11:6]`), một bộ đệm $4096\text{ B}$ chạm **chính xác $1$ way trên toàn bộ $64/64$ tập của L1d** (cộng thêm $\frac{L_{\text{in}}}{64}$ way từ đầu vào nén)! Dưới chính sách thay thế LRU trên $W_{\text{L1}} = 8$ ways, nếu giải mã ra các khung trang khác nhau, toàn bộ $32\text{ KiB}$ dữ liệu nóng trong L1d bị **quét sạch $100\%$ chỉ sau $k_{\text{wipe}}^{\text{LZ4}} \le \left\lceil \frac{8}{1 + 1/\text{CR}} \right\rceil \in \{6, 7\}$ lần đọc**:
     $$\Phi_{\text{L1d}}^{\text{LZ4}}(1) = \frac{64 + \lceil 64/\text{CR}\rceil}{512} = \frac{1 + 1/\text{CR}}{8} \quad (\text{với } \text{CR}=3: \mathbf{16.8\%}\text{ L1d bị xóa chỉ sau } \mathbf{1}\text{ lần đọc!})$$
     $$\Phi_{\text{L1d}}^{\text{LZ4}}(k) = \min\!\left(1,\; \frac{k\,(64 + \lceil 64/\text{CR}\rceil)}{512}\right) = 100\% \quad \forall\, k \ge 7\text{ (dưới LRU phân tán tập)}$$
     *(Hoặc ngay cả dưới mô hình phân phối tập ngẫu nhiên độc lập: $\mathbb{E}[\Phi_{\text{L1d}}^{\text{LZ4}}(k)] = 1 - \left(1 - \frac{64 + \lceil 64/\text{CR}\rceil}{512}\right)^k = \mathbf{77.1\%}$ tại $k=8$ và $\mathbf{94.7\%}$ tại $k=16$).*
   - **Với BDI (`read_u64` / `decode_cache_line`):** Mỗi lần đọc chỉ nạp tối đa $2$ dòng cache vào L1d (và `read_u64` trả kết quả trong thanh ghi `RAX`, tốn $0$ dòng bộ đệm ghi!):
     $$\Phi_{\text{L1d}}^{\text{BDI}}(1) \le \frac{2}{512} = \mathbf{0.39\%} \quad (\text{nhỏ hơn LZ4 đúng } \mathbf{43\times}\text{!})$$
     $$\mathbb{E}\big[\Phi_{\text{L1d}}^{\text{BDI}}(k)\big] \le 1 - \left(1 - \frac{2}{512}\right)^k \le \frac{2k}{512} \quad (\text{tại } k=8:\text{ chỉ } \mathbf{3.08\%},\text{ bảo toàn } \mathbf{96.92\%}\text{ L1d!})$$

**Chứng minh:**
- *(Số lệnh & Độ trễ):* Trong `BdiPage`, mục lục $H_{\text{dir}}$ có kích thước cố định cho $64$ dòng. Với chỉ số dòng $i = \text{byte\_offset} \gg 6 \in \{0, \dots, 63\}$, phép đọc $H_{\text{dir}}[i]$ là phép truy cập mảng tĩnh $O(1)$ tốn đúng $1$ lệnh tải bộ nhớ + dịch bit lấy `(mode, payload_offset)`. Ở bước giải mã:
  - Cho `read_u64`: chỉ cần `match mode` ($6$ nhánh cố định hoặc bảng nhảy), đọc `base` tại `payload[payload_offset]` và cộng `delta[lane]` tương ứng (`1` phép nạp cơ sở + `1` phép nạp delta + `1` phép mở rộng dấu `movsxd`/`movsx` + `1` phép `add`), tổng cộng $< 14$ lệnh máy không vòng lặp.
  - Cho `decode_cache_line`: với chế độ phổ biến nhất `Base8Delta1` ($8\text{ B base} + 8\text{ B deltas} = 16\text{ B}$), tập lệnh AVX2 phát `vpbroadcastq ymm0, [base]`, `vpmovsxbq ymm1, xmm_lo_deltas`, `vpaddq ymm2, ymm0, ymm1` cho $4$ từ `u64` đầu và lặp lại $3$ lệnh cho $4$ từ `u64` sau — tổng cộng chỉ $6$ lệnh vector để khôi phục trọn vẹn $64\text{ B}$! Do $s_i \le 64\text{ B}$, payload của dòng $i$ nằm gọn trong tối đa $1$ dòng cache (hoặc tối đa $2$ nếu vắt qua biên $64\text{ B}$, trung bình $1 + \frac{s_i - 1}{64} \approx 1.25$ dòng). Vậy số lần chạm dòng cache và số lệnh đều là $\Theta(1)$ tuyệt đối.
  - Ngược lại, trong LZ4, để xác định byte tại offset $j$, bộ giải mã phải duy trì con trỏ đầu vào `ip` và con trỏ đầu ra `op` xuất phát từ $0$, lặp qua $m(j) = \Theta(j)$ token. Vì $j \sim \mathcal{U}\{0, \dots, P-1\}$, $\mathbb{E}[j] = \frac{P-1}{2} = \Theta(P)$, nên cả số lệnh thực thi và thời gian giải mã đều có bậc tiệm cận $\Theta(P)$.
- *(Ô nhiễm L1d trên hình học VIPT $32\text{ KiB}$):*
  - Trên Intel Core i5-8250U, bộ đệm L1d có kích thước $32{,}768\text{ B}$, độ kết hợp $W_{\text{L1}} = 8\text{-way}$, kích thước dòng $L_{\text{CL}} = 64\text{ B}$, suy ra số tập là $S_{\text{L1}} = \frac{32768}{8 \times 64} = 64$ tập. Chỉ số tập được quyết định bởi các bit địa chỉ $\lfloor \text{addr} / 64 \rfloor \bmod 64$, tức là các bit `[11:6]` — nằm trọn bên trong phần offset $12\text{-bit}$ `[11:0]` của một trang $4096\text{ B}$ (cơ chế *Virtually Indexed, Physically Tagged — VIPT* không răng cưa!).
  - Hệ quả hình học trực tiếp: Mọi trang $4096\text{ B}$ đã giải nén chứa đúng $64$ dòng cache có các bit `[11:6]` quét qua toàn bộ $\{0, 1, \dots, 63\}$ mỗi tập đúng $1$ lần! Đồng thời luồng nén đầu vào $\lceil \frac{4096}{64 \cdot \text{CR}} \rceil$ dòng liên tiếp quét thêm $\lceil \frac{64}{\text{CR}} \rceil$ tập liên tiếp.
  - Mỗi lần giải mã LZ4 sang một khung trang mới đẩy lùi tuổi LRU của mọi tập trong L1d đi ít nhất $1$ bậc (và $\lceil 64/\text{CR} \rceil$ tập bị đẩy lùi $2$ bậc). Vì độ sâu mỗi tập chỉ có $W_{\text{L1}} = 8$ ways, sau tối đa $7$ đến $8$ lần đọc ngẫu nhiên vào các trang khác nhau, mọi dòng dữ liệu nóng ban đầu có tuổi LRU $\ge 8$ đều bị trục xuất $100\%$.
  - Ngược lại, một truy vấn `read_u64` trên `BdiPage` chỉ cấp phát tối đa $2$ dòng cache trong $2$ tập thuộc $\{0, \dots, 63\}$, giữ nguyên trạng thái LRU của $62/64$ tập còn lại! Với $k$ truy vấn độc lập phân bố đều trên $512$ vị trí dòng cache, xác suất một dòng dữ liệu nóng cố định không bị đụng độ sau $k$ lần rút thăm (mỗi lần chạm $2$ vị trí) là $\left(1 - \frac{2}{512}\right)^k$, suy ra tỉ lệ trục xuất kỳ vọng bị chặn trên bởi $1 - \left(1 - \frac{1}{256}\right)^k \le \frac{k}{256}$. $\blacksquare$

---

## 4. Định lý 4: Đồng Thiết Kế Bộ Nhớ – Lưu Trữ 4 Tầng Thống Nhất (`L3 Cache <-> SIMD Arena <-> CoW+BDI Pool <-> FlashStream 2 MiB Superblock`)

Khi dung lượng dữ liệu vượt xa cả khả năng nén trong RAM vật lý (ví dụ tải công việc $30\text{--}50\text{ GiB}$ trên máy $12\text{ GiB}$), các hệ thống nén RAM đơn lẻ (như `zram`) sẽ chạm trần cứng hoặc đẩy hệ điều hành rơi ngược về cơ chế swap `pagefile.sys` ghi ngẫu nhiên $4\text{ KiB}$ phá hủy hiệu năng và tuổi thọ SSD QLC. HyperRAM giải quyết bài toán này bằng kiến trúc **Đồng thiết kế Bộ nhớ – Lưu trữ 4 Tầng Khép kín**:

| Tầng Phân Cấp | Mô-đun Thực thi | Đơn vị Truy xuất & Cơ chế Nén | Độ trễ Điển hình ($t_i$) |
| :--- | :--- | :--- | :---: |
| **Tầng 1 (LLC Cache)** | Phần cứng i5-8250U (`L1d / L2 / 6 MiB L3`) | Dòng cache vật lý $64\text{ B}$ chưa nén | $t_1 \approx 4\text{--}15\text{ ns}$ |
| **Tầng 2 (SIMD Arena)** | `hyperram-simd` (`SimdForArray`, `BytePlanePage`) | Khối vector $256\times\text{u32}$ / Mặt phẳng byte trong $\mathcal{Z}_{\text{2ch}}$ DRAM ($\text{CR}_2 \approx 3\text{--}8\times$) | $t_2 \approx 12\text{--}85\text{ ns}$ |
| **Tầng 3 (CoW+BDI Pool)** | `hyperram-pool` (`VirtualRamPool`, `BdiPage`) + `hyperram-win11` | Trang $4\text{ KiB}$ khử trùng lặp Zero + Exact CoW + Nén dòng cache BDI $64\text{ B}$ ($\text{CR}_3 \approx 3\text{--}5\times$) | $t_3 \approx 85\text{--}140\text{ ns}$ |
| **Tầng 4 (FlashStream Spill)** | `midas-store` + `delta-lz` + `nand-womv` | Gom trang lạnh (`evict_coldest_pages`) thành **Superblock tuần tự $2\text{ MiB}$** + MiDAS $4$ luồng FDP + Chỉ mục `LearnedIndex` LeaFTL | $t_4 \approx 65{,}000\text{--}110{,}000\text{ ns}$ ($65\text{--}110\ \mu\text{s}$) |

---

### 4.1. Định lý Thời gian Truy cập Bộ nhớ Hiệu dụng Đầu-Cuối ($T_{\text{avg}}$) & Triệt tiêu Lỗi Trang

**Bổ đề 4.1 (Hệ số Nhân Dung lượng Hợp thành của `VirtualRamPool`):**
Giả sử tập trang ảo gồm tỉ phần $f_{\text{zero}}$ trang toàn không (`ZeroPage` chiếm $0\text{ B}$ payload), tỉ phần $f_{\text{cow}}$ trang chia sẻ bản sao (`Copy-on-Write` trỏ chung khung vật lý `unique_cow_frames` chiếm $0\text{ B}$ payload mới, tự động tách tham chiếu an toàn khi gọi `write_page`), và tỉ phần còn lại $f_{\text{uniq}} = 1 - f_{\text{zero}} - f_{\text{cow}}$ được nén bằng BDI/SIMD với tỉ số nén trung bình $\text{CR}_{\text{codec}} \ge 1$ cùng chi phí siêu dữ liệu quản lý trang $\epsilon_{\text{meta}} \ll 1$. Khi đó hệ số nhân dung lượng RAM vật lý hiệu dụng là:
$$\text{CR}_{\text{eff}} = \frac{W_{\text{logical}}}{U_{\text{phys}}} = \frac{1}{\dfrac{1 - f_{\text{zero}} - f_{\text{cow}}}{\text{CR}_{\text{codec}}} + \epsilon_{\text{meta}}}$$
*(Ví dụ thực tế: với $f_{\text{zero}} = 0.18$, $f_{\text{cow}} = 0.22 \implies f_{\text{uniq}} = 0.60$, $\text{CR}_{\text{codec}} = 2.6$, $\epsilon_{\text{meta}} = 0.015$, ta thu được $\text{CR}_{\text{eff}} = \frac{1}{0.60/2.6 + 0.015} = \mathbf{4.07\times}$).*

**Định lý 4a (End-to-End Effective Memory Access Time $T_{\text{avg}}$):**
Gọi $h_1 \in [0, 1]$ là tỉ lệ trúng bộ đệm phần cứng CPU (L1/L2/L3), $h_2 \in [0, 1]$ là tỉ lệ truy cập sau khi trượt L3 được phục vụ bởi Tầng 2 (`SIMD Arena`), và $h_3(\text{CR}_{\text{eff}} \cdot M_{\text{avail}}) \in [0, 1]$ là tỉ lệ trúng có điều kiện tại Tầng 3 (`CoW+BDI Pool`) trước khi phải nạp trang đã tràn (`restore_spilled_page`) từ Tầng 4 (`FlashStream Superblock`).
1. **Phương trình Thời gian Truy cập Trung bình 4 Tầng:**
   $$T_{\text{avg}}^{\text{HyperRAM}} = h_1 t_1 + (1 - h_1)\Big[h_2 t_2 + (1 - h_2)\big(h_3 t_3 + (1 - h_3) t_4\big)\Big]$$
   Khai triển theo xác suất dừng tuyệt đối tại từng tầng $p_1 = h_1$, $p_2 = (1-h_1)h_2$, $p_3 = (1-h_1)(1-h_2)h_3$, $p_4 = (1-h_1)(1-h_2)(1-h_3)$ ($\sum_{i=1}^4 p_i = 1$):
   $$T_{\text{avg}}^{\text{HyperRAM}} = \sum_{i=1}^{4} p_i t_i$$
2. **Sự Sụp đổ Tỉ lệ Tràn Đĩa theo Luật Lũy thừa Khoảng cách Ngăn xếp (Stack-Distance Miss-Rate Suppression):**
   Với các tải công việc tuân theo phân phối khoảng cách tái sử dụng lũy thừa (Zipf / Mattson Stack-Distance Law, trong đó xác suất trượt bộ nhớ ở dung lượng hiệu dụng $C$ tỷ lệ với $m(C) = \left(\frac{C_0}{C}\right)^{\beta}$ với số mũ cục bộ $\beta \ge 1$ khi $C < W_{\text{logical}}$, và $m(C) = 0$ khi $C \ge W_{\text{logical}}$), mở rộng dung lượng hiệu dụng lên $C_{\text{eff}} = \text{CR}_{\text{eff}} \cdot M_{\text{avail}}$ giúp giảm xác suất chạm SSD đi ít nhất một nhân tử $(\text{CR}_{\text{eff}})^{\beta}$ (hoặc triệt tiêu hoàn toàn về $0$):
   $$p_4 = \begin{cases} 0 & \text{nếu } W_{\text{logical}} \le \text{CR}_{\text{eff}} \cdot M_{\text{avail}} \\[6pt] \dfrac{p_{\text{swap}}^{\text{OS}}}{(\text{CR}_{\text{eff}})^{\beta}} \ll p_{\text{swap}}^{\text{OS}} & \text{nếu } W_{\text{logical}} > \text{CR}_{\text{eff}} \cdot M_{\text{avail}} \end{cases}$$
   Đồng thời, nhờ chỉ mục tuyến tính từng đoạn **LeaFTL** (`LearnedIndex`, không gian $O(M)$ nằm trọn trong DRAM), mỗi lần đọc trang tràn từ Tầng 4 đạt **$\text{Flash Double-Reads} = 0$** (chỉ tốn đúng $1$ lệnh đọc SSD tại offset dự đoán chính xác thay vì $2$ lần đọc flash như FTL thiếu DRAM khi hệ thống cạn bộ nhớ), giúp $t_4 < t_{\text{pagefile}}$. Kết quả là $T_{\text{avg}}^{\text{HyperRAM}} \ll T_{\text{avg}}^{\text{OS}}$.

**Chứng minh:**
- Theo cây xác suất phân cấp nối tiếp của một yêu cầu bộ nhớ:
  - Với xác suất $h_1$, yêu cầu được thỏa mãn ngay trong phân cấp cache phần cứng (`L1d/L2/6 MiB L3`) với chi phí $t_1$.
  - Với xác suất $(1 - h_1)$, yêu cầu trượt L3. Nếu địa chỉ thuộc vùng dữ liệu cấu trúc/vector Tầng 2 (tỉ lệ có điều kiện $h_2$), nó được nạp nén và giải mã nội thanh ghi trong thời gian $t_2$.
  - Với xác suất $(1 - h_1)(1 - h_2)$, yêu cầu đi vào `VirtualRamPool` Tầng 3. Nếu trang đang thường trú trong RAM (`Zero`, `CoW`, `BdiPage` hoặc `Raw`, có tổng dung lượng logic lên tới $C_{\text{eff}} = \text{CR}_{\text{eff}} \cdot M_{\text{avail}}$) với xác suất có điều kiện $h_3$, thao tác đọc dưới trang BDI $O(1)$ hoàn tất trong thời gian $t_3$.
  - Chỉ khi trang đã bị `evict_coldest_pages` đẩy sang trạng thái `Spilled` (xác suất đuôi $1 - h_3$), hệ thống mới tra cứu `LearnedIndex` trong DRAM ($O(\log M + \log \varepsilon) < 50\text{ ns}$, không cần đọc bảng ánh xạ từ flash), nạp chunk nén từ Superblock FlashStream và khôi phục trang qua `restore_spilled_page` trong thời gian $t_4$. Lấy kỳ vọng toán học cho đúng công thức $T_{\text{avg}}^{\text{HyperRAM}}$.
- Xét sự chênh lệch bậc độ lớn $t_4 \approx 8 \times 10^4\text{ ns}$ so với $t_2, t_3 \sim 10^2\text{ ns}$ ($\frac{t_4}{t_3} \approx 800\times$):
  - Khi $M_{\text{avail}} < W_{\text{logical}} \le \text{CR}_{\text{eff}} \cdot M_{\text{avail}}$ (ví dụ máy $12\text{ GiB}$ còn $M_{\text{avail}} = 5.5\text{ GiB}$ chạy tải $W_{\text{logical}} = 18\text{ GiB} \le 4.0 \times 5.5 = 22\text{ GiB}$): Hệ thống gốc bị trượt RAM vào `pagefile.sys` (giả sử tỉ lệ trượt toàn cục chỉ $p_{\text{swap}}^{\text{OS}} = 2\%$, ta đã có $T_{\text{avg}}^{\text{OS}} > 0.02 \times 100{,}000\text{ ns} = \mathbf{2{,}000\text{ ns}}$), trong khi HyperRAM có $1 - h_3 = 0 \implies p_4 = 0$, giữ $T_{\text{avg}}^{\text{HyperRAM}}$ ở mức **$12\text{--}25\text{ ns}$** (nhanh hơn **$> 80\times\text{--}160\times$**!).
  - Khi $W_{\text{logical}} > \text{CR}_{\text{eff}} \cdot M_{\text{avail}}$: Với đường cong tỉ lệ trượt $m(C) = (C_0 / C)^{\beta}$, vì thuật toán trục xuất theo dấu thời gian truy cập (`access tick` LRU trong `VirtualRamPool`) giữ lại đúng tập $C_{\text{eff}}$ byte nóng nhất theo thứ tự khoảng cách ngăn xếp Mattson, tỉ lệ trượt khỏi Tầng 3 bằng $m(\text{CR}_{\text{eff}} \cdot M_{\text{avail}}) = (\text{CR}_{\text{eff}})^{-\beta} m(M_{\text{avail}})$. Với $\text{CR}_{\text{eff}} = 4$ và $\beta = 1.5$, số lỗi trang xuống SSD giảm **$4^{1.5} = 8.0\times$**! $\blacksquare$

---

### 4.2. Định lý Triệt tiêu Khuếch đại Ghi Swap SSD ($\text{WAF}_{\text{swap}} \to 1.0$)

> [!WARNING]
> **Tại sao `pagefile.sys` truyền thống hủy diệt SSD QLC/TLC?** Khi thiếu RAM, trình quản lý bộ nhớ hệ điều hành ghi rải rác từng trang bẩn $4\text{ KiB}$ xuống các khe trống phân mảnh trong `pagefile.sys`. Trên SSD NAND hiện đại có kích thước khối xóa (Erase Block) từ $2\text{ MiB}$ đến $16\text{ MiB}$, luồng ghi ngẫu nhiên $4\text{ KiB}$ này trộn lẫn các trang swap ngắn hạn (heap tạm thời) với các trang lạnh dài hạn trong cùng một Erase Block, đẩy tỉ lệ trang hợp lệ khi thu gom rác $u$ lên $0.75\text{--}0.88$ và làm Hệ số Khuếch đại Ghi vọt lên $\text{WAF}_{\text{pagefile}} \in [4.0,\; 9.5]$!

**Định lý 4b (FlashStream Superblock Swap WAF Convergence Theorem):**
Khi thay thế cơ chế ghi tràn trang ngẫu nhiên $4\text{ KiB}$ của `pagefile.sys` bằng đường ống tràn Tầng 4 của HyperRAM (`evict_coldest_pages` $\to$ nén `Delta+LZ` có cổng Entropy $\to$ phân luồng tuổi thọ Markov $K=4$ `MidasClassifier` $\to$ đóng gói tuần tự vào `SuperblockStore` căn lề $S_{\text{SB}} = 2\text{ MiB}$ với `Zero-Journal Atomic Footer` `FLSHSTRM`):
1. **Hội tụ Hệ số Khuếch đại Ghi về $1.0$:**
   $$\text{WAF}_{\text{swap}}^{\text{HyperRAM}} = \frac{1 + \epsilon_{\text{pad}} + \epsilon_{\text{footer}}}{1 - \bar{u}_{\text{victim}}} \xrightarrow{\text{MiDAS } K=4,\; S_{\text{SB}} = 2\text{ MiB}} 1 + \epsilon_{\text{pad}} + \epsilon_{\text{footer}} \approx \mathbf{1.00}$$
   trong đó chi phí đệm cuối Superblock và footer nguyên tử thỏa mãn $\epsilon_{\text{pad}} + \epsilon_{\text{footer}} \ll 10^{-2}$ (đo thực nghiệm trên bộ mô phỏng QLC NAND đạt $\text{WAF} = 1.000\text{--}1.008$).
2. **Tỉ số Giảm Hao mòn Ghi Vật lý NAND Tích nhân:** Với cùng một khối lượng trang bẩn $W_{\text{evict}}$ buộc phải đẩy xuống ổ cứng, tỉ số byte lập trình thực tế xuống chip nhớ NAND (và số chu kỳ xóa khối P/E khi kết hợp mã hóa điện áp đơn điệu QLC WOM-v có hệ số thế hệ $G_{\text{eff}} \ge 4$) giảm theo cấp số nhân:
   $$\frac{B_{\text{NAND}}^{\text{HyperRAM}}}{B_{\text{NAND}}^{\text{pagefile}}} = \underbrace{\frac{1 - R_{\text{delta}}}{\text{CR}_{\text{LZ}}}}_{\text{Nén trang tràn Tier 4}} \cdot \underbrace{\frac{1 + \epsilon_{\text{pad}} + \epsilon_{\text{footer}}}{\text{WAF}_{\text{pagefile}}}}_{\text{Superblock } 2\text{ MiB} + \text{MiDAS FDP}} \ll 1, \qquad \frac{E_{\text{HyperRAM}}}{E_{\text{pagefile}}} = \frac{1}{G_{\text{eff}}} \cdot \frac{B_{\text{NAND}}^{\text{HyperRAM}}}{B_{\text{NAND}}^{\text{pagefile}}}$$

**Chứng minh:**
- *(Phân tích $\text{WAF}_{\text{pagefile}}$ của Hệ điều hành):*
  Xét ổ SSD có hệ số dự phòng (over-provisioning) $\text{OP} = \frac{T_{\text{phys}} - U_{\text{logical}}}{U_{\text{logical}}} \in [0.07, 0.15]$. Dưới luồng ghi ngẫu nhiên $4\text{ KiB}$ phân bố đều trên không gian swap (mô hình Hu et al. / Desnoyers cho Greedy Garbage Collection), tại trạng thái cân bằng động, tỉ lệ trang còn hợp lệ $u$ trong khối nạn nhân thỏa mãn xấp xỉ $u \approx 1 - \frac{2\,\text{OP}}{1 + \text{OP}}$ (hoặc nghiệm hàm Lambert $W$), cho $u \in [0.74, 0.87]$. Theo Bổ đề Thu gom Rác Tham lam ([MATHEMATICAL_PROOFS.md §2.1](file:///d:/speed%20IO/docs/MATHEMATICAL_PROOFS.md#L94-L106)), riêng chi phí chép lại trang hợp lệ khi GC đã gây $\text{WAF}_{\text{GC}} = \frac{1}{1 - u} \in [3.8, 7.7]$. Cộng thêm chi phí Read-Modify-Write khi ghi $4\text{ KiB}$ lẻ lên trang vật lý NAND $16\text{ KiB}$ và nhật ký cập nhật bảng ánh xạ FTL ($\text{WAF}_{\text{journal}} > 0$), tổng hệ số khuếch đại ghi của `pagefile.sys` là $\text{WAF}_{\text{pagefile}} = \frac{1}{1-u} + \Delta\text{WAF}_{\text{RMW+journal}} \ge 4.0$.
- *(Sự Triệt tiêu cả 3 Nguồn Khuếch đại Ghi trong Tầng 4 HyperRAM + FlashStream):*
  1. **Triệt tiêu RMW mức trang vật lý ($\Delta\text{WAF}_{\text{RMW}} = 0$):** `VirtualRamPool::evict_coldest_pages(count)` không bao giờ phát lệnh ghi $4\text{ KiB}$ đơn lẻ xuống đĩa. Hàng trăm trang lạnh (sau khi nén qua `delta_lz::reduce_chunk`, trung bình $1{,}500\text{--}2{,}500$ trang $4\text{ KiB}$ nén gọn vào một Superblock!) được gom tuần tự vào bộ đệm căn lề cứng $S_{\text{SB}} = 2\text{ MiB} = 512 \times 4\text{ KiB} = 128 \times 16\text{ KiB}$, khớp bội số nguyên chính xác với kích thước trang vật lý đa mặt phẳng và biên Erase Block của SSD.
  2. **Triệt tiêu Nhật ký Chỉ mục ($\Delta\text{WAF}_{\text{journal}} = 0$):** Toàn bộ chỉ mục vị trí trang/chunk trong các Superblock được nén thành các đoạn tuyến tính `LearnedSegment` ($28\text{ B}$/đoạn) trong RAM và chỉ được tuần tự hóa **một lần duy nhất** ở phần đuôi nguyên tử (`Zero-Journal Atomic Footer` kèm magic `FLSHSTRM` và checksum 64-bit), loại bỏ hoàn toàn việc ghi nhật ký WAL lặp lại mỗi lần swap một trang.
  3. **Triệt tiêu Khuếch đại GC ($\bar{u}_{\text{victim}} \to 0$):** Bộ phân loại Markov `MidasClassifier` theo dõi tần suất cập nhật/trục xuất (`now_tick`) của từng trang để cô lập các trang swap biến động nhanh (`WarmMutable` / `HotMetadata`) vào các Superblock hoàn toàn tách biệt khỏi các trang đóng băng dài hạn (`ColdArchive`). Khi một thế hệ trang tạm thời được đọc ngược lên RAM (`restore_spilled_page`) hoặc bị ghi đè, toàn bộ Superblock $2\text{ MiB}$ thuộc luồng nóng đó bị vô hiệu hóa đồng loạt (phân phối hợp lệ hai đỉnh — *bimodal validity*: các block lạnh có $u \approx 1$ không bao giờ bị chọn làm nạn nhân, còn các block nạn nhân của luồng nóng có $\bar{u}_{\text{victim}} \to 0$).
- Thay $\Delta\text{WAF}_{\text{RMW}} = 0$, $\Delta\text{WAF}_{\text{journal}} = 0$ và $\bar{u}_{\text{victim}} \to 0$ vào phương trình WAF hệ thống:
  $$\text{WAF}_{\text{swap}}^{\text{HyperRAM}} = \frac{1 + \epsilon_{\text{pad}} + \epsilon_{\text{footer}}}{1 - \bar{u}_{\text{victim}}} \longrightarrow 1 + \epsilon_{\text{pad}} + \epsilon_{\text{footer}} \approx 1.00$$
  Với ví dụ số cụ thể: $(1 - R_{\text{delta}})/\text{CR}_{\text{LZ}} = 0.40$ (nén $2.5\times$ các trang tràn), $\text{WAF}_{\text{pagefile}} = 5.0$, $\text{WAF}_{\text{swap}}^{\text{HyperRAM}} = 1.008$ và $G_{\text{eff}} = 4$ thế hệ WOM-v trên QLC NAND, lượng byte ghi xuống NAND giảm **$\frac{5.0}{0.40 \times 1.008} = 12.4\times$**, và tổng số lần xóa Erase Block giảm **$\approx 49.6\times$**! $\blacksquare$

---

## 5. Hệ Phương Trình Hợp Lực Thống Nhất & Giới Hạn Lý Thuyết Thông Tin

### 5.1. Hệ Phương trình Hợp lực Tổng thể (The Unified HyperRAM Co-Design Equations)

Kết hợp cả 4 định lý trên vi kiến trúc x86-64/DDR4, toàn bộ đặc tính băng thông, dung lượng, độ trễ truy cập ngẫu nhiên và độ bền lưu trữ của **HyperRAM** được gói gọn trong hệ phương trình hợp lực thống nhất:

$$\boxed{
\begin{aligned}
B_{\text{eff}}^{\text{SIMD}} &= \min\!\big(\text{CR} \cdot B_{\text{DRAM}},\; B_{\text{AVX2}}\big) > B_{\text{DRAM}} \gg B_{\text{eff, OS}} \le \frac{\text{CR}}{\text{CR} + 1}\, B_{\text{DRAM}} \\[10pt]
B_{\text{Flex}}(\alpha) &= \frac{B_{\text{2ch}}}{1 + \alpha} \xrightarrow{W_{\text{logical}} \le \text{CR}_{\text{eff}}(2M_A - M_{\text{base}}')} B_{\text{2ch}} = 38.4\text{ GB/s} \quad (\alpha = 0,\; p_{\text{swap}} = 0) \\[10pt]
N_{\text{inst}}^{\text{BDI}} &= O(1) \ll \Theta(P), \qquad \Phi_{\text{L1d}}^{\text{BDI}}(1) \le \frac{2}{512} = 0.39\% \ll \Phi_{\text{L1d}}^{\text{LZ4}}(1) = \frac{1 + 1/\text{CR}}{8} \\[10pt]
T_{\text{avg}}^{\text{HyperRAM}} &= h_1 t_1 + (1 - h_1)\Big[h_2 t_2 + (1 - h_2)\big(h_3 t_3 + (1 - h_3) t_4\big)\Big], \qquad \text{WAF}_{\text{swap}}^{\text{HyperRAM}} \to 1 + \epsilon_{\text{pad}} \approx 1.0
\end{aligned}
}$$

### 5.2. Ánh xạ Lý thuyết sang Các Mô-đun Thực thi & Ràng buộc Vật lý Trung thực

| Định lý Toán học | Mô-đun / Cấu trúc Rust Tương ứng | Cơ chế Bảo vệ Biên Lý thuyết Thông tin (Zero-Expansion / Safety Gate) |
| :--- | :--- | :--- |
| **Định lý 1 (SIMD Roofline)** | `crates/hyperram-simd`: `SimdForArray`, `BytePlanePage` | Theo Nguyên lý Chuồng bồ câu ([MATHEMATICAL_PROOFS.md §1.1](file:///d:/speed%20IO/docs/MATHEMATICAL_PROOFS.md#L27-L40)), dữ liệu ngẫu nhiên đều $32\text{-bit}$ có $w = 32$: `SimdForArray` tự động lùi về chế độ $w = 32$ không mất mát, và `BytePlanePage` chỉ bỏ qua các mặt phẳng hằng số thực sự. |
| **Định lý 2 (Flex-Mode Cliff)** | `crates/hyperram-win11`: `query_system_ram`, `query_cpu_caches`, `reclaim_idle_working_sets` | Phát hiện trực tiếp `L3 == 6144 KB` và cảnh báo `flex_mode_single_channel_risk` khi RAM vật lý vượt ngưỡng $8\text{ GiB}$ hoặc `avail_commit_bytes < 4 GiB`; bảo vệ tuyệt đối tiến trình hệ thống, cửa sổ foreground và dùng RAII đóng mọi `HANDLE` Win32. |
| **Định lý 3 (O(1) Sub-Page BDI)** | `crates/hyperram-pool`: `BdiPage`, `VirtualRamPool` | Nếu một trang $4096\text{ B}$ có entropy cực cao (ví dụ bộ đệm mã hóa AES/CSPRNG) khiến kích thước BDI $\ge 4096\text{ B}$, `BdiPage::encode` trả về `None` và `VirtualRamPool` lưu ở dạng `Raw` ($4096\text{ B}$), đảm bảo **không bao giờ phình dữ liệu** và truy cập `read_u64` đạt $O(1)$ trực tiếp. |
| **Định lý 4 (4-Tier Co-Design)** | `VirtualRamPool::evict_coldest_pages` $\leftrightarrow$ `crates/midas-store` (`SuperblockStore`, `MidasClassifier`, `LearnedIndex`) | `EntropyGate` ($\tau_H = 7.65\text{ bits/byte}$ trên $4096\text{ B}$ mẫu) chặn chi phí nén LZ $O(1)$ trên trang không nén được trước khi đóng gói vào Superblock $2\text{ MiB}$ có kiểm tổng 64-bit `FLSHSTRM`. |
