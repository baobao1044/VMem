# Cơ Sở Toán Học & Vi Kiến Trúc — HyperRAM v3 & HyperVRAM

> Tài liệu này trình bày đầy đủ các mô hình toán học, chứng minh tối ưu rời rạc / Lagrangian, bất đẳng thức băng thông DRAM–VRAM, giới hạn tập kết hợp L1d VIPT + Định luật Little, biên Pareto Năng lượng–Độ trễ (`EDP`), và mô hình Roofline GPU OpenCL 1.2 của **HyperRAM v3 & HyperVRAM** trên kiến trúc mục tiêu **Intel Core i5-8250U (AVX2+FMA3, không có AVX-512, 12 GiB DDR4 Flex-Mode)** kết hợp song GPU thực tế **`AMD Radeon (TM) 520 (2.00 GiB GDDR5)`** và **`Intel(R) UHD Graphics 620 (UMA)`**.

---

## 1. Mã Hóa Khung Tham Chiếu Độ Rộng Khả Biến Tối Ưu (`VarWidthPforColumn` — Checkbox 1)

### 1.1. Phân Rã Cực Đại Bão Hòa (Saturated-Sentinel PFOR Decomposition)
Trong HyperRAM v2, `SplitPlanePfor` cố định mặt phẳng `8+4` bit ($1.50\text{ B/phần tử}$ + siêu dữ liệu $\approx 2.52\times$ nén), gây lãng phí băng thông DRAM trên các phân phối lệch hẹp kèm ngoại lệ 32-bit thưa (`Dist C`: lõi `4–6 bit` + `0.5%` ngoại lệ `32-bit`).

**`VarWidthPforColumn`** chia cột $N$ số nguyên không dấu `u32` thành các khối $B$ gồm $|B| \le 1024$ phần tử (`1024 = 128 x 8` làn SIMD 32-bit). Đặt $\text{base}_B = \min_{i \in B} x_i$ và độ lệch không âm $\delta_i = x_i - \text{base}_B \ge 0$. Với độ rộng bit ứng viên $b \in \mathcal{W} = \{0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32\}$, đặt ngưỡng bão hòa khe đóng gói:

$$M_b = \begin{cases} 0 & \text{nếu } b = 0, \\ 2^b - 1 & \text{nếu } 1 \le b < 32, \\ 2^{32} - 1 & \text{nếu } b = 32. \end{cases}$$

Mọi phần tử $x_i$ ($i \in \{0, \dots, |B|-1\}$) được phân rã **chính xác tuyệt đối (bit-exact)** thành:

$$x_i = \text{base}_B + s_i + P_i, \qquad s_i = \min(\delta_i, M_b) \in [0, M_b], \qquad P_i = \max(0, \delta_i - M_b)$$

- Các khe đệm cuối khối ($i \in [|B|, 1024)$) luôn gán $s_i = 0$.
- Chỉ các ngoại lệ thưa ($\delta_i > M_b \iff P_i > 0$) mới được lưu vào cấu trúc tách mảng **Struct-of-Arrays (SoA)** `(patch_indices: Vec<u16>, patch_extra_deltas: Vec<u32>)` tốn đúng $2 + 4 = 6\text{ byte/ngoại lệ}$ (loại bỏ hoàn toàn $2\text{ byte}$ căn lề thừa của `struct (u16, u32)` 8-byte).

### 1.2. Hàm Chi Phí Lagrangian & Chứng Minh Điều Kiện Tối Ưu Chọn Độ Rộng $b^*$
Gọi $h[k] = \#\{i \in B : \lceil \log_2(\delta_i + 1) \rceil = k\}$ là biểu đồ tần suất độ rộng bit của khối $B$ ($k \in \{0, \dots, 32\}$), và tổng hậu tố số lượng ngoại lệ tại độ rộng $b$:

$$E(b) = \#\{i \in B : \delta_i > M_b\} = \sum_{k=b+1}^{32} h[k]$$

Bộ chọn độ rộng tối ưu giải bài toán tối thiểu hóa hàm mục tiêu tổng quát hóa (Lagrangian kết hợp dung lượng vật lý DRAM và chi phí giải mã ALU $\lambda_{\text{ALU}}(b)$ quy đổi ra đơn vị byte tương đương):

$$b^* = \arg\min_{\substack{b \in \mathcal{W} \\ E(b) \le E_{\max}}} \mathcal{L}(b), \qquad \mathcal{L}(b) = \underbrace{128 \cdot b}_{\text{packed\_bytes}(b)} + \underbrace{6 \cdot E(b)}_{\text{patch\_bytes}(b)} + \underbrace{\lambda_{\text{ALU}}(b)}_{\text{alu\_cost\_bias}(b)}$$

với ràng buộc mật độ ngoại lệ chuẩn $E_{\max} = \max(2, \lfloor |B|/8 \rfloor) = 128$ (ngăn chặn suy biến vòng lặp vá scalar) và $b = 0$ chỉ chọn khi $\max_{i \in B} \delta_i = 0$ ($0$ byte payload, $0$ ngoại lệ).

**Định lý 1 (Ngưỡng Biên Tách Ngoại Lệ PFOR):**
*Xét hai độ rộng ứng viên liên tiếp $b_1 < b_2$ với $\Delta b = b_2 - b_1 \ge 1$ và bỏ qua chênh lệch nhỏ $\Delta\lambda_{\text{ALU}}$. Độ rộng hẹp $b_1$ có chi phí thấp hơn nghiêm ngặt so với $b_2$ ($\mathcal{L}(b_1) < \mathcal{L}(b_2)$) khi và chỉ khi số lượng phần tử rơi vào dải $(M_{b_1}, M_{b_2}]$ thỏa mãn:*

$$E(b_1) - E(b_2) < \frac{128}{6}\,\Delta b + \frac{\lambda_{\text{ALU}}(b_2) - \lambda_{\text{ALU}}(b_1)}{6} \approx 21.33 \cdot \Delta b$$

*Hệ quả trên `Dist C` (`0.5%` ngoại lệ 32-bit):* Trong một khối $1024$ phần tử có lõi $4\text{ bit}$ và mật độ ngoại lệ $p = 0.005$, kỳ vọng số ngoại lệ trên mỗi khối là $\mathbb{E}[E(4)] = 1024 \times 0.005 = 5.12 \ll 21.33$. Nếu mở rộng từ $b=4$ lên $b=32$ ($\Delta b = 28$), ta tốn thêm $128 \times 28 = 3,584\text{ B}$ chỉ để tiết kiệm $5.12 \times 6 \approx 30.7\text{ B}$ bản vá! Ngay cả so với `SplitPlanePfor` cố định $12\text{ bit}$ ($1,536\text{ B}$ payload), `VarWidthPforColumn` chọn chính xác $b^* = 4$ ($512\text{ B}$ payload $+ 30.7\text{ B}$ patch $+ 20\text{ B}$ header $= 562.7\text{ B/khối}$), nâng tỷ lệ nén từ **`2.52x` lên `6.22x`**!

### 1.3. Tính Đồng Cấu Không Giải Nén & Cắt Tỉa Cực Đại Bão Hòa
1. **Tổng `sum_u64` đồng cấu:**
   $$\sum_{i=0}^{|B|-1} x_i = |B|\cdot \text{base}_B + \sum_{i=0}^{1023} s_i + \sum_{p \in \text{patches}(B)} P_p$$
   - Với $b^* = 0$: thực thi trong $O(1)$ (`|B| * base_B`, đọc $0\text{ B}$ payload).
   - Với $b^* \in \{1, 2, 4, 8\}$: thực thi trực tiếp trên miền nén sub-byte/byte bằng bảng tra thanh ghi AVX2 `vpshufb` (`_mm256_shuffle_epi8`) + `vpsadbw` (`_mm256_sad_epu8`), **không bao giờ mở rộng ra `u32`**.
   - Với $b^* \in \{3, 5, 6, 7, 10, 12, 16\}$: đóng gói chuyển vị 8 làn SIMD (`phần tử 8t + lane` nằm cố định tại làn `lane`), giải nén nội thanh ghi bằng `_mm256_srli_epi32` với **0 lệnh hoán vị chéo làn (`vperm*`)**.
2. **Đếm chọn lọc `count_ge(thr)` với `0` bước sửa ngoại lệ trên dải lõi:**
   Đặt $T = \text{thr} - \text{base}_B$:
   - Nếu $\text{thr} \le \text{base}_B \implies$ trả về $|B|$ ngay lập tức ($O(1)$ ZoneMap hit).
   - Nếu $T > \text{max\_delta}_B \implies$ trả về $0$ ngay lập tức ($O(1)$ ZoneMap prune).
   - Nếu $1 \le T \le M_{b^*}$: mọi phần tử ngoại lệ đều có $\delta_i > M_{b^*} \ge T$ và đã được ghi giá trị cực đại bão hòa $s_i = M_{b^*} \ge T$, nên tự động thỏa mãn $s_i \ge T$; đồng thời các khe đệm cuối khối có $s_i = 0 < 1 \le T$ nên không bao giờ đếm nhầm. Do đó:
     $$\#\{i \in [0, |B|) : x_i \ge \text{thr}\} \equiv \#\{i \in [0, 1024) : s_i \ge T\} \quad (\textbf{0 lần đọc danh sách bản vá!})$$
   - Nếu $T > M_{b^*}$: không một phần tử lõi nào có thể đạt ngưỡng; thuật toán **bỏ qua 100% mảng `payload` đóng gói** và chỉ duyệt danh sách ngoại lệ thưa với điều kiện $P_p \ge T - M_{b^*}$.

---

## 2. Dung Hợp Toán Tử Biên Dịch JIT `W^X` AVX2 (`hyperram-jit-fusion` — Checkbox 2)

### 2.1. Kỷ Luật Trang Thực Thi `W^X` Nghiêm Ngặt & Bảo Toàn Windows x64 ABI
Trình sinh mã máy `X64Assembler` phát trực tiếp tập lệnh x86-64 + tiền tố VEX 3-byte AVX2 theo chu trình 5 bước Win32 `kernel32.dll`:
1. `VirtualAlloc(..., PAGE_READWRITE = 0x04)` ($W=1, X=0$).
2. Phủ toàn bộ vùng trang bằng trap `0xCC` (`INT3`), ghi mã máy và khối hằng số vector căn lề 32-byte định vị tương đối `RIP-relative`.
3. `VirtualProtect(..., PAGE_EXECUTE_READ = 0x20)` ($W=0, X=1$) — kiểm chứng `old_protect == 0x04` và hậu kiểm bằng `VirtualQuery` đảm bảo `protect == 0x20` (tuyệt đối không bao giờ tồn tại trang `PAGE_EXECUTE_READWRITE = 0x40`).
4. `FlushInstructionCache(GetCurrentProcess(), ...)` đồng bộ I-cache với D-cache.
5. Tự động giải phóng qua `VirtualFree(..., 0, MEM_RELEASE)` trong `Drop`.

Toàn bộ kernel JIT chỉ chạm tới các thanh ghi khả biến (volatile) của Microsoft x64 ABI (`rax, rcx, rdx, r8..r11` và `ymm0..ymm5` kèm `vzeroupper`), tận dụng kỹ thuật **đỗ con trỏ vào `xmm3..xmm5`** (`vmovq xmm4, rcx` — tốn 1 chu kỳ, 0 truy cập stack, bảo toàn 100% các thanh ghi `rbx, rsi, rdi, r12..r15` và `xmm6..xmm15`).

### 2.2. Chứng Minh Triệt Tiêu Lưu Lượng DRAM Nhờ Dung Hợp Một Lượt (Single-Pass Fusion)
Xét truy vấn `SELECT group_u8, COUNT(*), SUM(val_u16) WHERE filter_u8 BETWEEN lo AND hi GROUP BY group_u8` ($G \le 64$ nhóm) trên $N$ hàng với độ chọn lọc $\sigma \in (0, 1]$:

- **Mô hình Vật chất hóa Hai lượt (`UnfusedMaterializingBaseline`):**
  - Lượt 1 đọc $N\text{ B}$ cột `filter_u8` và ghi vector chỉ số chọn `Vec<u32>` gồm $\sigma N$ phần tử ($4\sigma N\text{ B}$ ghi + $4\sigma N\text{ B}$ đọc nạp dòng cache Read-For-Ownership trên DDR4).
  - Lượt 2 đọc lại $4\sigma N\text{ B}$ chỉ số `u32` từ DRAM và truy cập gián tiếp `group_u8` ($1\text{ B}$) cùng `val_u16` ($2\text{ B}$). Tổng lưu lượng bộ nhớ xấp xỉ:
    $$V_{\text{unfused}}(\sigma) \approx N \Big(1 + 12\sigma + \big(1 - (1-\sigma)^{64}\big) + 2\big(1 - (1-\sigma)^{32}\big)\Big)\text{ byte}$$
  Tại $\sigma = 0.50$, riêng chi phí cấp phát + ghi + đọc lại vector chỉ số `Vec<u32>` đã tạo ra $12 \times 0.50 N = 6N\text{ B}$ lưu lượng thừa ($1.5\times$ kích thước toàn bảng $4N\text{ B}$)!

- **Mô hình Dung hợp Một lượt (`JitFusedFilterGroupBySum`):**
  - Bảng băm/mảng gom nhóm `counts: [u64; 64]` ($512\text{ B}$) + `sums: [u64; 64]` ($512\text{ B}$) = **$1\text{ KiB}$** nằm cố định 100% trong `32 KiB L1d cache`.
  - Mỗi bước AVX2 đánh giá 32 hàng `filter_u8` bằng hằng số nướng sẵn (`vpsubb` + `vpmaxub` + `vpcmpeqb` $\to$ `vpmovmskb eax`).
  - Khi `eax == 0` (xác suất $(1-\sigma)^{32}$; ví dụ ở $\sigma = 1\%$, $(0.99)^{32} = 72.5\%$ số khối 32 hàng!), lệnh `jz` nhảy qua toàn bộ 32 hàng mà **không chạm tới dòng cache DRAM của `group_u8` hay `val_u16`**. Khi `eax != 0`, vòng lặp phần cứng `tzcnt` + `blsr` cập nhật thẳng vào L1d với **0 byte vật chất hóa trung gian**:
    $$V_{\text{JIT-GB}}(\sigma) = N \Big(1 + 3\big(1 - (1-\sigma)^{32}\big)\Big)\text{ byte}$$

### 2.3. Tích Vô Hướng Có Lọc Phi Rẽ Nhánh Không Bão Hòa (`JitFusedFilterDotI8`)
Cho truy vấn `SELECT COUNT(*), SUM(x_u8 * w_i8) WHERE lo <= filter_u8 <= hi` ($x_i \in [0, 255]$, $w_i \in [-128, 127]$). Lệnh AVX2 `vpmaddubsw(u, s)` tính $u_{2k} s_{2k} + u_{2k+1} s_{2k+1}$ nhưng có **bão hòa có dấu 16-bit** (`[-32768, +32767]`); nếu đưa trực tiếp $u = 255, s = -128$ vào, $255(-128) + 255(-128) = -65280$ sẽ bị cắt cụt sai lệch thành $-32768$!

**Bổ đề Tách Đôi Không Bão Hòa:**
Sau khi áp mặt nạ lọc phi rẽ nhánh $\tilde{x} = \text{vpand}(x, M) \in [0, 255]$, tách $\tilde{x} = x_0 + x_1$ với:

$$x_1 = (\tilde{x} \gg 1) \in [0, 127], \qquad x_0 = \tilde{x} - x_1 \in [0, 128]$$

Với mọi cặp trọng số $w_{2k}, w_{2k+1} \in [-128, 127]$, tổng cặp tích lớn nhất và nhỏ nhất của `vpmaddubsw(x_0, w)` thỏa mãn:

$$\min = 128(-128) + 128(-128) = -32,768 = \text{i16::MIN}, \qquad \max = 128(127) + 128(127) = +32,512 \le \text{i16::MAX}$$

(và tương tự với $x_1 \in [0, 127]$). Nhờ đó `vpmaddubsw(x_0, w)` và `vpmaddubsw(x_1, w)` mở rộng qua `vpmaddwd(..., [1; 16])` sang `i32` là **chính xác tuyệt đối 100% trên toàn miền `[0..255] x [-128..127]`** với **0 lệnh rẽ nhánh phụ thuộc dữ liệu** và **32 phép nhân-cộng có lọc mỗi chu trình SIMD**.

---

## 3. Giới Hạn Tập Kết Hợp L1d VIPT & Định Luật Little cho Tự Tinh Chỉnh AMAC (`AmacAutoTuner` — Checkbox 3)

Trong bài toán truy vết con trỏ phụ thuộc trên không gian nén `CompactBdiArena` vượt quá bộ đệm L3 ($> 6.00\text{ MiB}$), mỗi bước nhảy yêu cầu chuỗi 3 truy cập nối tiếp:
- **Stage 0:** Đọc mục từ `SlotEntry` ($8\text{ B}$).
- **Stage 1:** Đọc thư mục khung nén BDI ($128\text{ B}$).
- **Stage 2:** Đọc và giải nén dòng cache đích ($64\text{ B}$).

### 3.1. Ước Lượng Song Song Mức Bộ Nhớ (MLP) Theo Định Luật Little
Gọi $T_{\text{DRAM}} \approx 88\text{ ns}$ là độ trễ trung bình một lần trượt L3 ra DDR4-2400 (kèm tra cứu TLB) và $T_{\text{CPU}} \approx 9.5\text{ ns}$ là thời gian xử lý ALU + phát lệnh `_mm_prefetch` mỗi tầng của một làn AMAC. Theo **Định luật Little** ($L = \lambda \cdot W$), số lượng yêu cầu bộ nhớ đồng thời cần duy trì để che giấu hoàn toàn độ trễ DRAM bị chặn bởi số bộ đệm điền dòng vật lý trên mỗi nhân ($\text{LFB}_{\text{core}} = 10$ trên vi kiến trúc Skylake/Kaby Lake-R):

$$\text{MLP}_{\text{analytic}} = \min\!\left(\text{LFB}_{\text{core}},\; \frac{T_{\text{DRAM}}}{T_{\text{CPU}}}\right) = \min\!\left(10,\; \frac{88.0}{9.5}\right) \approx 9.26\times$$

### 3.2. Giới Hạn Xung Đột Tập L1d VIPT (Birthday / Poisson Set-Overflow Bound)
Trên Intel Core i5-8250U, mỗi nhân vật lý sở hữu `L1d = 32 KiB`, độ kết hợp $W = 8$ đường (`8-way`), kích thước dòng $64\text{ B} \implies S = \frac{32,768}{64 \times 8} = 64$ tập chỉ mục ảo gắn thẻ vật lý (**VIPT sets**).

Khi AMAC chạy đồng thời $G$ chuỗi con trỏ độc lập, mỗi làn giữ trung bình $c = 3$ dòng cache đã nạp trước đang chờ tiêu thụ trong L1d ($3G$ dòng hoạt động). Dưới phân phối truy cập ngẫu nhiên đều trên $S = 64$ tập VIPT, số dòng AMAC rơi vào cùng một tập tuân theo xấp xỉ $\text{Poisson}(\mu)$ với $\mu = \frac{3G}{S}$. Nếu $\mu$ tiến gần $W = 8$, hiện tượng **tự trục xuất sớm (self-eviction)** sẽ đẩy dòng vừa được `_mm_prefetch` ở Stage 0/1 ra khỏi L1d trước khi vòng lặp quay lại Stage 2!

Để giữ xác suất tràn đường kết hợp $\Pr[\text{Poisson}(\mu) > W] < 10^{-3}$ (tương ứng giữ tải kỳ vọng $\mu \le \frac{W}{4} = 2$ dòng/tập trên nền dữ liệu stack/metadata):

$$3G \le S \cdot \frac{W}{4} = 64 \times 2 = 128 \implies G_{\text{VIPT}} \le \left\lfloor \frac{128}{3} \right\rfloor = 42$$

Kết hợp đồng thời giới hạn hàng đợi MSHR/LFB qua đường ống 3 tầng ($\approx \frac{1}{2}\text{–}\frac{2}{3}$ số làn đang chờ phản hồi bộ nhớ $\implies G_{\text{MSHR}} \le 2 \cdot \text{LFB}_{\text{core}} = 20$), cận trên giải tích quy về lưới lũy thừa hai là $G_{\max,\text{analytic}} = 16$, được tinh chỉnh thực nghiệm bằng phép quét nhanh $\le 15\text{ ms}$ trên toàn lưới 24 điểm $G \in \{1, 2, 4, 8, 16, 32\} \times T \in \{1, 2, 4, 8\}$.

---

## 4. Biên Pareto Năng Lượng–Độ Trễ (`EDP`) & Lý Thuyết Ski-Rental 2-Cạnh Tranh (`EnergyAwareScheduler` — Checkbox 4)

### 4.1. Chứng Minh Điểm Tối Thiểu `EDP` Luôn Nằm Trên Biên Pareto 2 Chiều `(T, E_pkg)`
Với mỗi điểm cấu hình $p = (c, k) \in \mathcal{C} \times \{1, 2, 4, 8\}$ (định dạng nén $c$, số luồng $k$), bộ đo phần cứng Intel RAPL (`RAPL_Package0_DRAM`, `PP0`, `PKG`) thu thập vector dương $(T(p), E_{\text{pkg}}(p)) \in \mathbb{R}_{>0}^2$.

- Điểm $p_1$ **trội Pareto (Pareto-dominates)** điểm $p_2$ ($p_1 \prec p_2$) nếu $T(p_1) \le T(p_2)$, $E_{\text{pkg}}(p_1) \le E_{\text{pkg}}(p_2)$ và có ít nhất một bất đẳng thức nghiêm ngặt. Tập các điểm không bị trội tạo thành **biên Pareto** $\mathcal{P}$.
- Xét tích Năng lượng–Độ trễ (**Energy-Delay Product**):
  $$\text{EDP}(p) = E_{\text{pkg}}(p) \cdot T(p) \quad (\text{đơn vị: } \text{J}\cdot\text{s})$$

**Định lý 2 (Tính Tương Thích Pareto của `MinEdp`):**
*Mọi nghiệm tối ưu toàn cục $p^* \in \arg\min_{p} \text{EDP}(p)$ bắt buộc phải thuộc biên Pareto $\mathcal{P}$.*
*Chứng minh:* Giả sử phản chứng $p^* \notin \mathcal{P}$. Khi đó tồn tại $q$ sao cho $q \prec p^*$, tức $T(q) \le T(p^*)$ và $E_{\text{pkg}}(q) \le E_{\text{pkg}}(p^*)$ với ít nhất một dấu $<$ nghiêm ngặt. Vì $T(p) > 0$ và $E_{\text{pkg}}(p) > 0$ với mọi $p$, nhân hai vế dương ta được $E_{\text{pkg}}(q)\cdot T(q) < E_{\text{pkg}}(p^*)\cdot T(p^*)$, mâu thuẫn với tính cực tiểu của $p^*$! $\blacksquare$

**Giải thích Vật lý Bán dẫn CMOS + DDR4 trên CPU di động 15W (`i5-8250U`, 4 nhân thực / 8 luồng SMT):**
Tổng năng lượng tiêu thụ cho một truy vấn là $E_{\text{pkg}}(k) = \big(P_{\text{leak}} + k_{\text{eff}}\cdot C V(f)^2 f + P_{\text{DRAM}}(\text{BW})\big) \cdot T(k)$:
- Khi tăng từ `1T` $\to$ `4T` (4 nhân vật lý thực), thời gian $T(k)$ giảm mạnh ($\sim 3\text{–}5.7\times$) nên phần năng lượng rò tĩnh $P_{\text{leak}} \cdot T(k)$ và năng lượng uncore giảm mạnh $\implies$ trên tải `FullSum`, **`SplitPlane8_4 (4T)` đạt cực tiểu `MinEnergy` (`3.076 mJ`, `0.1833 J/GB`) và `MinEdp` (`0.8894 uJ*s`, công suất `10.64 W`)**.
- Khi tăng từ `4T` $\to$ `8T` (bật 2 luồng SMT trên cùng nhân vật lý), tốc độ quét `FullSum` tăng nhẹ từ `58.02 GB/s` lên `63.23 GB/s` nhưng xung nhịp/điện áp tổng và tranh chấp cổng thực thi đẩy công suất gói `PKG` từ `10.64 W` lên `14.53 W` (`3.854 mJ`) $\implies$ **`8T` thắng `MaxThroughput` nhưng tiêu tốn nhiều Joule hơn `4T`**; trong khi trên tải lọc chọn lọc `SelectiveCountGe`, `SplitPlane8_4 (4T)` đạt `MaxThroughput` (`0.375 ms`) còn `BitSliceBsi (8T)` đạt cực tiểu `MinEnergy` & `MinEdp` (`4.292 mJ`, `1.6460 uJ*s`). Nhờ đó bộ lập lịch tách bạch chính xác các điểm vận hành theo mục tiêu!

### 4.2. Thuật Toán Trực Tuyến Ski-Rental 2-Cạnh Tranh Chống Dao Động (Anti-Thrashing)
Gọi $\Phi(p)$ là chi phí mục tiêu mỗi kỷ nguyên (theo `MaxThroughput`, `MinEnergy`, `MinEdp`, hoặc hàm phạt tỷ lệ vượt ngưỡng `SlaBounded`) và $\Phi_{\text{switch}}(p_{\text{cur}} \to p) > 0$ là chi phí chuyển đổi định dạng/luồng. Tại mỗi kỷ nguyên $t$, bộ lập lịch cập nhật độ hối tiếc tích lũy với hệ số suy giảm $\alpha \in (0, 1]$:

$$R_t[p] = \max\!\Big(0,\; \alpha \cdot R_{t-1}[p] + \big(\Phi_t(p_{\text{cur}}) - \Phi_t(p)\big)\Big)$$

và chỉ chuyển sang cấu hình $p^*$ khi $R_t[p^*] \ge (1 + \gamma)\,\Phi_{\text{switch}}(p_{\text{cur}} \to p^*)$:
- Với $\gamma = 0, \alpha = 1$: nếu chuỗi tải kéo dài $L$ kỷ nguyên không biết trước với mức tiết kiệm $\Delta = \Phi(p_{\text{cur}}) - \Phi(p^*) > 0$, thuật toán chuyển tại $t_0 = \lceil \Phi_{\text{switch}} / \Delta \rceil$. Khi $L < t_0$, $\text{ALG} = \text{OPT}$; khi $L \ge t_0$, $\frac{\text{ALG}}{\text{OPT}} \le \frac{t_0 \Delta + \Phi_{\text{switch}} + (L - t_0)\Phi(p^*)}{\Phi_{\text{switch}} + L\Phi(p^*)} \le 2$, đảm bảo **tính 2-cạnh tranh chặt** với mọi chân trời $L$.
- Với $\gamma = 0.25, \alpha = 0.95$: dưới tải đối kháng đảo chiều liên tục mỗi kỷ nguyên (`Selective <-> FullSum`), độ hối tiếc dương ở kỷ nguyên chẵn bị triệt tiêu ở kỷ nguyên lẻ và không bao giờ vượt rào cản $1.25\,\Phi_{\text{switch}}$, giảm số lần chuyển đổi từ `23` lần (greedy không trạng thái) xuống **`0` lần**!

---

## 5. So Sánh Giải Tích: FAISS `PQ-ADC` / `IVF-SQ8` Với Cắt Tỉa Mặt Phẳng Tách Hai Tầng (`HyperVectorV3` — Checkbox 6)

### 5.1. Trần Sai Số Lượng Tử Hóa Của FAISS `PQ-ADC` và `IVF-SQ8`
- **FAISS `IndexPQ` (`ADC`):** Chia vector $\mathbf{x} \in \mathbb{R}^D$ thành $M$ không gian con chiều $d_{\text{sub}} = D/M$, lượng tử hóa mỗi không gian con bằng từ điển $K = 256$ tâm $\mathbf{C}^{(m)}_{u_m}$ ($1\text{ B/không gian con}$). Khoảng cách bất đối xứng $\hat{d}(\mathbf{q}, \mathbf{x}) = \sum_{m=1}^M \text{LUT}_m[u_m]$ chỉ cần $M$ phép cộng bảng tra trong L1d (tốc độ rất cao và nén $21.33\times$), nhưng phương sai sai số tái tạo $\|\mathbf{x} - \hat{\mathbf{x}}_{\text{PQ}}\|_2^2 = \sum_{m=1}^M \|\mathbf{x}^{(m)} - \mathbf{C}^{(m)}_{u_m}\|_2^2$ lớn trên các phân phối dị hướng (anisotropic), làm `Recall@10` sụt xuống `0.19–0.25`.
- **FAISS `IndexIVFScalarQuantizer` (`IVF-SQ8`):** Lượng tử hóa phần dư $\mathbf{r}_i = \mathbf{x}_i - \mathbf{c}_{\pi(i)}$ bằng 8-bit mỗi chiều ($1.0\text{ B/dim}$). Tuy đạt QPS rất cao ở $n_{\text{probe}} = 1$, sai số lượng tử hóa 8-bit tạo ra một **trần Recall cứng** ($\text{Recall@10} \le 0.9819\text{–}0.9869$ ngay cả khi quét cạn $n_{\text{probe}} = n_{\text{list}} = 64$ toàn bộ cơ sở dữ liệu!).

### 5.2. Cơ Chế Tách Mặt Phẳng Phần Dư `8+4` / `4+4` Không Thiên Lệch Của `HyperVectorV3`
Trong mỗi ô Voronoi của `HyperVectorV3`, phần dư $\mathbf{r}_i = \mathbf{x}_i - \mathbf{c}_{\pi(i)}$ được chuẩn hóa theo từng vector $(z_i, s_i)$ sang số nguyên 12-bit (`Split 8+4`: $q_{i,d} = 256 H_{i,d} + L_{i,d} \in [0, 4095]$ với $H_{i,d} \in [0, 15], L_{i,d} \in [0, 255]$) hoặc 8-bit (`Split 4+4`: $q_{i,d} = 16 H_{i,d} + L_{i,d} \in [0, 255]$) và lưu trong **hai vùng bộ nhớ tách rời vật lý** `high_plane` ($0.5\text{ B/dim}$) và `low_plane` ($1.0\text{ B/dim}$ hoặc $0.5\text{ B/dim}$):

1. **Stage 2 — Quét Thô Mặt Phẳng Cao `0.5 B/dim` Không Thiên Lệch (`vpmaddubsw`):**
   Thay vì giả định $L_{i,d} = 0$ (gây thiên lệch âm có hệ thống khi nhân với truy vấn có dấu $\hat{\mathbf{q}} \in \mathbb{Z}_8^D$), `HyperVectorV3` thay $L_{i,d}$ bằng kỳ vọng trung tâm $\bar{L} = \frac{M_{\text{low}}}{2}$ ($127.5$ cho `8+4`, $7.5$ cho `4+4`):
   $$\langle \mathbf{q}, \mathbf{r}_i \rangle \approx z_i \sum_{d=1}^D q_d + s_i s_q \!\left( M_{\text{high}} \underbrace{\sum_{d=1}^D H_{i,d} \hat{q}_d}_{\text{AVX2 } \texttt{vpmaddubsw}} + \bar{L} \sum_{d=1}^D \hat{q}_d \right)$$
   Vì $\sum_{d} \hat{q}_d$ chỉ tính **1 lần duy nhất cho mỗi truy vấn**, Stage 2 chỉ đọc đúng $64\text{ B/vector}$ (`D=128`) từ `high_plane` để chọn danh sách rút gọn Top-$R$ (`shortlist_rerank`).
2. **Stage 3 — Tinh Chỉnh Mặt Phẳng Thấp Trên Đúng $R$ Ứng Viên Sống Sót:**
   Chỉ đọc `low_plane` cho $R \ll N_{\text{scanned}}$ ứng viên đứng đầu, cắt bỏ **$59.0\% \to 96.1\%$ lưu lượng DRAM của mặt phẳng thấp**, đồng thời khôi phục độ chính xác 12-bit đầy đủ để chạm **`Recall@10 = 0.9994–1.0000`** (vượt qua trần bão hòa của `FaissIvfSq8` với tốc độ nhanh hơn **`8.63x–18.56x`** ở vùng Iso-Recall $\ge 0.99$!).

---

## 6. Mô Hình Roofline GPU VRAM Cho Fused `INT4` GEMV & `KV-Cache` Flash-Decoding (`HyperVRAM` — Checkbox 7)

### 6.1. Định Dạng Lượng Tử Hóa Nhóm 32 Bất Đối Xứng Hai Tầng (`Group32Int4Tensor`)
Một hàng/trang gồm các nhóm $G = 32$ trọng số `f32` được nén thành:
- `packed_q4`: $32 \times 4\text{ bit} = 16\text{ B}$ (`uint4` nạp nguyên khối 128-bit trên GPU).
- `packed_meta`: `u16` đóng gói `(scale_q8: u8, min_q8: u8)` = $2\text{ B/nhóm}$.
- `super_params`: `float2 (s_min, s_step)` cho mỗi siêu khối ($K = 4096 \implies 128$ nhóm hoặc trang KV $256$ token) = $8\text{ B/siêu khối}$.

Dung lượng vật lý trên mỗi phần tử là:

$$\text{Bytes/elem} = \frac{16 + 2}{32} + \frac{8}{4096} = 0.5625 + 0.00195 = \mathbf{0.5645\text{ B/elem}} \implies \text{Tỷ lệ nén VRAM} = \frac{4.0}{0.5645} = \mathbf{7.09\times\text{–}7.11\times}$$

### 6.2. Phân Tích Roofline: `GPU FP32` vs `Unfused Dequant+GEMV` vs `HyperVRAM Fused INT4`
Xét phép nhân ma trận–vector pha giải mã LLM ($\mathbf{y} = \mathbf{W}\mathbf{x}$, $\mathbf{W} \in \mathbb{R}^{M \times K}$, tổng số phép toán hữu ích $2MK\text{ FLOPs}$):

| Phương thức thực thi trên GPU | Lưu lượng VRAM vật lý / phần tử | Cường độ số học $\text{AI}$ ($\text{FLOP/B}$) | Đỉnh VRAM cho $\mathbf{W}_{2048 \times 4096}$ |
| :--- | :---: | :---: | :---: |
| **`GPU FP32 GEMV`** | $4.000\text{ B}$ (đọc $\mathbf{W}_{\text{FP32}}$) | $2 / 4.000 = \mathbf{0.50\text{ FLOP/B}}$ | $32.023\text{ MiB}$ |
| **`GPU Unfused Dequant + GEMV`** | $0.565 + 4.000\text{ (ghi)} + 4.000\text{ (đọc)} = \mathbf{8.565\text{ B}}$ | $2 / 8.565 = \mathbf{0.23\text{ FLOP/B}}$ | $36.539\text{ MiB}$ (**tệ hơn cả FP32!**) |
| **`HyperVRAM Fused INT4 In-Register`** | **$0.565\text{ B}$** (chỉ đọc `INT4` vào thanh ghi) | $2 / 0.565 = \mathbf{3.54\text{ FLOP/B}}$ | **$4.539\text{ MiB}$ (giảm $7.06\times$)** |

**Khai triển Đại số Nhân Tử Hóa Trong `__local` SRAM (`gemv_int4_fused_kernel`):**
Thay vì thực hiện $32$ phép `mad(q_j, g_scale, g_min)` rồi mới nhân với $x_j$ ($64$ phép FP32 FMA mỗi nhóm), HyperVRAM đưa thừa số chung $(s_g, m_g)$ ra ngoài nhóm 32 phần tử:

$$\sum_{j=0}^{31} (s_g q_j + m_g) x_j = s_g \sum_{j=0}^{31} q_j x_j + m_g \underbrace{\sum_{j=0}^{31} x_j}_{\texttt{x\_gsum[lane]}}$$

trong đó `x_tile[1024]` và tổng nhóm `x_gsum[32]` được tính 1 lần trong bộ nhớ `__local` chia sẻ cho 4 hàng cùng workgroup!

**Giải thích Vi kiến trúc Hai Hiện tượng Thực nghiệm Đối lập trên Song GPU:**
1. **Trên `Intel(R) UHD Graphics 620` (24 EU, bộ nhớ hợp nhất UMA chia sẻ DDR4 với CPU, băng thông thực tế ~16.3 GB/s):** Kernel `FP32 GEMV` bị nghẽn hoàn toàn bởi băng thông UMA (`16.29 GB/s`). Nhờ nâng cường độ số học lên $7.09\times$ và có 24 EU dồi dào ALU, `HyperVRAM Fused INT4` giảm lưu lượng UMA xuống chỉ còn `4.19 GB/s` vật lý nhưng đạt **`29.59 GB/s` băng thông FP32 tương đương (`1.82x` nhanh hơn `GPU FP32` và `6.24x` nhanh hơn `GPU Unfused`)**!
2. **Trên `AMD Radeon (TM) 520` (Kiến trúc GCN 1.0 Hainan rời, `2.00 GiB GDDR5` @ `~30 GB/s`, nhưng chỉ có `5 Compute Units = 320 ALU`):** Băng thông GDDR5 riêng đạt tới `30.07 GB/s` trong khi số lượng ALU giải nén bit-shift (`>> 4, 8, ..., 28` + `& 0xF` + ép kiểu `uint -> float`) trên 5 CU chạm đúng **điểm gãy ALU Roofline** ở `~30.03 GB/s` logical (`1.1182 ms` Fused INT4 $\approx$ `1.1165 ms` FP32 = **`1.00x` hòa tốc độ với FP32**, nhanh hơn **`5.28x` so với `GPU Unfused`** và **`2.21x` so với `CPU AVX2`**, đồng thời giải phóng **`85.8%` dung lượng GDDR5 VRAM** từ `32.02 MiB` xuống `4.54 MiB`!).

### 6.3. Giải Mã Trực Tuyến Hai Lượt Trên `KV-Cache` Nén (`flash_decode_kv_int4_kernel`)
Với mỗi đầu truy vấn $h_q$ (ánh xạ sang đầu khóa/giá trị $h_{kv} = \lfloor h_q / r_{\text{GQA}} \rfloor$), kernel duyệt chuỗi ngữ cảnh $L_{\text{seq}}$ theo từng lát $B_t = 1024$ token trong `__local float scores[1024]`:
- **Lượt 1 (Chấm điểm nội thanh ghi):** Giải nén `K_q4` trực tiếp trong thanh ghi, tính $s_i = \frac{1}{\sqrt{d}} \langle \mathbf{q}_{h_q}, \hat{\mathbf{k}}_{h_{kv}, t_0 + i} \rangle$ sử dụng tổng nhóm `q_gsum` tiền tính sẵn.
- **Cập nhật Online Softmax ổn định số học:**
  $$m_{\text{new}} = \max\!\big(m_{\text{prev}},\, \max_{i} s_i\big), \qquad \alpha = e^{m_{\text{prev}} - m_{\text{new}}}, \qquad p_i = e^{s_i - m_{\text{new}}}, \qquad \ell_{\text{new}} = \alpha \ell_{\text{prev}} + \sum_{i} p_i$$
- **Lượt 2 (Tích lũy Vector Giá trị nén):** Giải nén từng từ 32-bit của `V_q4` (8 chiều `INT4`/lần đọc) ngay trong thanh ghi:
  $$\mathbf{o}_{h_q} \leftarrow \alpha\,\mathbf{o}_{h_q} + \sum_{i=0}^{B_t - 1} p_i\,\text{dequant\_reg}\!\big(\mathbf{V}^{\text{q4}}_{h_{kv}, t_0 + i}\big), \qquad \text{kết thúc: } \hat{\mathbf{o}}_{h_q} = \frac{\mathbf{o}_{h_q}}{\ell_{\text{final}}}$$

Toàn bộ quá trình **không bao giờ vật chất hóa bất kỳ ma trận `K` hay `V` FP32 nào trong VRAM**, giữ độ tương đồng Cosine `0.999973–0.999986`, tăng tốc Flash-Decoding trên `Radeon 520` lên **`2.16x` (MHA `seq=2048`) và `1.87x` (GQA `seq=4096`)**, và mở rộng độ dài ngữ cảnh tối đa của mô hình LLM 32 tầng trên `2.00 GiB` VRAM của `Radeon 520` lên gấp **`7.11x`** (từ `4,096` token lên **`29,114` token** cho MHA 16-head, và từ `16,384` token lên **`116,457` token** cho GQA 4-KV-head)!
