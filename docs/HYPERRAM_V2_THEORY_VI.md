# Cơ Sở Toán Học & Vi Kiến Trúc — HyperRAM v2

> Tài liệu này trình bày cơ sở toán học, cấu trúc dữ liệu nội thanh ghi AVX2, mô hình chi phí trực tuyến 2-cạnh tranh (Ski-Rental) và kiến trúc biên dịch JIT `W^X` của **HyperRAM v2** trên phần cứng mục tiêu x86-64 AVX2 (không có AVX-512, bộ nhớ DDR4 kênh đôi/Flex-Mode).

---

## 1. Đại Số Tách Mặt Phẳng Không Giải Nén (`SplitPlanePfor 8+4`)

### 1.1. Phân rã Đồng cấu (Homomorphic Decomposition)
Với mỗi khối 256 phần tử $x_i \in \mathbb{N}_{32}$ trong `SplitPlanePfor`, giá trị được biểu diễn theo mô hình Patched Frame-of-Reference:

$$x_i = B + 256 \cdot H_i + L_i + \Delta^{\text{patch}}_i$$

trong đó:
- $B \in \mathbb{N}_{32}$ là giá trị nền (base) của khối 256 phần tử.
- $H_i \in \{0, \dots, 15\}$ là nibble cao 4-bit, đóng gói **tách biệt vật lý** trong mặt phẳng `high_nibbles` ($128\text{ B} / 256\text{ phần tử} = 0.5\text{ B/elem}$).
- $L_i \in \{0, \dots, 255\}$ là byte thấp 8-bit, lưu liên tiếp trong mặt phẳng `low_bytes` ($256\text{ B} / 256\text{ phần tử} = 1.0\text{ B/elem}$).
- $\Delta^{\text{patch}}_i$ là danh sách ngoại lệ thưa (sparse patches) cho các giá trị vượt quá 12-bit ($> 4095$), giúp tránh làm phình toàn bộ khối lên 32-bit như các bộ mã hóa FoR thuần túy.

### 1.2. Tính Tổng Đồng cấu Không Giải Nén (`vpsadbw`)
Nhờ tính tuyến tính của phép cộng:

$$\sum_{i=0}^{255} x_i = 256 \cdot B + 256 \sum_{i=0}^{255} H_i + \sum_{i=0}^{255} L_i + \sum_{j \in \text{patches}} \Delta^{\text{patch}}_j$$

Trên AVX2, lệnh `vpsadbw` (`_mm256_sad_epu8`) cộng 32 byte không dấu thành 4 tổng 64-bit chỉ trong 1 chu kỳ/độ trễ thấp mà **không cần giải nén ra `u32`**. Khi cờ siêu dữ liệu `all_high_zero == true` (tức $\forall i, H_i = 0$), CPU bỏ qua hoàn toàn việc đọc mặt phẳng `high_nibbles` từ DRAM.

### 1.3. Cắt Tỉa Mặt Phẳng Cao (`High-Plane Pruning`) cho Truy Vấn Chọn Lọc
Xét vị từ $x_i \ge T$ trên khối có nền $B$. Đặt $T_\Delta = T - B = 256 \cdot T_H + T_L$ (với $T_H \in \{0,\dots,15\}, T_L \in \{0,\dots,255\}$):
- Nếu $H_i > T_H \implies x_i \ge T$ (**Chắc chắn thỏa**, không cần đọc `low_bytes`).
- Nếu $H_i < T_H \implies x_i < T$ (**Chắc chắn loại**, không cần đọc `low_bytes`).
- Chỉ khi $H_i = T_H$ mới kiểm tra $L_i \ge T_L$ trong `low_bytes`.

Với các truy vấn chọn lọc thấp (ví dụ 0.5%–1% đuôi SLA), chỉ một phần nhỏ các vector con 32-byte của `low_bytes` bị chạm tới trong DRAM.

---

## 2. Tích Vô Hướng Lượng Tử Hóa Tách Mặt Phẳng (`vpmaddubsw`)

Trong `QuantizedVectorStore` (`4-bit` và `8+4-bit`), mỗi vector nhúng $v \in \mathbb{R}^d$ được lượng tử hóa tuyến tính với hệ số tỷ lệ $s_v$ và điểm không $z_v$. Phép tích vô hướng với vector truy vấn $q$ đã lượng tử hóa `i8` được thực hiện trực tiếp bằng lệnh AVX2 `vpmaddubsw` (`_mm256_maddubs_epi16`, nhân không dấu $\times$ có dấu và cộng cặp 16-bit) và `vpmaddwd`:

- **Chế độ `4-bit` ($0.5\text{ B/dim}$):** Giảm $8\times$ dung lượng DRAM so với `FP32`, đạt băng thông hiệu dụng cực cao cho bước lọc ứng viên sơ bộ.
- **Chế độ `8+4-bit` ($1.5\text{ B/dim}$, `top_k_pruned_12bit`):** Tách 8-bit cao và 4-bit thấp thành hai mặt phẳng độc lập. Pha 1 chỉ quét mặt phẳng 8-bit để chọn Top-$M$ ứng viên (ví dụ $M = 128$), Pha 2 chỉ đọc mặt phẳng 4-bit bổ sung trên đúng $M$ ứng viên đó để đạt **Recall@10 = 1.000** so với `FP32` chính xác.

---

## 3. Biên Dịch JIT `W^X` x86-64 AVX2 (`hyperram-jit`)

`hyperram-jit` sinh mã máy x86-64 + VEX 3-byte AVX2 trực tiếp tại runtime cho Windows x64 ABI:
1. **Kỷ luật bộ nhớ `W^X` nghiêm ngặt:** Cấp phát trang `PAGE_READWRITE` (`0x04`, $W=1, X=0$), ghi mã máy và hằng số vector căn lề 32-byte, sau đó chuyển đổi trạng thái sang `PAGE_EXECUTE_READ` (`0x20`, $W=0, X=1$) qua `VirtualProtect` + `FlushInstructionCache`. Tuyệt đối không bao giờ tồn tại trang `RWX` (`PAGE_EXECUTE_READWRITE`).
2. **Tuân thủ Microsoft x64 ABI:** Chỉ sử dụng các thanh ghi khả biến (`rax, rcx, rdx, r8..r11` và `ymm0..ymm5`) + `vzeroupper`, không làm sai lệch `xmm6..xmm15` hay thanh ghi không khả biến.
3. **Chuyên biệt hóa truy vấn:** Nướng trực tiếp các ngưỡng $T_H, T_L$, hệ số nhân `scale_a`, hằng số `add_c` vào vùng hằng số RIP-relative, loại bỏ nhánh kiểm tra biên thừa khi $L_{\text{lo}} = 0$ hoặc $L_{\text{hi}} = 255$ và phát lệnh `vptest` + `jz` để bỏ qua dòng cache `low_bytes` từ DRAM.

---

## 4. Tìm Kiếm Con Trỏ Phụ Thuộc AMAC & Đồng Thời 64-Shard CoW

### 4.1. Chuỗi Truy Cập Bộ Nhớ Bất Đồng Bộ 3 Tầng (AMAC)
Trong bài toán truy vết con trỏ phụ thuộc (dependent pointer-chasing) trên `CompactBdiArena` ($16,384$ trang = $64\text{ MiB}$, vượt xa L3 $6\text{ MiB}$), mỗi bước cần 3 lần truy cập phụ thuộc: đọc slot $\to$ đọc thư mục BDI 128B $\to$ giải nén dòng cache 64B. Thực thi tuần tự chịu toàn bộ độ trễ DRAM (~112–226 ns).

**AMAC** xen kẽ đồng thời $G \in \{8, 16\}$ chuỗi độc lập theo máy trạng thái 3 tầng (`Stage 0 -> Stage 1 -> Stage 2`) kết hợp `_mm_prefetch(..., _MM_HINT_T0)`, lấp đầy bộ đệm điền dòng (LFB - Line Fill Buffers) để khai thác song song mức bộ nhớ (MLP), giảm độ trễ hiệu dụng xuống dưới cả `Raw Vec<u64>` tuần tự.

### 4.2. Phân Mảnh 64-Shard `ConcurrentRamPool`
`ConcurrentRamPool` chia không gian trang thành 64 shard độc lập căn lề 128-byte (tránh false sharing) bảo vệ bởi `RwLock<VirtualRamPool>`, cho phép đọc song song không khóa giữa các luồng đọc và tách trang Copy-on-Write (`CoW detach`) cục bộ trong từng shard.

---

## 5. Mô Hình Chi Phí 4 Thành Phần & Bộ Điều Khiển Ski-Rental 2-Cạnh Tranh

`hyperram-adaptive` tự hiệu chỉnh tham số phần cứng (`HardwareCostParams::calibrate`) trong $\sim 3\text{–}15\text{ ms}$ và đánh giá mọi định dạng lưu trữ $c \in \{\text{RawU32}, \text{NarrowU8}, \text{NarrowU16}, \text{FastLanes}, \text{SplitPlane8\_4}, \text{BitSlice}, \text{BdiRandom4K}, \text{FlashStreamCold}\}$ theo phương trình:

$$T_{\text{total}}(c) = T_{\text{memory}}(c) + T_{\text{compute}}(c) + T_{\text{metadata}}(c) + T_{\text{migration}}(c_{\text{cur}} \to c)$$

Bộ điều khiển `AdaptiveBlockController` tích lũy độ hối tiếc suy giảm theo hàm mũ:

$$\text{regret}_t[c] = \max\Big(0,\; \big(\text{regret}_{t-1}[c] + T_{\text{exec}}(c_{\text{cur}}) - T_{\text{exec}}(c)\big) \cdot \text{decay}\Big)$$

Chuyển đổi định dạng $c_{\text{cur}} \to c^\star$ **chỉ xảy ra khi**:

$$\text{regret}_t[c^\star] \ge (1 + \gamma) \cdot T_{\text{migration}}(c_{\text{cur}} \to c^\star)$$

(hoặc xả khẩn cấp sang `FlashStreamCold` khi áp lực RAM $\text{ram\_pressure\_ratio} > 0.90$). Cơ chế trễ $(1 + \gamma)$ triệt tiêu hiện tượng dao động qua lại (ping-pong thrashing) dưới tải xen kẽ đối kháng, đồng thời đảm bảo tính 2-cạnh tranh (total cost $\le 2 \cdot \text{OPT}$).
