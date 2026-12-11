# VMem: Triệt Tiêu Thuế Vật Chất Hóa Trung Gian và Lệch Cỡ Hạt Xuyên Suốt DRAM, VRAM Song GPU và Bộ Nhớ Flash QLC NAND

**Bùi Gia Bảo (`Bui Gia Bao` / `@baobao1044`)**  
*Nghiên cứu Độc lập về Hệ thống Máy tính & Vi kiến trúc*  
GitHub: [`https://github.com/baobao1044/VMem`](https://github.com/baobao1044/VMem) | Liên hệ: `baobgg1@gmail.com` (`@baobao1044`)  
*Phiên bản 3.0.0 — Tháng 12 năm 2026*  
*Bản Tiếng Anh Quốc tế (Flagship English Edition): [`PAPER.md`](PAPER.md)*

---

## Tóm tắt (Abstract)

Các phân hệ bộ nhớ và lưu trữ hiện đại thường coi nén dữ liệu như một bộ lọc tiết kiệm dung lượng tách rời, bị ép buộc phục vụ một giao ước thực thi không nén ở tầng dưới: hệ điều hành giải nén trang `4 KiB` từ vùng DRAM nén sang một khung trang DRAM chưa nén khác trước khi CPU đọc; các runtime suy luận AI lượng tử hóa trên GPU thường xuyên vật chất hóa ma trận trọng số hoặc `KV-Cache` từ `INT4` ra bộ đệm tạm `FP16`/`FP32` trong VRAM trước khi gọi nhân ma trận–vector; và các hệ thống lưu trữ khử trùng lặp ghi trực tiếp các khối nén có độ dài biến thiên xuống các trang flash `4 KiB` không phân tách vòng đời. Trong công trình này, chúng tôi chứng minh bằng toán học hình thức và kiểm chứng thực nghiệm trực tiếp trên phần cứng phổ thông rằng **cả ba thiết kế trên đều mắc chung một căn bệnh kiến trúc duy nhất — *Thuế Vật Chất Hóa Trung Gian và Lệch Cỡ Hạt (The Intermediate-Materialization and Granularity-Mismatch Tax)*** — biến nén dữ liệu thành *sự suy thoái nghiêm trọng về băng thông, năng lượng tiêu thụ, độ trễ đuôi và tuổi thọ chip nhớ Flash*.

Chúng tôi giới thiệu **VMem (*Virtual Memory*)**, một hệ sinh thái hệ thống hợp nhất gồm **23 crate** viết hoàn toàn bằng **100% Rust chuẩn (`std` only, `0` thư viện phụ thuộc ngoài từ `crates.io`)**, đồng thiết kế từ thanh ghi vector SIMD của CPU, thanh ghi vector VGPR trên Song GPU OpenCL, bộ điều khiển DRAM Asymmetric Flex-Mode, trình quản lý tập làm việc Windows 11 cho tới vật lý ô nhớ điện áp QLC NAND xoay quanh một bất biến duy nhất: **biểu diễn nén luôn là toán hạng đại số hạng nhất cho tới đúng chu kỳ tiêu thụ trong thanh ghi hoặc đúng biên khối xóa tuần tự trên Flash**. Xuyên suốt ba phân hệ — **`HyperRAM`** (đại số đồng cấu nội thanh ghi AVX2 & bộ nhớ ảo truy cập ngẫu nhiên dưới trang), **`HyperVRAM`** (bộ nhớ suy luận AI song GPU OpenCL 1.2 độc lập nhà sản xuất), và **`FlashStream`** (lưu trữ tuần tự Superblock `2 MiB` phân luồng tuổi thọ & mã hóa điện áp đơn điệu QLC `WOM-v`) — kết quả đo kiểm trực tiếp trên vi xử lý `Intel Core i5-8250U` (`12 GiB` DDR4-2400 Asymmetric Flex-Mode `4+8 GiB`, `6 MiB` L3), hai GPU vật lý (`AMD Radeon 520 2.00 GiB GDDR5` + `Intel UHD 620` UMA), và hai ổ lưu trữ thật (`Samsung SSD 870 EVO SATA` + `JMicron USB`) xác lập:

1. **Phá vỡ Bức tường Băng thông Vật lý DDR4 & Năng lượng RAPL**: Trong khi phép quét AVX2 unroll `4x` trên mảng thô chạm trần vật lý Flex-Mode ở **`14.13–14.53 GB/s`**, đại số đồng cấu không ghi trả của `HyperRAM` đạt **`129.52 GB/s`** (`4-bit` 8T `count_ge`; `128.18 GB/s` `sum_u64`, đạt đỉnh **`144.70 GB/s`** ở dải Turbo mát 15W), **`61.79 GB/s`** (`8-bit` 8T), và **`45.56–50.42 GB/s`** trên phân phối lệch có ngoại lệ `Dist C` nhờ bộ chọn Lagrangian 13 mức **`VarWidthPfor`** (nén **`6.22x`**). Trình biên dịch mã máy runtime `W^X` AVX2 JIT dung hợp toán tử tăng tốc truy vấn thực tế `ClickBench` + Server Telemetry (`4,000,000` hàng) từ **`5.62x` đến `20.92x`** (tiết kiệm **`20.1x`** năng lượng RAPL trên phép tích vô hướng có lọc), đánh bại `FAISS IVF-SQ8` **`13.60x–18.56x`** về QPS tại vùng độ chính xác cao (`Recall@10 >= 0.99–1.00`), và duy trì trung bình **`35.07 GB/s`** liên tục suốt **60.60 giây** tải tối đa với hiệu suất năng lượng cao hơn **`2.51x` (`3.079` so với `1.225 Logical GB/Pkg-J`)** trên đồng hồ phần cứng Intel RAPL.
2. **Xóa bỏ Nghịch lý Giải lượng tử Hóa trên GPU VRAM (`HyperVRAM`)**: Thực thi hai lượt truyền thống `Dequant(INT4 -> FP32 trong VRAM) + GEMV` thực tế **chậm hơn `1.70x–5.28x`** so với `FP32` không nén và còn *làm phình* đỉnh bộ nhớ VRAM (`36.54 MiB` so với `32.02 MiB`). Nhân `GEMV INT4` nhóm 32 dung hợp nội thanh ghi VGPR và `Flash-Decoding` trực tuyến hai lượt trên `KV-Cache INT4` nén của `HyperVRAM` cắt giảm VRAM **`7.09x–7.11x`** (`Cosine >= 0.99955–0.999986`), tăng tốc `GEMV` tới **`3.06x`** (`1024x2048` trên Radeon 520) và **`1.82x`** (`2048x4096` trên Intel UHD 620), tăng tốc giải mã `KV-Cache` **`2.16x`** (`47.50 GB/s` logic trên Radeon 520), và mở rộng ngữ cảnh LLM 32 tầng trong `2.00 GiB` VRAM từ **`16,384` lên `116,457` token**.
3. **RAM Ảo Dưới Trang $O(1)$, Tự Tinh Chỉnh `AMAC` & Tràn Trang QLC Không Xóa Khối**: `VirtualRamPool` thu gọn heap hỗn hợp `4 KiB` **`4.252x`** nhờ mã hóa dòng cache `64 B` Base-Delta-Immediate (`BDI`) + khử trùng lặp Copy-on-Write (`CoW`) (ô nhiễm L1d `<= 0.39%` so với `16.8%` của LZ4), trong khi `AmacAutoTuner` quét hình học cache VIPT trong **`3.97 ms`** để kéo độ trễ trung vị truy vết con trỏ phụ thuộc ngoài L3 giảm **`7.12x`** (`268.33 ns -> 36.72 ns`, nhanh hơn mảng thô `Vec<u64>` tới `2.36x` ở P50 và `3.13x` ở P99.9). Khi trục xuất trang lạnh hoặc đồng bộ tệp, `FlashStream` (`VectorCDC` AVX2 `4.35 GB/s` + `Odess` Delta + `MiDAS` 4 luồng `FDP` Superblock `2 MiB` + chỉ mục học máy `LeaFTL` $O(M)$ + mã hóa điện áp QLC `WOM-v` $q=16$) dập tắt hoàn toàn vụ nổ `WAF = 62.079` của dedup không gom khối, đưa WAF QLC NAND về **`1.000–1.008` với `0` lần xóa khối** và rút ngắn thời gian `sync_all()` trên ổ cứng vật lý **`63.0x` trên SSD SATA (`7.26 s -> 0.12 s`)** và **`20.4x` trên USB (`7.56 s -> 0.37 s`)**.

Cuối cùng, Mục §7 mổ xẻ không khoan nhượng toàn bộ các kết quả âm và điều kiện biên — chỉ rõ từng chế độ tải nơi `NativeU8`, `FastLanes-1024`, `VortexCascade`, hoặc `FaissIvfSq8 @ nprobe=1` dẫn trước VMem, điểm bão hòa ALU trên 5 Compute Unit GCN 1.0 ở ma trận `2048x4096`, cũng như giới hạn quan sát PMU dưới lớp ảo hóa bảo mật `VBS=2` của Windows 11.

---

## 1. Giới thiệu & Các Đóng góp Cốt lõi

Các máy tính cá nhân, máy trạm biên (edge workstations) và nút suy luận AI chi phí thấp ngày nay phải đối mặt đồng thời với bốn bức tường vật lý: dung lượng bộ nhớ, băng thông bus, trần nhiệt điện năng (`15 W` TDP), và độ bền ghi xóa của bộ nhớ flash QLC/TLC. Một cấu hình máy tính xách tay điển hình — được dùng làm nền tảng kiểm chứng xuyên suốt bài báo này gồm `Intel Core i5-8250U` (`4` nhân thực / `8` luồng SMT, AVX2+FMA3, `6.00 MiB` L3), `12 GiB` DDR4-2400 bất đối xứng (`4 GiB` hàn trên Kênh A + `8 GiB` SO-DIMM trên Kênh B), GPU rời phổ thông `AMD Radeon 520` (`2.00 GiB` GDDR5), GPU tích hợp `Intel UHD 620` (UMA), cùng ổ SSD SATA và USB gắn ngoài — phơi bày trọn vẹn sự giao thoa của các nút thắt đó. Ngay khi hệ điều hành Windows 11 và các tiến trình nền đẩy mức tiêu thụ RAM vật lý vượt mốc `8.00 GiB` (đo trực tiếp `9.35–9.52 GiB / 11.87 GiB`), bộ nhớ tràn khỏi miền Kênh Đôi đối xứng (`38.4 GB/s` lý thuyết) sang vùng đuôi Kênh Đơn Kênh B (`19.2 GB/s`) của kiến trúc Asymmetric Flex-Mode, tiến sát ngưỡng sập cam kết ảo `ERROR_COMMITMENT_LIMIT` (`0x5AF`) và kích hoạt cơ chế swap ngẫu nhiên `4 KiB` xuống `pagefile.sys`. Cùng lúc đó, dung lượng `2.00 GiB` VRAM không thể chứa nổi `KV-Cache` `FP32` của một mô hình LLM 32 tầng vượt quá `16,384` token (`4,096` token với MHA 16 đầu).

Phần mềm hệ thống truyền thống tìm cách nới rộng dung lượng ở từng tầng bằng nén trang, lượng tử hóa trọng số hoặc khử trùng lặp dữ liệu. Tuy nhiên, từ nhân hệ điều hành, cơ sở dữ liệu cột, runtime suy luận GPU cho tới tầng dịch địa chỉ flash (FTL), các kiến trúc hiện hữu đều chia sẻ một giả định ngầm đắt giá: **các toán tử tiêu thụ phía sau đòi hỏi dữ liệu đã được giải nén hoặc căn lề trang thô trong bộ nhớ**. Việc duy trì giao ước đó sinh ra **Thuế Vật Chất Hóa Trung Gian và Lệch Cỡ Hạt**:

- **Tại Tầng Bộ nhớ Chính CPU (DRAM)**: Các bộ nén RAM mức hệ điều hành (`Windows MemCompression`, Linux `zswap`/`zram`, macOS `WKdm`) hoạt động như một thiết bị swap trong RAM. Khi xảy ra lỗi trang, nhân OS đọc $\frac{1}{\text{CR}}N$ byte nén từ DRAM rồi ghi $N$ byte đã giải nén sang một khung trang DRAM `4 KiB` mới (`DRAM -> DRAM unpack -> CPU`). Dưới chính sách cache chuẩn x86-64 **Write-Back, Write-Allocate (`WB/WA`)**, việc trục xuất các dòng cache bẩn (`Modified`) của khung trang giải nén (cộng thêm lưu lượng đọc giành quyền sở hữu `Read-For-Ownership — RFO` khi ghi vào vùng đệm ngoài cache) làm tổng lưu lượng bus DRAM luôn thỏa mãn $V_{\text{OS}}(N) \ge \left(1 + \frac{1}{\text{CR}}\right)N > N$, khóa chặt băng thông xử lý logic *thấp hơn nghiêm ngặt* băng thông DRAM vật lý ($B_{\text{eff,OS}} \le \frac{\text{CR}}{\text{CR}+1} B_{\text{DRAM}}$). Căn bệnh tương tự xuất hiện trong các bộ máy phân tích dữ liệu hai lượt khi vật chất hóa vector chỉ số lọc `Vec<u32>` ra DRAM: khi độ chọn lọc tăng từ `1%` lên `50%`, lưu lượng ghi/đọc mảng chỉ số trung gian làm thông lượng sụp đổ **`6.61x`** (`7.01 -> 1.06 GB/s`).
- **Tại Tầng Bộ nhớ Đồ họa GPU (`HyperVRAM`)**: Lượng tử hóa trọng số `INT4` trên các GPU phổ thông ngoài hệ sinh thái CUDA thường được cài đặt theo mô hình hai nhân nối tiếp: `Dequant(INT4 -> bộ đệm FP32 tạm trong VRAM)` rồi mới chạy `FP32 GEMV`. Bước vật chất hóa ma trận `FP32` trung gian này bơm $0.565 + 4.000_{\text{ghi}} + 4.000_{\text{đọc}} = 8.565\text{ B/phần tử}$ qua bus VRAM (nhiều gấp `2.14x` so với `4.000 B/phần tử` của `FP32` gốc!) đồng thời bắt VRAM phải chứa cả hai bản sao cùng lúc (`36.539 MiB > 32.023 MiB`). Trên phần cứng Song GPU thực tế, `INT4` hai lượt **chậm hơn `1.70x–5.28x`** so với `FP32` không nén!
- **Tại Tầng Truy cập Ngẫu nhiên Bộ nhớ Ảo & Lưu trữ Flash QLC**: Nén heap truy cập ngẫu nhiên bằng `LZ4` toàn trang `4096 B` áp đặt chuỗi phụ thuộc tuần tự $\Theta(P)$ (`4,500–9,000` lệnh máy cho một lần đọc `8 B`), đồng thời bộ đệm giải mã `64` dòng cache quét sạch cả `64/64` tập `VIPT` của bộ đệm `32 KiB L1d`. Tệ hơn nữa, khi các trang lạnh hoặc tệp tin được cắt khối khử trùng lặp (`VectorCDC`) và nén sai khác (`Odess` + `LZ`) thành các mảnh nhỏ biến thiên dưới trang rồi ghi thẳng xuống các trang flash `4 KiB` mà không cô lập luồng tuổi thọ và không gom Superblock, bộ thu gom rác (`GC`) của SSD bị khuếch đại ghi thảm khốc: trong thí nghiệm cắt lớp 5 tầng (§2.3, §6.7), việc nén dữ liệu host từ `52.43 MB` xuống `0.61 MB` nhưng ghi rời rạc đã đẩy Hệ số Khuếch đại Ghi lên tới **`WAF = 62.079`** (`37.58 MB` ghi vật lý xuống NAND, `539` lần xóa khối)!

### 1.1 Luận điểm Thống nhất (Unifying Thesis)

**VMem** chứng minh rằng khi triệt tiêu hoàn toàn bước vật chất hóa trung gian và căn chỉnh cỡ hạt dữ liệu khớp với vi kiến trúc phần cứng, nén dữ liệu lột xác từ một khoản thuế CPU/WAF thành **nhân tử khuếch đại đồng thời băng thông logic, hiệu suất năng lượng (`GB/J`), dung lượng tập làm việc, độ trễ đuôi và tuổi thọ Flash**:
1. **Tầng Quét Tuần tự & Phân tích Vector**: Chỉ truyền đúng `(1/CR) * N` byte nén một lần duy nhất vào thanh ghi `YMM` (`256-bit` AVX2) của CPU hoặc `VGPR` của GPU; thực thi phép toán đồng cấu, cắt tỉa mặt phẳng tách và dung hợp toán tử `W^X` JIT **100% nội thanh ghi** (`0` byte ghi trả bẩn ra DRAM/VRAM), dịch chuyển cường độ số học vật lý đi $\text{CR}$ lần và xuyên thủng trần băng thông bus bộ nhớ.
2. **Tầng Truy cập Ngẫu nhiên Dưới Trang**: Thay thế các bộ mã hóa luồng trang $\Theta(P)$ bằng thư mục dòng cache `64 B` `BdiPage` truy cập $O(1)$ (`<= 2` dòng cache mỗi truy vấn), kết hợp máy trạng thái tiền nạp bất đồng bộ 3 tầng (`AMAC`) tự tinh chỉnh theo hình học VIPT L1d và số bộ đệm điền dòng (`LFB`).
3. **Tầng Lưu trữ Bền vững & Tràn Trang Lạnh**: Gom các khối biến thiên đã khử trùng lặp và nén delta vào các **Superblock tuần tự `2 MiB` cô lập theo $K=4$ luồng tuổi thọ Markov (`MiDAS` `FDP`)**, lập chỉ mục bằng mô hình xấp xỉ tuyến tính từng đoạn `LeaFTL` $O(M)$ nằm trọn trong DRAM (`0` lần đọc flash kép, `0` journal WAF) và ghi đè tại chỗ bằng mã hóa đồng dư điện áp đơn điệu QLC `WOM-v` ($q=16$), ép $\text{WAF} \to 1.00$.

### 1.2 Tóm tắt 6 Đóng góp Khoa học & Kỹ thuật

1. **Hệ Lý thuyết Toán học Thống nhất Xuyên 4 Tầng (§4)**: Phát biểu và chứng minh chặt chẽ **7 định lý liên kết**: (1) Định lý Roofline Nội Thanh Ghi SIMD/VGPR đối lập cận suy thoái ghi trả của giải nén vật chất hóa; (2) Định luật suy giảm điều hòa $B_{\text{Flex}}(\alpha) = \frac{B_{\text{2ch}}}{1+\alpha}$ và điểm kỳ dị hàng đợi $M/D/1$ trên Kênh B của Asymmetric Flex-Mode `4+8 GiB`; (3) Ngưỡng biên Lagrangian 13 mức của `VarWidthPFOR` ($21.33\,\Delta b$), tính tương đương lọc lõi `0` lần đọc bản vá nhờ cực đại bão hòa, và bổ đề tách đôi `vpmaddubsw` không tràn dấu 16-bit; (4) Cận ô nhiễm cache VIPT L1d (giảm $43\times$) và mô hình độ trễ lồi `AMAC` theo Định luật Little + phân phối Poisson tràn tập; (5) Tính tương thích Pareto 2 chiều `(T, E_pkg)` của `MinEdp` và cận cạnh tranh rời rạc chính xác $(2 + \delta_E/E_{\text{mig}})$ của bộ lập lịch năng lượng `Ski-Rental`; (6) Khuếch đại băng thông bus lý thuyết thông tin kèm hội tụ WAF của `MiDAS` + `LeaFTL`; và (7) Chuỗi Markov hấp thụ cho mã hóa QLC `WOM-v` $q=16$ ($\mathbb{E}[G] = 10.1112$, $G_{\text{worst}} = 5$).
2. **Đại số Đồng cấu Không Giải nén & Dung hợp Toán tử `W^X` Win64 AVX2 JIT (`hyperram-simd`, `hyperram-algebra`, `hyperram-varpfor`, `hyperram-jit`, `hyperram-jit-fusion`, `hyperram-faiss-duel`)**: Bao gồm `VarWidthPforColumn` (nén `6.22x` trên `Dist C`, `35.66–50.42 GB/s`), chỉ mục vector tách mặt phẳng không thiên lệch `HyperVectorV3` (cắt tỉa `59.0%–96.1%` mặt phẳng thấp, đạt `Recall@10 = 1.0000` IP / `0.9994` L2), và trình sinh mã máy VEX-AVX2 runtime tuân thủ nghiêm ngặt `PAGE_READWRITE (0x04) -> PAGE_EXECUTE_READ (0x20)` kèm kiểm chứng canary phần cứng inline-`asm!` trên toàn bộ 17 thanh ghi không khả biến của Windows x64 ABI.
3. **Động cơ Suy luận Song GPU Độc lập Phần cứng `HyperVRAM` (`hyperram-vram`)**: Trình nạp động `OpenCL.dll` không cần tệp `.lib` thực thi cùng một mã nguồn kernel `OpenCL C 1.2` trên cả GPU rời **AMD GCN 1.0 (`Radeon 520`, `2.00 GiB` GDDR5)** và GPU tích hợp **Intel Gen9.5 (`UHD 620` UMA)**, nhân tử hóa đại số nhóm 32 trong `__local` SRAM và giải mã trực tuyến `KV-Cache INT4` nén (`7.09x–7.11x` tiết kiệm VRAM).
4. **Hồ Bộ nhớ Ảo Tự Tinh chỉnh, Lập lịch Năng lượng RAPL Trực tiếp & Thu hồi Working Set An toàn trên Windows 11 (`hyperram-pool`, `hyperram-prefetch`, `hyperram-sched`, `hyperram-win11`, `hyperram-profiler`)**: `VirtualRamPool` `100%` Safe Rust, `AmacAutoTuner` `3.97 ms`, bộ đo năng lượng Windows EMI RAPL hiệu chuẩn sai số `0.19%` (`1 pWh = 3.6e-9 J`), `EnergyAwareScheduler` chống dao động, và trình thu hồi RAM nền bảo vệ tuyệt đối cửa sổ tiền cảnh `[FG-PROTECTED]`.
5. **Hệ Lưu trữ Không Hao mòn `FlashStream` (`vector-cdc`, `delta-lz`, `midas-store`, `nand-womv`, `flashstream-engine`, `hyperram-engine`)**: Đường ống lưu trữ tuần tự 5 tầng `.fls` kết hợp `VectorCDC` AVX2 không bảng băm (`4.35 GB/s`), `EntropyGate` $O(1)$, `Odess` Delta, Superblock `2 MiB` `MiDAS` 4 luồng, `LeaFTL` và QLC `WOM-v`.
6. **Hiện thực 23 Crate Không Phụ thuộc Ngoài & Kiểm toán Thực nghiệm Trung thực (§5–§7)**: `100%` Rust `std` (`edition = "2021"`, `0` crate ngoài), kỷ luật chống phân trang nghiêm ngặt (`<= 107.39 MiB` commit delta mỗi suite) trên CPU, Song GPU và ổ cứng SATA/USB thật, kèm phân tích vi kiến trúc trung thực cho mọi điểm hòa và thua.

---

## 2. Bối cảnh & Ba Dị Thường Hệ Thống (Động lực Thực nghiệm)

Chúng tôi định lượng trực tiếp ba biểu hiện của Thuế Vật Chất Hóa Trung Gian và Lệch Cỡ Hạt ngay trên máy trạm thử nghiệm Windows 11 x86-64 (`Intel Core i5-8250U`, `12 GiB` DDR4-2400, `AMD Radeon 520` + `Intel UHD 620`, `Samsung 870 EVO SATA` + `JMicron USB`).

### 2.1 Dị thường I: Ghi Trả Giải Nén OS, Vật Chất Hóa Chỉ Số Hai Lượt & Vực Thẳm Flex-Mode

Ảnh chụp X-Ray trực tiếp qua `hyperram-engine status` (`GlobalMemoryStatusEx` + `GetLogicalProcessorInformation`) cho thấy trạng thái thực tế của máy trạm Windows 11 khi chạy môi trường làm việc tiêu chuẩn:

| Chỉ số Quan sát Hệ thống (`i5-8250U`) | Giá trị Đo Trực Tiếp | Hệ quả Vi kiến trúc |
| :--- | :---: | :--- |
| **RAM Vật lý Tổng / Đang dùng / Trống** | `11.87 GiB` / `9.35–9.52 GiB` (`78%–80%`) / `2.35–2.52 GiB` | Đã tràn **`1.35–1.52 GiB`** qua ranh giới `8.00 GiB` Kênh Đôi! |
| **Giới hạn Cam kết Ảo (`Virtual Commit`) Tổng / Trống** | `12.19–12.22 GiB` / `1.36–2.62 GiB` | Sát ngưỡng sập `ERROR_COMMITMENT_LIMIT` (`0x5AF`) |
| **Phân cấp Bộ đệm CPU (`4C / 8T`)** | `L1d = 4 x 32 KiB` (8-way, 64 tập VIPT), `L2 = 4 x 256 KiB`, `L3 = 6.00 MiB` | Mọi tập dữ liệu $> 6.00\text{ MiB}$ buộc đi qua IMC DDR4 vật lý |
| **Băng thông Quét Thô `Vec<u32>` AVX2 Bền vững** | `8.59–8.96 GB/s` (`1T`) / **`14.13–14.53 GB/s` (`8T`)** | Bị khóa chặt dưới xa đỉnh lý thuyết `38.4 GB/s` Kênh Đôi |

Vì Kênh A chỉ có `4 GiB` còn Kênh B có `8 GiB`, chỉ dải địa chỉ vật lý $[0, 8\text{ GiB})$ được đan xen dòng cache đều qua hai bus 64-bit ($38.4\text{ GB/s}$); dải $[8\text{ GiB}, 12\text{ GiB})$ nằm độc quyền trên Kênh B ($19.2\text{ GB/s}$). Khi hệ điều hành (`MemCompression`) hoặc thư viện giải nén trang nén ra vùng đệm DRAM tạm trước khi đọc, bus DRAM phải gánh $\frac{1}{\text{CR}}N$ byte đọc nén cộng $N$ byte ghi trả bẩn (và thêm $N$ đọc `RFO` + $N$ đọc lại nếu vượt L3). Tương tự, trong bài đo dung hợp toán tử `32.00 MiB` (`5.33x` L3), baseline hai lượt `UnfusedMaterializingBaseline` lọc `lo <= filter_u8 <= hi` ra mảng chỉ số `Vec<u32>` trước khi tính `SUM(x_u8 * w_i8)` bị sụp đổ thông lượng đơn luồng từ **`7.01 GB/s` (`43.28 mJ`) ở độ chọn lọc `1%` xuống chỉ còn `1.06 GB/s` (`251.97 mJ`) ở độ chọn lọc `50%`** — **tụt giảm `6.61x` tốc độ và tốn gấp `5.82x` điện năng** chỉ vì vật chất hóa `4 * sigma * N` byte chỉ số trung gian ra DRAM!

### 2.2 Dị thường II: Cái Bẫy Giải Lượng Tử Hóa Hai Lượt Trên GPU VRAM

Để nhồi các mô hình ngôn ngữ lớn vào GPU phổ thông (`2–8 GiB` VRAM), trọng số thường được lượng tử hóa xuống 4 bit (`Group-32 INT4`, `~0.565 B/phần tử`). Tuy nhiên, trên các kiến trúc không có nhân CUDA chuyên biệt (`OpenCL 1.2` trên AMD GCN hoặc Intel iGPU), cách làm phổ biến là chạy `Kernel 1: Dequantize(W_q4 -> W_fp32_temp)` ghi ra VRAM toàn cục rồi gọi `Kernel 2: GEMV(W_fp32_temp, x)`. Bộ đếm thời gian phần cứng nano-giây (`CL_PROFILING_COMMAND_START..END`) trên cả hai GPU phơi bày hậu quả nghịch lý:

| Phần cứng GPU & Kích thước Ma trận | `GPU FP32 GEMV` (Kernel ms, BW Logic, VRAM) | `GPU Unfused Dequant + FP32` (Kernel ms, BW Logic, VRAM) | Dị thường của `INT4` Hai Lượt Truyền Thống |
| :--- | :---: | :---: | :--- |
| **`AMD Radeon 520`** (`1024 x 2048`) | `0.8866 ms`, `9.48 GB/s`, `8.012 MiB` | `1.5077 ms`, `5.57 GB/s`, **`9.145 MiB`** | **Chậm hơn `1.70x`** & **Tốn thêm `+14.1%` VRAM** so với FP32! |
| **`AMD Radeon 520`** (`2048 x 4096`) | `1.1165 ms`, `30.07 GB/s`, `32.023 MiB` | `5.9026 ms`, `5.69 GB/s`, **`36.539 MiB`** | **Chậm hơn `5.29x`** & **Tốn thêm `+4.52 MiB` VRAM** so với FP32! |
| **`Intel UHD 620`** (`1024 x 2048`) | `0.4754 ms`, `17.67 GB/s`, `8.012 MiB` | `1.6825 ms`, `4.99 GB/s`, **`9.145 MiB`** | **Chậm hơn `3.54x`** & **Tốn thêm `+14.1%` VRAM** so với FP32! |
| **`Intel UHD 620`** (`2048 x 4096`) | `2.0618 ms`, `16.29 GB/s`, `32.023 MiB` | `7.0824 ms`, `4.74 GB/s`, **`36.539 MiB`** | **Chậm hơn `3.44x`** & **Tốn thêm `+4.52 MiB` VRAM** so với FP32! |

Thay vì tăng tốc hay tiết kiệm bộ nhớ, việc vật chất hóa `W_fp32_temp` phát sinh `4.00 B/phần tử` ghi VRAM cộng `4.00 B/phần tử` đọc lại (`8.565 B/phần tử` lưu lượng vật lý), kéo cường độ số học từ `0.50` tụt xuống `0.23 FLOP/B` và đẩy đỉnh VRAM vượt quá cả ma trận `FP32` chưa nén.

### 2.3 Dị thường III: Quét Sạch Cache VIPT L1d & Nghịch Lý `WAF = 62.079` Của Dedup Trên Flash

Ở ranh giới giữa bộ nhớ ảo và lưu trữ NAND Flash, hai sự lệch cỡ hạt cộng hưởng gây phá hủy hiệu năng:
1. **Giải nén Cỡ Trang (`4096 B`) cho Truy vấn Cỡ Từ (`8 B`)**: Trên `i5-8250U`, bộ đệm `32 KiB L1d` mỗi nhân gồm `8` đường $\times$ `64` tập VIPT (`64 tập * 64 B = 4096 B = đúng 1 trang`), định vị bởi các bit địa chỉ `[11:6]`. Giải mã một trang `LZ4` `4096 B` chỉ để đọc một con trỏ `8 B` chạm vào *toàn bộ 64/64 tập* của L1d (`16.8%` dung lượng L1d bị trục xuất ngay trong 1 lần đọc ở `CR = 3`, xóa sạch `100%` dữ liệu nóng trong L1d chỉ sau `7` trang khác nhau) và tiêu tốn `~1,000–1,600 ns`.
2. **Mảnh Dedup Dưới Trang & Swap Ngẫu Nhiên `4 KiB` trên Khối Xóa Flash Đa-MiB**: Trên ổ cứng thật (`16.00 MiB` = `4,096 x 4 KiB` ghi ngẫu nhiên kèm `sync_all()`), ổ `C:` (`Samsung SSD 870 EVO SATA`) bị treo suốt **`7.26 s` (`2.20 MB/s`, phát sinh `8,297` lệnh ghi đĩa / `53.88 MiB` ghi vật lý)** và ổ `D:` (`JMicron USB`) bị treo **`7.56 s` (`2.12 MB/s`, `8,715` lệnh ghi / `49.96 MiB`)**. Đặc biệt, nghiên cứu cắt lớp 5 tầng trên QLC NAND (§6.7) phát hiện một hiện tượng phản trực giác: khi bật khử trùng lặp `VectorCDC` + nén sai khác `Odess` + `LZ` *mà chưa có* gom Superblock `2 MiB` và phân luồng tuổi thọ `MiDAS`, dữ liệu logic từ host giảm mạnh từ `52.43 MB` xuống `0.61 MB`, nhưng việc ghi trực tiếp từng chunk nén nhỏ xuống các trang flash `4 KiB` vẫn bắt chip NAND phải lập trình `37.58 MB` — làm nổ **`WAF = 62.079`** với `539` lần xóa khối QLC!

---

## 3. Kiến trúc Thống nhất `VMem`

VMem triệt tiêu hoàn toàn bước vật chất hóa trung gian ở mọi ranh giới phần cứng thông qua kiến trúc đồng thiết kế 4 tầng CPU–Lưu trữ kết hợp động cơ Song GPU `HyperVRAM` (Hình 1).

```mermaid
flowchart TD
    subgraph CPU_GPU["Tầng Thanh Ghi Tính Toán (0 Byte Vật Chất Hóa Trung Gian)"]
        YMM["Nhân CPU: 4C/8T Intel i5-8250U | 16x 256-bit AVX2 YMM + Win64 W^X JIT"]
        VGPR["Động cơ Song GPU OpenCL 1.2: AMD Radeon 520 (5 CU GDDR5) + Intel UHD 620 (24 EU UMA) | VGPR + 32/64 KiB __local SRAM"]
    end

    subgraph TIER1_2["Tầng 1 & Tầng 2: Phân Cấp Cache L1d/L2/L3 & RAM Nén Nội Thanh Ghi (HyperRAM)"]
        CACHE["Tầng 1: VIPT L1d (32 KiB/nhân, 64 tập) | L2 (256 KiB/nhân) | Shared L3 (6.00 MiB)"]
        ARENA["Tầng 2: Kho Cột & Vector Không Giải Nén (<= 8.00 GiB Dual-Channel DRAM) | SimdForArray, SplitPlanePfor, VarWidthPfor, BitSlice, HyperVectorV3"]
    end

    subgraph VRAM_TIER["Tầng GPU: Kho Suy Luận Nén HyperVRAM"]
        Q4VRAM["Trọng Số & Paged KV-Cache INT4 Bất Đối Xứng Nhóm 32 (0.563-0.566 B/pt = 7.09x-7.11x) | Fused In-VGPR GEMV + Flash-Decoding 2 Lượt"]
    end

    subgraph TIER3["Tầng 3: Bộ Nhớ Ảo Truy Cập Ngẫu Nhiên & Điều Khiển Tự Trị"]
        POOL["VirtualRamPool & 64-Shard ConcurrentRamPool | ZeroPage + Khử trùng lặp CoW 4KB + BdiPage 64B O(1) (Thư mục 128B)"]
        CTRL["Điều Khiển Tự Trị | AmacAutoTuner (Quét VIPT/LFB 3.97ms) + RAPL EnergyAwareScheduler (Ski-Rental) + hyperram-win11 Fail-Closed"]
    end

    subgraph TIER4["Tầng 4: Lưu Trữ Tuần Tự FlashStream & Kho Tràn Lạnh QLC"]
        CDC["Lớp 1-2: Hashless AVX2 VectorCDC (4.35 GB/s) + SHA-256 | EntropyGate O(1) (tau_H=7.65) + Odess Delta + Verified LZ"]
        SB["Lớp 3-5: Bộ Phân Loại Markov MiDAS K=4 FDP -> SuperblockStore 2 MiB | Chỉ mục DRAM LeaFTL O(M) + Atomic Footer FLSHSTRM + QLC WOM-v q=16"]
    end

    YMM <-->|"Nạp L1d 64 B/chu kỳ; 0 Ghi trả bẩn"| CACHE
    CACHE <-->|"Truyền (1/CR)*N Byte -> Đại số AVX2 Đồng cấu & W^X Fused JIT"| ARENA
    VGPR <-->|"Truyền uint4 INT4 + Nhân tử hóa Scale/Min trong __local"| Q4VRAM
    CACHE <-->|"Đọc O(1) read_u64 / decode_cache_line (<= 2 Dòng, <= 0.39% L1d) + AMAC 3 Tầng"| POOL
    CTRL -.->|"PDH RAPL Trực tiếp (3.6e-9 J) + Giám sát Flex-Mode & Commit"| ARENA
    CTRL -.->|"Tự chọn (G*, T*) & Thu hồi WS Nhàn rỗi"| POOL
    POOL ==>|"Trục xuất lô LRU evict_coldest_pages()"| CDC
    CDC ==>|"WAF = 1.000-1.008, 0 Xóa Khối QLC, Tăng tốc 63.0x SATA sync_all"| SB
    SB -.->|"Khôi phục LeaFTL O(log M + log eps) + Kiểm chứng SHA-256"| POOL
```
*Hình 1: Kiến trúc hợp nhất của VMem xuyên suốt thanh ghi AVX2 của CPU, thanh ghi VGPR Song GPU OpenCL, DRAM DDR4 Kênh Đôi và chip nhớ QLC NAND Flash.*

### 3.1 Tầng 1 & Tầng 2: Đại số Nén Nội Thanh Ghi `HyperRAM` & Dung hợp Toán tử `W^X` JIT

Thay vì giải nén cột hoặc vector ra các mảng `u32`/`f32` tạm, Tầng 2 lưu trữ trực tiếp dữ liệu phân tích bên trong cửa sổ `8.00 GiB` DRAM Kênh Đôi bằng năm cấu trúc đại số:
1. **`SimdForArray` & `BytePlanePage` (`hyperram-simd`)**: Mã hóa khối `256 x u32` theo Khung tham chiếu (`FoR`) + đóng gói bit 8 làn SIMD (`w in 0..=32`) và trang `4 KiB` theo chuyển vị 4 mặt phẳng byte (triệt tiêu `0 B` cho mọi mặt phẳng hằng). Các phép toán `sum_u64`, `count_ge`, `dot_i64` giải nén ngay trong `YMM0..YMM15` và chỉ xuất kết quả vô hướng cuối cùng.
2. **`SplitPlanePfor` (`hyperram-algebra`) & `VarWidthPforColumn` (`hyperram-varpfor`)**: `SplitPlanePfor` tách vật lý độ lệch 12-bit thành hai mảng liên tiếp `high_nibbles` (`0.5 B/pt`) và `low_bytes` (`1.0 B/pt`) kèm bản vá ngoại lệ thưa, cho phép cộng `vpsadbw` không mở rộng `u32` và cắt tỉa mặt phẳng cao. Để xóa bỏ sàn dung lượng cố định `1.5 B/pt` trên các phân phối lệch hẹp (`Dist C`), `VarWidthPforColumn` chia cột thành các khối `1024` phần tử (`128 x 8` làn SIMD) và áp dụng **bộ chọn độ rộng Lagrangian 13 mức** $b^* \in \{0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32\}$ kết hợp **Bản vá SoA Cực đại Bão hòa** (`patch_indices: Vec<u16>`, `patch_extra_deltas: Vec<u32>` = đúng `6 B/ngoại lệ`):
   - $b^* = 0$: Khối hằng (`0` byte payload, tính tổng và lọc trong $O(1)$).
   - $b^* \in \{1, 2, 4, 8\}$: Thực thi đồng cấu trực tiếp trên nibble/crumb bằng bảng tra thanh ghi `vpshufb` + `vpsadbw`, **tuyệt đối không mở rộng ra `u32`**.
   - $b^* \in \{3, 5, 6, 7, 10, 12, 16\}$: Đóng gói chuyển vị 8 làn SIMD (`phần tử 8t + lane` nằm cố định ở `lane`), giải nén nội thanh ghi bằng `_mm256_srli_epi32` với **`0` lệnh hoán vị chéo làn (`vperm*`)**, đồng thời giá trị cực đại bão hòa ($s_i = M_{b^*}$) cho phép lọc `count_ge` trong miền lõi với **`0` lần đọc danh sách bản vá** (§4.3).
3. **Chỉ mục Vector Tách Mặt Phẳng Không Thiên Lệch `HyperVectorV3` (`hyperram-faiss-duel`)**: Trong mỗi ô Voronoi của `IVF`, phần dư $\mathbf{r}_i = \mathbf{x}_i - \mathbf{c}_{\pi(i)}$ được lượng tử hóa theo từng vector vào hai vùng bộ nhớ tách rời `high_plane` (`0.5 B/chiều`) và `low_plane` (`1.0 B/chiều` cho `8+4` hoặc `0.5 B/chiều` cho `4+4`). Pha 2 chỉ quét `64 B/vector` (`D=128`) của `high_plane` bằng `vpmaddubsw` với bù kỳ vọng trung tâm không thiên lệch $\bar{L} = M_{\text{low}}/2$ để lập danh sách rút gọn Top-$R$; Pha 3 chỉ đọc `low_plane` cho đúng $R$ ứng viên sống sót, cắt bỏ **`59.0%–96.1%`** lưu lượng DRAM mặt phẳng thấp mà vẫn khôi phục độ chính xác 12-bit (`Recall@10 = 0.9994–1.0000`).
4. **Dung hợp Toán tử Mã máy Runtime `W^X` x86-64 AVX2 JIT (`hyperram-jit`, `hyperram-jit-fusion`)**: Sinh mã máy Win64 VEX-AVX2 trực tiếp tại thời điểm truy vấn với cận lọc `[lo, hi]` nướng thẳng vào hằng số `RIP-relative` căn lề 32-byte:
   - `JitFusedFilterGroupBySum`: Đánh giá 32 hàng `filter_u8` bằng 3 lệnh vector (`vpsubb + vpmaxub + vpcmpeqb -> vpmovmskb eax`); khi `eax == 0` (xác suất $(1-\sigma)^{32}$), một lệnh `jz` nhảy qua cả 32 hàng mà không chạm dòng cache DRAM của `group_u8` hay `val_u16`. Các bit khớp lặp qua `tzcnt` + `blsr` cộng thẳng vào bảng `1 KiB` (`counts` + `sums`) nằm cố định trong L1d (`0` byte vật chất hóa).
   - `JitFusedFilterDotI8`: Áp mặt nạ lọc phi rẽ nhánh (`vpand`) và nhân-cộng `vpmaddubsw + vpmaddwd` tách đôi không bão hòa (`32` phép MAC có lọc mỗi nhịp SIMD, `0` rẽ nhánh, `0` bộ đệm trung gian).

### 3.2 Tầng GPU: Động cơ Nội Thanh Ghi VGPR Song GPU OpenCL 1.2 `HyperVRAM`

`HyperVRAM` (`hyperram-vram`) mở rộng đúng nguyên lý không vật chất hóa sang VRAM của cả GPU rời lẫn GPU tích hợp:
1. **Tensor Lượng tử hóa Nhóm 32 Bất đối xứng Phân cấp (`Group32Int4Tensor`)**: Đóng gói 32 phần tử `FP32` thành `16 B` (`uint4` nạp gộp 128-bit chứa 32 nibble) + `2 B` (`u16` lưu `(scale_q8, min_q8)`) + `8 B` cho mỗi siêu khối 4096 phần tử (`float2 (s_min, s_step)`), đạt **`0.5627–0.5664 B/phần tử` (nén VRAM `7.09x–7.11x`)**.
2. **Nhân `INT4` GEMV Nhân tử hóa Đại số trong `__local` SRAM (`gemv_int4_fused_kernel`)**: Mỗi workgroup lưu lát đầu vào `x_tile[1024]` trong `__local` SRAM và tính sẵn 32 tổng nhóm `x_gsum[g] = sum_{j=0..31} x_{32g+j}` dùng chung cho 4 hàng. Các luồng nạp `uint4` trực tiếp vào VGPR, tích lũy $\sum_j q_j x_j$, và chỉ áp hệ số $(s_g, m_g)$ một lần mỗi 32 phần tử qua hằng đẳng thức $s_g \sum_j q_j x_j + m_g \text{x\_gsum}[g]$ — giảm một nửa số lệnh FP32 FMA và chỉ ghi ra đúng vector kết quả `y`.
3. **Flash-Decoding Online-Softmax Hai Lượt trên `KV-Cache INT4` Nén (`flash_decode_kv_int4_kernel`)**: Hỗ trợ cả `MHA` và `GQA` ($h_{kv} = \lfloor h_q / r_{\text{GQA}} \rfloor$) trên các trang KV `256` token. Duyệt từng lát `1024` token trong `__local float scores[1024]`, Lượt 1 chấm điểm `Q_h` với `K_q4` giải mã ngay trong VGPR và cập nhật Online Softmax ổn định số học $(m_{\text{new}}, \ell_{\text{new}})$; Lượt 2 co giãn vector đầu ra theo $\alpha = e^{m_{\text{prev}} - m_{\text{new}}}$ và cộng dồn `prob[t] * dequant_reg(V_q4)` trong VGPR — **không bao giờ vật chất hóa ma trận `K` hay `V` FP32 nào trong VRAM**.

### 3.3 Tầng 3: `VirtualRamPool` Dưới Trang, Tự Tinh Chỉnh `AMAC` & Lập Lịch Năng Lượng RAPL

Đối với các trang heap `4 KiB` hỗn hợp và cấu trúc dữ liệu giàu con trỏ, Tầng 3 phối hợp bốn cơ chế:
- **`VirtualRamPool` & `BdiPage` (`hyperram-pool`)**: Phân loại trang theo thác không phình dữ liệu: (i) `ZeroPage` (`0 B` payload), (ii) khử trùng lặp `Exact CoW` (băm 4 làn 64-bit `fast_page_hash64` + đối chiếu đủ `4096 B` vào `CowFrame` đếm tham chiếu, hỗ trợ hạ cấp CoW $O(1)$ qua `owner_xor` khi refcount giảm `2 -> 1`), (iii) `BdiPage` 64 dòng cache (`Zero` 0B, `RepeatU64` 8B, `Base8Delta1` 16B, `Base4Delta1` 20B, `Base8Delta2` 24B, `Raw64` 64B) tra cứu qua thư mục `128 B` `[u16; 64]` cho phép `read_u64` đơn từ trong $O(1)$ mà không giải mã 63 dòng còn lại, hoặc (iv) `Raw` (`4096 B`) khi không nén được. Đa luồng dùng `ConcurrentRamPool` (64 shard căn lề `128 B` chống false sharing).
- **`AMAC` 3 Tầng & `AmacAutoTuner` (`hyperram-prefetch`, `hyperram-sched`)**: Truy vết con trỏ phụ thuộc trên `CompactBdiArena` ngoài L3 cần 3 bước nhảy bộ nhớ nối tiếp (`SlotEntry -> Thư mục BDI 128B -> Payload 64B`). `AMAC` đan xen $G$ chuỗi con trỏ độc lập qua vòng đệm 3 tầng phát lệnh `_mm_prefetch(..., _MM_HINT_T0)`. Khi khởi động, `AmacAutoTuner` đọc cấu trúc cache CPU, tính cận VIPT/LFB giải tích và quét lưới 24 điểm `(G x T)` trong `< 4 ms` để chọn cấu hình tối ưu `(G*, T*)`.
- **Bộ lập lịch Năng lượng `EnergyAwareScheduler` (`hyperram-sched`, `hyperram-adaptive`)**: Đo trực tiếp Joule phần cứng `DRAM`, `PP0`, `PKG` của Intel RAPL trên lưới `(Codec, Threads)`, trích xuất biên Pareto 2 chiều `(T_sec, E_pkg)` cho 4 chính sách (`MaxThroughput`, `MinEnergy`, `MinEdp`, `SlaBounded`), và điều khiển chuyển đổi trực tuyến bằng thuật toán `Ski-Rental` 2-cạnh tranh có trễ chống dao động $\gamma$.
- **Thu hồi Working Set Nền An toàn (`hyperram-win11`)**: Phát hiện tràn vùng Flex-Mode (`used_phys > 8.00 GiB`) và thu hồi khung trang nhàn rỗi về danh sách Standby của nhân NT theo nguyên tắc fail-closed (bảo vệ tuyệt đối cửa sổ đang tương tác `[FG-PROTECTED]` và mọi tiến trình hệ thống).

### 3.4 Tầng 4: Đường ống Lưu trữ Tuần tự 5 Lớp `FlashStream` & QLC `WOM-v`

Khi `VirtualRamPool::evict_coldest_pages` đẩy trang lạnh xuống đĩa dưới áp lực RAM (`ram_pressure_ratio > 0.90`) — hoặc khi `flashstream-engine` đóng gói/đồng bộ cây thư mục — Tầng 4 vận hành đường ống tuần tự hóa 5 lớp:
1. **Lớp 1 (`vector-cdc`)**: Cắt khối theo nội dung bằng cực trị cục bộ AVX2 không bảng băm (`min=4 KiB, avg=16 KiB, max=64 KiB`, `4.35 GB/s`, khớp từng bit giữa AVX2 và scalar) + `fast_hash64` + `SHA-256` chuẩn FIPS 180-4.
2. **Lớp 2 (`delta-lz`)**: Khử trùng lặp chính xác bằng SHA-256, cổng `EntropyGate` Shannon lấy mẫu $O(1)$ ($S = 4096\text{ B}, \tau_H = 7.65\text{ bits/byte}$) bỏ qua tức thì dữ liệu mật mã/media không nén được, phác thảo tương đồng 3 siêu đặc trưng `Odess` + mã hóa Delta mịn, và nén LZ có hậu kiểm (`reduce_chunk_verified` chọn $\min(\text{Raw}, \text{LZ}, \text{Delta}, \text{Delta+LZ})$ đảm bảo `0` byte phình dữ liệu).
3. **Lớp 3 (`midas-store::MidasClassifier`)**: Theo dõi khoảng thời gian cập nhật $\Delta t$ của từng khóa và phân tách vào $K = 4$ luồng tuổi thọ Markov (`HotMetadata = 0`, `WarmMutable = 1`, `CoolData = 2`, `ColdArchive = 3`) tương thích chuẩn NVMe `FDP`.
4. **Lớp 4 (`midas-store::SuperblockStore` & `LearnedIndex`)**: Gom tuần tự các chunk biến thiên của từng luồng vào các **Superblock căn lề `2 MiB` (`2,097,152 B`)**, lập chỉ mục vị trí bằng đoạn tuyến tính có chặn sai số ($\pm \varepsilon$) `LeaFTL` `LearnedIndex` (`28 B/đoạn`), và commit nguyên tử một lần ở đuôi tệp (**Zero-Journal Atomic Footer** với magic `b"FLSHSTRM"` + kiểm tổng 64-bit).
5. **Lớp 5 (`nand-womv`)**: Mô phỏng và khai thác mã hóa đồng dư điện áp đơn điệu QLC `WOM-v` $q = 16$ mức, cho phép ghi đè tại chỗ trang nóng/metadata mà không cần xóa khối.

---

## 4. Phân tích Toán học Hình thức (7 Định lý & Chứng minh Xây dựng)

Toàn bộ các định lý dưới đây được neo trực tiếp vào thông số vi kiến trúc thực tế của hệ thống kiểm chứng (`i5-8250U`: $C_{\text{L1d}} = 32\text{ KiB/nhân}$, $W_{\text{L1}} = 8$, $S_{\text{L1}} = 64$ tập VIPT, $L_{\text{CL}} = 64\text{ B}$, $\text{LFB}_{\text{core}} = 10$, $C_{\text{L3}} = 6\text{ MiB}$; Flex-Mode DDR4-2400: $M_A = 4\text{ GiB}, M_B = 8\text{ GiB}, B_{\text{2ch}} = 38.4\text{ GB/s}, B_{\text{1ch}} = 19.2\text{ GB/s}$; Song GPU `Group-32 INT4`: $0.5645\text{ B/phần tử}$).

### 4.1 Định lý 1: Trần Băng Thông Nội Thanh Ghi SIMD & GPU VGPR Đối Lập Cận Suy Thoái Ghi Trả Vật Chất Hóa

**Định lý 1.** *Xét một toán tử giới hạn bởi băng thông bộ nhớ xử lý $N \gg C_{\text{L3}}$ byte dữ liệu logic được lưu ở tỉ số nén $\text{CR} = N / N_{\text{comp}} > 1$ trên bus bộ nhớ có băng thông bền vững $B_{\text{mem}}$ (`DRAM` hoặc `VRAM`) và thông lượng đường ống thanh ghi ALU là $B_{\text{ALU}}$ (`AVX2` hoặc `VGPR`+`__local` trên GPU).*
1. *(Hình phạt Giải nén Vật chất hóa): Mọi kiến trúc hai pha giải nén dữ liệu ra bộ đệm bộ nhớ có chính sách `WB/WA` (hoặc tensor VRAM toàn cục) trước khi tính toán đều phải truyền qua bus vật lý tối thiểu:*
   $$V_{\text{mat}}(N) = \left(1 + \frac{1}{\text{CR}} + \gamma_{\text{mem}}\right) N > N, \qquad \gamma_{\text{mem}} \in \{0, 1, 2\}$$
   *trong đó $\gamma_{\text{mem}} = 0$ ứng với giải nén ngay khi page-fault và đọc tức thì trong L1d có triệt tiêu RFO (vẫn tốn $N$ byte ghi trả bẩn khi tràn L3), $\gamma_{\text{mem}} = 1$ ứng với ghi non-temporal ra bộ đệm ngoài LLC rồi đọc lại (`1/CR` đọc + `1` ghi + `1` đọc lại — khớp chính xác với `GPU Unfused Dequant + GEMV` truyền $(2 + 1/\text{CR})N = 2.141\,N$ tại $\text{CR} = 7.09$), và $\gamma_{\text{mem}} = 2$ ứng với ghi WB/WA thông thường ngoài LLC (`+1` đọc RFO). Hệ quả là băng thông xử lý logic hiệu dụng luôn bị chặn nghiêm ngặt dưới băng thông bộ nhớ thô với mọi $\text{CR} \in (1, \infty)$:*
   $$B_{\text{eff, mat}} \le \frac{B_{\text{mem}}}{1 + \frac{1}{\text{CR}} + \gamma_{\text{mem}}} \le \frac{\text{CR}}{\text{CR} + 1}\, B_{\text{mem}} < B_{\text{mem}}$$
2. *(Trần Băng thông Luồng Nội Thanh Ghi): Nếu quá trình giải mã và tích lũy toán tử diễn ra hoàn toàn trong thanh ghi kiến trúc SIMD/VGPR (`0` lệnh ghi trung gian ra ngoài bộ tích lũy cố định trong L1d/`__local`), tổng lưu lượng bus vật lý sụp xuống đúng $V_{\text{reg}}(N) = \frac{1}{\text{CR}} N$ (`dirty writeback = 0`, `RFO = 0`), dịch chuyển cường độ số học vật lý sang phải $\text{CR}$ lần ($I_{\text{phys}} = \text{CR} \cdot I_{\text{alg}}$) và đạt băng thông logic xác lập:*
   $$B_{\text{eff, reg}} = \min\!\left(\text{CR} \cdot B_{\text{mem}},\; B_{\text{ALU}}\right)$$
   *Khi $\text{CR} > 1$ và $B_{\text{ALU}} > B_{\text{mem}}$, hệ thống phá vỡ trần băng thông vật lý của bus bộ nhớ: $B_{\text{eff, reg}} > B_{\text{mem}}$.*
3. *(Nhân tử hóa Đại số Nhóm trong `__local` SRAM trên GPU): Với phép nhân `INT4` GEMV bất đối xứng nhóm $G = 32$ ($w_j = s_g q_j + m_g$), biến đổi $\sum_{j=0}^{G-1} (s_g q_j + m_g) x_j = s_g \sum_{j=0}^{G-1} q_j x_j + m_g \sum_{j=0}^{G-1} x_j$ với `x_gsum[g]` tiền tính một lần cho cả workgroup giúp giảm số phép FP32 FMA mỗi trọng số từ $2$ xuống $1 + \frac{2}{G} = 1.0625$ (giảm $1.88\times$ tải FP32 ALU), nâng trần $B_{\text{ALU}}$ trên các GPU ít nhân tính toán.*

*Chứng minh.* (1) Để khôi phục $N \gg C_{\text{L3}}$ byte logic, bộ điều khiển bộ nhớ bắt buộc phải đọc $N_{\text{comp}} = N/\text{CR}$ byte nén. Việc ghi $N$ byte giải nén ra bộ nhớ ảo/VRAM toàn cục đánh dấu bẩn $N / L_{\text{CL}}$ dòng cache (hoặc phát $N$ byte ghi VRAM). Vì $N \gg C_{\text{L3}}$, tối thiểu $N - C_{\text{L3}} \approx N$ byte bẩn bị trục xuất khỏi LLC và buộc phải ghi trả xuống DRAM ($\gamma_{\text{mem}}=0$); nếu bộ đệm trung gian vượt LLC/L2 trước khi nhân tiêu thụ chạy, nhân tiêu thụ phải đọc lại $N$ byte từ DRAM/VRAM ($\gamma_{\text{mem}}=1$), cộng thêm $N$ byte đọc `RFO` nếu ghi bằng lệnh store WB/WA chuẩn ($\gamma_{\text{mem}}=2$). Lấy $N$ chia cho $t_{\text{bus}} \ge V_{\text{mat}}(N)/B_{\text{mem}}$ cho trực tiếp $B_{\text{eff, mat}} \le \frac{B_{\text{mem}}}{1 + 1/\text{CR} + \gamma_{\text{mem}}} < B_{\text{mem}}$. (2) Trong các nhân nội thanh ghi của VMem, mọi truy cập bộ nhớ trên $[0, N_{\text{comp}})$ đều chỉ đọc (`vmovdqu` / OpenCL `vload4`), dữ liệu bung tạm thời chỉ tồn tại trên tệp thanh ghi vật lý PRF 168 mục của CPU hoặc VGPR/LDS của GPU; do đó số byte ghi trả bẩn bằng $0$ và $V_{\text{reg}}(N) = N/\text{CR}$. Khi bộ tiền nạp phần cứng L1d/L2 và cửa sổ loạn thứ tự ROB/LFB (hoặc bộ lập lịch wavefront của GPU) chồng lấp thời gian nạp bộ nhớ ($t_{\text{mem}} = \frac{N}{\text{CR} \cdot B_{\text{mem}}}$) với thời gian tính toán thanh ghi ($t_{\text{ALU}} = \frac{N}{B_{\text{ALU}}}$), thời gian hoàn thành ở trạng thái xác lập là $t_{\text{wall}} = \max(t_{\text{mem}}, t_{\text{ALU}})$, suy ra $B_{\text{eff, reg}} = \min(\text{CR}\cdot B_{\text{mem}}, B_{\text{ALU}})$. Ngay cả dưới cận nối tiếp bảo thủ không chồng lấp $t_{\text{serial}} = t_{\text{mem}} + t_{\text{ALU}}$, bất đẳng thức $B_{\text{eff, reg}}^{\text{serial}} > B_{\text{mem}} \iff B_{\text{ALU}} > \frac{\text{CR}}{\text{CR}-1} B_{\text{mem}}$ vẫn thỏa mãn rộng rãi trên AVX2 (`73–237 GB/s` so với `14.5 GB/s` DRAM). (3) Giải lượng tử trực tiếp tốn `mad(q_j, s_g, m_g)` cộng `mad(w_j, x_j, acc)` ($2G = 64$ lệnh FMA/nhóm); đưa $(s_g, m_g)$ ra ngoài chỉ tốn $G$ lệnh `mad((float)q_j, x_j, sub_acc)` cộng $2$ lệnh FMA vô hướng cuối nhóm ($G + 2 = 34$ lệnh FMA). $\blacksquare$

---

### 4.2 Định lý 2: Vực Thẳm Băng Thông Điều Hòa Flex-Mode `4 GiB + 8 GiB` & Điểm Kỳ Dị Hàng Đợi $M/D/1$

**Định lý 2.** *Xét bộ điều khiển bộ nhớ hai kênh bất đối xứng có dung lượng $M_A < M_B$ (`4 GiB + 8 GiB`), băng thông đơn kênh $B_{\text{1ch}}$, miền kênh đôi đối xứng $\mathcal{Z}_{\text{2ch}} = [0, 2M_A)$ có băng thông $B_{\text{2ch}} = 2 B_{\text{1ch}}$, và miền đuôi kênh đơn $\mathcal{Z}_{\text{1ch}} = [2M_A, M_A + M_B)$ ánh xạ độc quyền lên Kênh B. Gọi $\alpha \in [0, 1]$ là tỉ phần lưu lượng trượt LLC rơi vào $\mathcal{Z}_{\text{1ch}}$.*
1. *(Định luật Suy giảm Điều hòa Chặt): Băng thông DRAM cực đại toàn hệ thống bị chặn chặt bởi:*
   $$B_{\text{Flex}}(\alpha) = \frac{B_{\text{2ch}}}{1 + \alpha} = \frac{2 B_{\text{1ch}}}{1 + \alpha}$$
2. *(Điểm Kỳ dị Hàng đợi $M/D/1$ Kênh B): Với tổng tốc độ yêu cầu dòng cache từ CPU là $\Lambda$ và tốc độ phục vụ xác định mỗi kênh IMC là $\mu = B_{\text{1ch}} / L_{\text{CL}}$, độ trễ DRAM kỳ vọng dưới tải bằng:*
   $$T_{\text{DRAM}}(\alpha, \Lambda) = t_0 + \left(\frac{1-\alpha}{2}\right)\frac{\rho_A(\alpha)}{2\mu(1 - \rho_A(\alpha))} + \left(\frac{1+\alpha}{2}\right)\frac{\rho_B(\alpha)}{2\mu(1 - \rho_B(\alpha))}, \quad \rho_A = \frac{(1-\alpha)\Lambda}{2\mu},\; \rho_B = \frac{(1+\alpha)\Lambda}{2\mu}$$
   *Ngay khi $\Lambda \to \Lambda_{\text{crit}}(\alpha) = \frac{2\mu}{1+\alpha} < 2\mu$, Kênh B chạm ngưỡng bão hòa ($\rho_B \to 1^- \implies T_{\text{DRAM}} \to \infty$) làm nghẽn toàn bộ MSHR/LFB của CPU trong khi Kênh A vẫn rảnh ở mức $\rho_A = \frac{1-\alpha}{1+\alpha} < 1$.*
3. *(Điều kiện Bảo toàn Miền Kênh Đôi): Với nền bộ nhớ hệ thống sau thu hồi là $M_{\text{base}}'$ và hệ số nhân dung lượng hiệu dụng của VMem là $\text{CR}_{\text{eff}}$, mọi tập làm việc logic $W_{\text{logical}} \le \text{CR}_{\text{eff}}(2M_A - M_{\text{base}}')$ đều thỏa mãn $U_{\text{phys}} \le 2M_A$, giữ $\alpha = 0$ tuyệt đối.*

*Chứng minh.* (1) Trong $V$ byte truyền qua DRAM, $(1-\alpha)V$ byte thuộc $\mathcal{Z}_{\text{2ch}}$ chia đều $\frac{1-\alpha}{2}V$ cho Kênh A và $\frac{1-\alpha}{2}V$ cho Kênh B, còn toàn bộ $\alpha V$ byte thuộc $\mathcal{Z}_{\text{1ch}}$ đi qua Kênh B. Do đó Kênh B phải tải $V_B = \frac{1-\alpha}{2}V + \alpha V = \frac{1+\alpha}{2}V$ byte với tốc độ $\le B_{\text{1ch}} = B_{\text{2ch}}/2$, tốn thời gian $t \ge \frac{V_B}{B_{\text{1ch}}} = \frac{(1+\alpha)V}{B_{\text{2ch}}} \implies B_{\text{Flex}}(\alpha) = V/t \le \frac{B_{\text{2ch}}}{1+\alpha}$. Chiều ngược lại, thực thi nối tiếp hai pha đạt đúng $\left(\frac{1-\alpha}{B_{\text{2ch}}} + \frac{\alpha}{B_{\text{2ch}}/2}\right)^{-1} = \frac{B_{\text{2ch}}}{1+\alpha}$, chứng tỏ cận chặt. (2) Tách luồng Poisson $\Lambda$ theo xác suất định tuyến $p_A = \frac{1-\alpha}{2}$ và $p_B = \frac{1+\alpha}{2}$ cho $\Lambda_A = p_A \Lambda, \Lambda_B = p_B \Lambda$. Áp dụng công thức Pollaczek–Khinchine cho hàng đợi $M/D/1$ ($\sigma_S^2 = 0$, $W_{q,c} = \frac{\rho_c}{2\mu(1-\rho_c)}$) thu được phương trình độ trễ phân kỳ khi $\rho_B(\alpha) \to 1^-$. (3) $U_{\text{phys}} = M_{\text{base}}' + W_{\text{logical}}/\text{CR}_{\text{eff}} \le 2M_A$ đặt $100\%$ khung trang trong $\mathcal{Z}_{\text{2ch}}$ ($\alpha = 0$). $\blacksquare$

---

### 4.3 Định lý 3: Tối Ưu Lagrangian `VarWidthPFOR`, Lọc Lõi `0` Lần Đọc Bản Vá & Tách Đôi `vpmaddubsw` Không Bão Hòa

**Định lý 3.** *Xét khối $B$ gồm $|B| \le 1024$ số nguyên `u32` có giá trị nền $\text{base}_B = \min_{i \in B} x_i$, độ lệch $\delta_i = x_i - \text{base}_B \ge 0$, tập độ rộng ứng viên $\mathcal{W} = \{0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32\}$, trần bão hòa $M_b = 2^b - 1$ ($M_0 = 0$), và phân rã chính xác $x_i = \text{base}_B + s_i + P_i$ với $s_i = \min(\delta_i, M_b)$ (đệm $s_i = 0$ cho $i \in [|B|, 1024)$) và $P_i = \max(0, \delta_i - M_b)$ lưu dưới dạng mảng tách SoA 6 byte `(u16, u32)` khi $P_i > 0$.*
1. *(Ngưỡng Biên Tách Ngoại Lệ Lagrangian): Cực tiểu hóa $\mathcal{L}(b) = 128 b + 6 E(b) + \lambda_{\text{ALU}}(b)$ với ràng buộc $E(b) = \#\{i \in B : \delta_i > M_b\} \le E_{\max} = 128$ chọn độ rộng hẹp $b_1 < b_2$ ($\Delta b = b_2 - b_1$) khi và chỉ khi:*
   $$E(b_1) - E(b_2) < \frac{128}{6}\,\Delta b + \frac{\lambda_{\text{ALU}}(b_2) - \lambda_{\text{ALU}}(b_1)}{6} \approx 21.33 \cdot \Delta b$$
2. *(Tính Tương Đương Đếm Lõi `0` Lần Đọc Bản Vá): Với mọi ngưỡng lọc $\text{thr}$ có độ lệch tịnh tiến $T = \text{thr} - \text{base}_B$ nằm trong miền lõi $1 \le T \le M_{b^*}$, số phần tử thỏa mãn khớp chính xác tuyệt đối:*
   $$\#\big\{i \in [0, |B|) : x_i \ge \text{thr}\big\} \equiv \#\big\{i \in [0, 1024) : s_i \ge T\big\}$$
   *mà **không cần đọc bất kỳ byte nào** của danh sách bản vá `(patch_indices, patch_extra_deltas)`; ngược lại khi $T > M_{b^*}$ (`T <= max_delta_B`), thuật toán bỏ qua `100%` mảng lõi đóng gói và chỉ đếm các bản vá thỏa $P_p \ge T - M_{b^*}$.*
3. *(Bổ đề Tách Đôi `vpmaddubsw` Không Tràn Dấu 16-Bit): Với tích vô hướng có lọc phi rẽ nhánh giữa byte không dấu đã áp mặt nạ $\tilde{x} \in [0, 255]$ và trọng số có dấu $w \in [-128, 127]$, phép tách $\tilde{x} = x_0 + x_1$ qua $x_1 = (\tilde{x} \gg 1) \in [0, 127]$ và $x_0 = \tilde{x} - x_1 \in [0, 128]$ đảm bảo mọi cặp tích lũy trong lệnh AVX2 `vpmaddubsw(x_0, w)` và `vpmaddubsw(x_1, w)` đều nằm gọn trong $[-32768, +32512] \subseteq [\text{i16::MIN}, \text{i16::MAX}]$, triệt tiêu hoàn toàn lỗi cắt cụt bão hòa 16-bit trên toàn miền `[0..255] x [-128..127]`.*

*Chứng minh.* (1) Biến đổi tương đương $\mathcal{L}(b_1) < \mathcal{L}(b_2) \iff 128 b_1 + 6 E(b_1) + \lambda_{\text{ALU}}(b_1) < 128 b_2 + 6 E(b_2) + \lambda_{\text{ALU}}(b_2)$ (với `0.5%` ngoại lệ trên `Dist C`, $\mathbb{E}[E(4)] = 5.12 \ll 21.33 \times 28 = 597.3$, chọn ngay $b^*=4$ và nâng hệ số nén từ $2.52\times$ lên $6.22\times$). (2) Xét $1 \le T \le M_{b^*}$: với mọi phần tử thường ($P_i = 0$), $\delta_i = s_i$ nên $\delta_i \ge T \iff s_i \ge T$; với mọi phần tử ngoại lệ ($P_i > 0$), ta có $\delta_i > M_{b^*} \ge T$ (thỏa $x_i \ge \text{thr}$) và do gán cực đại bão hòa $s_i = M_{b^*} \ge T$ nên cũng tự động thỏa $s_i \ge T$; với mọi khe đệm cuối khối $i \in [|B|, 1024)$, $s_i = 0 < 1 \le T$ nên không bao giờ đếm dư. Do đó hai vế bằng nhau tuyệt đối với `0` lần chạm mảng bản vá. Khi $T > M_{b^*}$, mọi phần tử $P_i = 0$ đều có $s_i \le M_{b^*} < T$ nên chỉ các bản vá $M_{b^*} + P_p \ge T$ mới thỏa mãn. (3) Nếu truyền trực tiếp $\tilde{x}=255, w=-128$ vào `vpmaddubsw`, tổng cặp $255(-128)+255(-128) = -65280$ bị bão hòa sai thành $-32768$. Khi tách $x_0 \in [0, 128], x_1 \in [0, 127]$, cực tiểu và cực đại của cặp tích cho $x_0$ là $\min = 128(-128) + 128(-128) = -32768 = \text{i16::MIN}$ và $\max = 128(127) + 128(127) = +32512 \le +32767 = \text{i16::MAX}$ (và chặt hơn nữa $[-32512, +32258]$ cho $x_1$), nên mở rộng qua `vpmaddwd(..., 1)` sang `i32` là chính xác từng bit. $\blacksquare$

---

### 4.4 Định lý 4: Cận Ô Nhiễm Cache VIPT Của `BDI` Dưới Trang $O(1)$ & Tính Lồi Độ Trễ `AMAC` Theo Định Luật Little

**Định lý 4.** *Trên nhân vi xử lý có $C_{\text{L1d}} = 32\text{ KiB}$ ($M_{\text{lines}} = 512$ dòng, $S_{\text{L1}} = 64$ tập VIPT, $W_{\text{L1}} = 8$ đường, $L_{\text{CL}} = 64\text{ B}$) và $\text{LFB}_{\text{core}} = 10$ bộ đệm điền dòng:*
1. *(Độ phức tạp Dưới trang & Ô nhiễm VIPT L1d): Đọc một từ `8 B` từ trang nén `LZ4` `4096 B` đòi hỏi $\Theta(P)$ lệnh máy và nạp/ghi $64 + \lceil 64/\text{CR} \rceil$ dòng L1d quét qua toàn bộ $64/64$ tập VIPT, gây ô nhiễm $\Phi_{\text{L1d}}^{\text{LZ4}}(1) = \frac{1 + 1/\text{CR}}{8}$ ($16.8\%$ tại $\text{CR}=3$; xóa sạch $100\%$ L1d chỉ sau $\le 7$ trang khác nhau). Ngược lại, `BdiPage::read_u64` chỉ thực thi $\Theta(1)$ lệnh ($\le 14$ lệnh) và chạm tối đa $2$ dòng cache (`1` dòng thư mục + $\le 1$ dòng payload, `0` dòng đệm xuất), chặn mức ô nhiễm đơn lẻ ở $\Phi_{\text{L1d}}^{\text{BDI}}(1) \le \frac{2}{512} = \mathbf{0.39\%}$ (**thấp hơn $43\times$**) và giữ nguyên $\ge 96.92\%$ dữ liệu nóng trong L1d sau $k = 8$ truy vấn ngẫu nhiên.*
2. *(Độ trễ Lồi của `AMAC` & Cửa sổ Độ rộng Nhóm Giải tích): Khi `AMAC` 3 tầng đan xen $G$ chuỗi con trỏ độc lập ngoài L3 (độ trễ trượt DRAM trung bình $T_{\text{DRAM}} \approx 88\text{ ns}$, chi phí ALU/prefetch mỗi tầng $T_{\text{CPU}} \approx 9.5\text{ ns}$), Định luật Little chặn mức Song song Bộ nhớ đơn nhân tối đa tại:*
   $$\text{MLP}_{\text{analytic}} = \min\!\left(\text{LFB}_{\text{core}},\; \frac{T_{\text{DRAM}}}{T_{\text{CPU}}}\right) = \min\!\left(10,\; \frac{88.0}{9.5}\right) \approx \mathbf{9.26\times}$$
   *đồng thời điều kiện giữ $3G$ dòng tiền nạp đang bay trên $S_{\text{L1}} = 64$ tập VIPT không bị tự trục xuất sớm theo phân phối Poisson ($\Pr[\text{Poisson}(3G/64) > W_{\text{L1}}] < 10^{-3} \iff \mu \le W_{\text{L1}}/4 = 2$) đòi hỏi $G \le G_{\text{VIPT}} = \lfloor 128/3 \rfloor = 42$, kết hợp giới hạn hàng đợi MSHR/LFB cho $G_{\max,\text{analytic}} = 16$, tạo thành đường cong độ trễ hình chữ U (lồi) đạt cực tiểu tại $G^* \in [8, 16]$.*

*Chứng minh.* (1) Các token độ dài biến thiên và tham chiếu lùi đệ quy $\text{out}[x] = \text{out}[x - D_r]$ của LZ4 buộc phải giải mã tuần tự từ đầu trang ($\mathbb{E}[j] = (P-1)/2 = \Theta(P)$). Do $4096\text{ B} = 64 \times 64\text{ B}$ quét trọn các bit chỉ mục tập `[11:6]`, bộ đệm đầu ra `4 KiB` ghi đè đúng `1` đường trên toàn bộ `64/64` tập VIPT (cộng $\lceil 64/\text{CR} \rceil$ tập đầu vào), làm già tuổi LRU toàn bộ L1d và trục xuất cả 8 đường sau $\lceil 8/(1+1/\text{CR}) \rceil \le 7$ lần đọc. `BdiPage` tra bảng tĩnh `H_dir[off >> 6]` trong $O(1)$ và cộng `base + delta[lane]` trong thanh ghi ($\le 1$ dòng payload vì $s_i \le 64\text{ B}$), bảo toàn nguyên vẹn $62/64$ tập VIPT; sau $k$ truy vấn phân phối đều, tỉ lệ trục xuất kỳ vọng $\le 1 - (1 - 2/512)^k \le k/256$. (2) Theo Định luật Little ($L = \lambda W$), duy trì $L \le \text{LFB}_{\text{core}} = 10$ yêu cầu đồng thời trong cửa sổ $T_{\text{DRAM}}$ cho tốc độ hoàn tất $\lambda \le \min(\text{LFB}_{\text{core}}/T_{\text{DRAM}}, 1/T_{\text{CPU}}) \implies \text{MLP} \le 9.26\times$. Khi $G$ vượt ngưỡng MSHR/LFB và tải mỗi tập $\mu = 3G/64$ tăng cao, các dòng được `_mm_prefetch` ở Stage 0/1 bị đẩy khỏi L1d trước khi vòng lặp quay lại Stage 2, làm đường cong $T_{\text{hop}}(G)$ vòng lên sau điểm tối ưu $G^* \in \{8, 16\}$. $\blacksquare$

---

### 4.5 Định lý 5: Tính Tương Thích Pareto Của `MinEdp` & Cận Trực Tuyến Ski-Rental Rời Rạc $(2 + \delta_E/E_{\text{mig}})$

**Định lý 5.** *Giả sử mỗi điểm cấu hình `(Codec, Threads)` $p \in \mathcal{K}$ có độ trễ và năng lượng gói đo được dương nghiêm ngặt $(T(p), E_{\text{pkg}}(p)) \in \mathbb{R}_{>0}^2$, với biên Pareto $\mathcal{P} = \{p \in \mathcal{K} : \nexists q \in \mathcal{K},\; q \prec p\}$.*
1. *(Tính Thuộc Biên Pareto của `MinEdp`): Mọi nghiệm tối ưu toàn cục $p^* \in \arg\min_{p \in \mathcal{K}} \text{EDP}(p) = E_{\text{pkg}}(p) \cdot T(p)$ bắt buộc thuộc biên Pareto $\mathcal{P}$.*
2. *(Cận Cạnh tranh Rời rạc Chính xác của Ski-Rental Phản ứng): Xét bộ lập lịch trực tuyến xuất phát tại cấu hình chi phí cao $p_0$ ($\Phi_0$/kỷ nguyên) so với cấu hình tối ưu $p^*$ ($\Phi^* < \Phi_0$, mức tiết kiệm mỗi kỷ nguyên $\delta_E = \Phi_0 - \Phi^* > 0$, chi phí chuyển đổi $E_{\text{mig}} > 0$). Tích lũy độ hối tiếc suy giảm $R_t = \max(0,\; \alpha R_{t-1} + (\Phi_{t}(p_{\text{cur}}) - \Phi_{t}(p^*)))$ và chỉ chuyển đổi tại kỷ nguyên đầu tiên $t_0$ thỏa $R_{t_0} \ge (1 + \gamma) E_{\text{mig}}$ đảm bảo:*
   - *Với $\alpha = 1, \gamma = 0$ trên mọi chân trời chưa biết trước $L \in \mathbb{N}^+$, tỷ số cạnh tranh thỏa mãn cận rời rạc chặt:*
     $$\frac{\text{ALG}(L)}{\text{OPT}(L)} \le 2 + \frac{\delta_E}{E_{\text{mig}}} \qquad \left(\text{và } \frac{\text{ALG}(L)}{\text{OPT}(L)} \le 2 \text{ khi } \frac{E_{\text{mig}}}{\delta_E} \in \mathbb{N}^+\text{ hoặc ở giới hạn liên tục }\delta_E \ll E_{\text{mig}}\right)$$
   - *Dưới tải đối kháng đảo chiều liên tục (`Chẵn: Tải A`, `Lẻ: Tải B`) với mức lợi đơn kỷ nguyên $\Delta_+ < (1+\gamma) E_{\text{mig}}$ và mức phạt ngược pha $\Delta_- \ge \alpha \Delta_+$, cơ chế trễ $(\gamma > 0, \alpha < 1)$ giữ $R_t < (1+\gamma) E_{\text{mig}}\; \forall t$, đạt **`0` lần chuyển đổi dao động**.*

*Chứng minh.* (1) Giả sử phản chứng $p^* \notin \mathcal{P}$, tồn tại $q \prec p^*$ tức $T(q) \le T(p^*)$ và $E_{\text{pkg}}(q) \le E_{\text{pkg}}(p^*)$ với ít nhất một dấu $<$ nghiêm ngặt. Nhân hai vế dương suy ra $E_{\text{pkg}}(q) T(q) < E_{\text{pkg}}(p^*) T(p^*)$, mâu thuẫn! (2) Với $\alpha=1, \gamma=0$, bộ lập lịch phản ứng quan sát hết kỷ nguyên $t$ rồi cập nhật $R_t = t \cdot \delta_E$, nên chuyển đổi ngay sau kỷ nguyên $t_0 = \lceil E_{\text{mig}} / \delta_E \rceil$, thỏa $(t_0 - 1)\delta_E < E_{\text{mig}} \le t_0 \delta_E < E_{\text{mig}} + \delta_E$. Nếu $L < t_0$ thì $L\delta_E < E_{\text{mig}} \implies \text{OPT}(L) = L\Phi_0 = \text{ALG}(L)$ (tỷ số $1$). Nếu $L \ge t_0$, $\text{ALG}(L) = t_0 \Phi_0 + E_{\text{mig}} + (L - t_0)\Phi^* = L\Phi^* + t_0\delta_E + E_{\text{mig}}$, còn $\text{OPT}(L) = \min(L\Phi_0,\; L\Phi^* + E_{\text{mig}})$. Tại chân trời xấu nhất $L = t_0$:
$$\frac{\text{ALG}(t_0)}{\text{OPT}(t_0)} = \frac{t_0 \Phi^* + t_0 \delta_E + E_{\text{mig}}}{\min(t_0 \Phi^* + t_0 \delta_E,\; t_0 \Phi^* + E_{\text{mig}})} \le \frac{E_{\text{mig}} + (E_{\text{mig}} + \delta_E) + t_0 \Phi^*}{E_{\text{mig}} + t_0 \Phi^*} \le 2 + \frac{\delta_E}{E_{\text{mig}}}$$
Khi $E_{\text{mig}}$ chia hết cho $\delta_E$, $t_0 \delta_E = E_{\text{mig}}$ triệt tiêu phần dư rời rạc $+\delta_E/E_{\text{mig}}$ cho cận đúng bằng $2$. Dưới tải đảo pha liên tục, $R_{2m+1} = \max(0, \alpha\Delta_+ - \Delta_-) = 0$ và $R_{2m+2} = \Delta_+ < (1+\gamma)E_{\text{mig}}$, khóa đứng mọi dao động thừa. $\blacksquare$

---

### 4.6 Định lý 6: Khuếch Đại Băng Thông Lý Thuyết Thông Tin, Hội Tụ WAF `MiDAS` & Chỉ Mục Dưới Tuyến Tính `LeaFTL`

**Định lý 6.** *Xét luồng dữ liệu logic $D_{\text{logical}}$ đi qua khử trùng lặp `VectorCDC` ($R_{\text{dedup}} \in [0, 1)$), cổng lấy mẫu `EntropyGate` ($S = 4096\text{ B}, \tau_H = 7.65$), nén sai khác `Odess` ($R_{\text{delta}} \in [0, 1)$), và nén `LZ` ($\text{CR}_{\text{LZ}} \ge 1$) vào các Superblock `2 MiB` phân tách $K=4$ luồng tuổi thọ `MiDAS`, lập chỉ mục bởi $M$ đoạn tuyến tính `LeaFTL` có cận sai số $\varepsilon$.*
1. *(Khuếch đại Bus Không Phình Dữ liệu): Mặc dù Nguyên lý Chuồng bồ câu cấm nén không mất mát phổ quát trên chuỗi bit ngẫu nhiên đều, `reduce_chunk_verified` + `EntropyGate` chặn chi phí CPU kiểm tra dữ liệu không nén được ở mức $O(1)$ ($\Theta(S)$) với $|C_{\text{out}}| \le |C_{\text{in}}|$ tuyệt đối (`0` phình dữ liệu), đồng thời nâng băng thông hiệu dụng trên dữ liệu có cấu trúc lên $T_{\text{eff}} = \frac{B_{\text{bus}} \cdot \text{CR}_{\text{LZ}}}{(1 - R_{\text{dedup}})(1 - R_{\text{delta}})} \gg B_{\text{bus}}$.*
2. *(Hóa giải Nghịch lý Dedup–WAF): Dưới thu gom rác tham lam với tỉ lệ trang hợp lệ $u \in [0, 1)$, $\text{WAF}_{\text{GC}} = \frac{1}{1 - u}$ (và nếu ghi các chunk nhỏ kích thước trung bình $\bar{c} < P_{\text{NAND}}$ trực tiếp xuống trang flash mà không gom Superblock thì $\text{WAF}_{\text{subpage}} = \frac{P_{\text{NAND}}}{\bar{c}(1-u)} \gg 10$). Việc cô lập dữ liệu theo cường độ vô hiệu hóa $\lambda_0 \gg \lambda_1 \gg \lambda_2 \gg \lambda_3$ vào $K=4$ luồng Superblock `2 MiB` đồng nhất tạo phân phối hợp lệ hai đỉnh ($e^{-\lambda_k T_k} \to 0$ khi thu hồi khối nóng, không kích hoạt GC trên khối lưu trữ lạnh), kéo $\bar{u}_{\text{victim}} \to 0$ và đưa WAF hệ thống hội tụ về:*
   $$\text{WAF}_{\text{sys}} = \frac{1 + \epsilon_{\text{pad}} + \epsilon_{\text{footer}}}{1 - \bar{u}_{\text{victim}}} \longrightarrow 1 + \epsilon_{\text{pad}} + \epsilon_{\text{footer}} \approx \mathbf{1.00}$$
3. *(Không gian DRAM Dưới tuyến tính `LeaFTL` & `0` Đọc Flash Kép): Phân hoạch $N$ vị trí chunk đã sắp xếp thành $M = N / \bar{L} \ll N$ đoạn tuyến tính $\hat{y}_k(x) = \lfloor a_k x + b_k \rfloor$ thỏa $|\hat{y}_k(x_i) - y_i| \le \varepsilon$ nén dung lượng chỉ mục DRAM từ $\Theta(N)$ xuống $\mathcal{M}_{\text{LeaFTL}} = 28M = O(N/\bar{L})$ byte, đảm bảo tra cứu chính xác $100\%$ trong thời gian $O(\log M + \log \varepsilon)$ với **$\text{Flash Double-Reads} = 0$** và commit qua đuôi nguyên tử với **$\text{WAF}_{\text{journal}} = 0$**.*

*Chứng minh.* (1) Tổng số chuỗi nhị phân ngắn hơn $n$ bit là $\sum_{k=0}^{n-1} 2^k = 2^n - 1 < 2^n$, chứng minh không thể nén mọi chuỗi; việc chọn $\arg\min(|C_{\text{Raw}}|, |C_{\text{LZ}}|, |C_{\text{Delta}}|, |C_{\text{Delta+LZ}}|)$ bảo đảm $|C_{\text{out}}| \le |C_{\text{Raw}}|$, và ước lượng $\hat{H}_S$ trên $\min(|C|, 4096)$ byte chỉ tốn $\Theta(4096 + 256) = O(1)$. Truyền $D_{\text{wire}} = D_{\text{logical}}(1-R_{\text{dedup}})(1-R_{\text{delta}})/\text{CR}_{\text{LZ}}$ qua bus $B_{\text{bus}}$ với ghi tuần tự $2\text{ MiB}$ ($\Delta t_{\text{IO}} \to 0$) cho ngay $T_{\text{eff}}$. (2) Xóa khối nạn nhân $P$ trang có $uP$ trang sống buộc phải chép lại $uP$ trang để thu về $(1-u)P$ trang trống ròng $\implies \text{WAF}_{\text{GC}} = \frac{P}{(1-u)P} = \frac{1}{1-u}$ (và ghi rời rạc chunk $\bar{c} \ll 4096\text{ B}$ làm nhân thêm hệ số $4096/\bar{c}$, giải thích chính xác kết quả thực nghiệm `WAF = 62.079`!). Khi gom Superblock `2 MiB` tách $K=4$ luồng, chi phí RMW triệt tiêu ($\Delta\text{WAF}_{\text{RMW}} = 0$) và các khối nóng hết hạn đồng loạt ($\bar{u}_{\text{victim}} \to 0$). (3) Tìm kiếm nhị phân trên $M$ đoạn rời nhau tốn $O(\log M)$, và sai số $|\hat{p} - p_{\text{true}}| \le \varepsilon$ đóng khung vị trí thật trong cửa sổ $2\varepsilon + 1$ phần tử tốn $O(\log \varepsilon)$ hoàn toàn trong DRAM (`0` đọc bảng ánh xạ từ flash, `0` ghi WAL journal). $\blacksquare$

---

### 4.7 Định lý 7: Mã Hóa Đồng Dư Đơn Điệu $q=16$ QLC `WOM-v` & Chuỗi Markov Hấp Thụ ($\mathbb{E}[G] = 10.1112$)

**Định lý 7.** *Xét ô nhớ QLC NAND $q = 16$ mức điện áp ($\mathcal{V} = \{0, \dots, 15\}$, ràng buộc vật lý không giảm $v^{(t)} \ge v^{(t-1)}$ giữa hai lần xóa khối) mã hóa ký hiệu 2-bit $s_t \in \{0, 1, 2, 3\}$ theo quy tắc đồng dư đơn điệu $v^{(t)} = \min\{v \in \{0,\dots,15\} : v \ge v^{(t-1)} \land v \equiv s_t \pmod 4\}$ và giải mã $O(1)$ qua $s_t = v^{(t)} \bmod 4$.*
1. *(Cận dưới Xác định Trường hợp Tệ nhất): Xuất phát từ trạng thái xóa $v^{(0)} = 0$, **mọi** chuỗi đối kháng bất kỳ gồm **$G_{\text{worst}} = 5$** lần ghi đè liên tiếp đều thành công `100%` với **`0` lần xóa khối**.*
2. *(Số Thế hệ Kỳ vọng Chính xác theo Chuỗi Markov Hấp thụ): Với nguồn ký hiệu cập nhật phân phối đều độc lập, kỳ vọng số thế hệ ghi đè không xóa trên mỗi ô nhớ trước khi chạm ngưỡng bão hòa điện áp bằng chính xác:*
   $$\mathbb{E}[G] = E(0) = \frac{198{,}771{,}367}{19{,}658{,}568} \approx \mathbf{10.1112}\text{ thế hệ}$$
   *tạo ra tỷ số giảm tổng số lần xóa khối theo cấp số nhân:*
   $$\frac{E_{\text{VMem}}}{E_{\text{Baseline}}} = \left[\frac{(1 - R_{\text{dedup}})(1 - R_{\text{delta}})}{\text{CR}_{\text{LZ}}}\right] \cdot \left[\frac{1 + \epsilon_{\text{pad}}}{\text{WAF}_{\text{base}}}\right] \cdot \left[\frac{1}{G_{\text{eff}}}\right] \ll 1$$

*Chứng minh.* (1) Lần ghi đầu tiên đưa $v^{(0)}=0 \mapsto v^{(1)} \in \{0, 1, 2, 3\} \le 3$. Mỗi thế hệ kế tiếp $g \ge 2$ tăng mức điện áp thêm tối đa $\Delta_g = (s_g - v^{(g-1)}) \bmod 4 \in \{0, 1, 2, 3\} \le 3$. Do đó sau $g$ lần ghi, $v^{(g)} \le 3 + 3(g - 1) = 3g \le 15$ với mọi $g \le 5$, bảo chứng cứng $G_{\text{worst}} = 5$ thế hệ ghi đè toàn trang không xóa. (2) Với ký hiệu đều, $\Delta \sim \mathcal{U}\{0, 1, 2, 3\}$, trong đó bước nhảy $i + \Delta > 15$ rơi vào trạng thái bão hòa hấp thụ. Gọi $E(i)$ là số lần ghi thành công kỳ vọng kể từ mức $i \in \{0, \dots, 15\}$. Tại biên trên $i \in \{13, 14, 15\}$:
$$E(15) = \frac{1}{4}\big(1 + E(15)\big) \implies E(15) = \frac{1}{3}, \qquad E(14) = \frac{1}{4}\big(1 + E(14)\big) + \frac{1}{4}\big(1 + E(15)\big) \implies E(14) = \frac{7}{9}$$
$$E(13) = \frac{1}{4}\big(1 + E(13)\big) + \frac{1}{4}\big(1 + E(14)\big) + \frac{1}{4}\big(1 + E(15)\big) \implies E(13) = \frac{37}{27}$$
Với mọi $0 \le i \le 12$, cả 4 bước chuyển $\Delta \in \{0, 1, 2, 3\}$ đều hợp lệ ($i + \Delta \le 15$), thỏa hệ truy hồi tuyến tính:
$$E(i) = 1 + \frac{1}{4}\sum_{\Delta=0}^{3} E(i + \Delta) \iff E(i) = \frac{4}{3} + \frac{1}{3}\big(E(i+1) + E(i+2) + E(i+3)\big)$$
Giải lùi từ $i = 12$ về $i = 0$ cho nghiệm hữu tỷ chính xác $E(0) \approx 10.111182 \approx \mathbf{10.1112}$ (khớp sát xấp xỉ Wald $15 / 1.5 = 10.0$). Nhân gộp hệ số giảm dữ liệu dây, hệ số triệt tiêu WAF của `MiDAS` và hệ số tái sử dụng tại chỗ $G_{\text{eff}}$ của `WOM-v` cho trực tiếp công thức giảm số lần xóa khối tích nhân. $\blacksquare$

---

## 5. Triển khai Hệ thống Không Phụ thuộc Ngoài (Zero-Dependency Engineering)

Triết lý kỹ thuật cốt lõi của VMem là **khả năng kiểm toán dọc toàn phần**: toàn bộ **23 crate** trong workspace được viết bằng **100% Rust chuẩn (`std` only, `edition = "2021"`, `resolver = "2"`, `0` thư viện bên thứ ba từ `crates.io`)**, biên dịch tất định hoàn toàn ngoại tuyến mà không cần bất kỳ tệp `.lib` hay SDK C/C++ ngoài nào.

### 5.1 Bản đồ Kiến trúc 23 Crate & Ranh giới An toàn Bộ nhớ

| Phân hệ | Crate (`crates/*`) | Chức năng & Nguyên hàm Vi kiến trúc | Ranh giới `unsafe` / Cam kết An toàn |
| :--- | :--- | :--- | :--- |
| **FlashStream (5 Crate)** | `vector-cdc` | Cắt khối cực trị AVX2/scalar không bảng băm + `fast_hash64` + `SHA-256` FIPS 180-4 | Kiểm toán cận mảng AVX2 + test khớp bit scalar |
| | `delta-lz` | `EntropyGate` $O(1)$ ($\tau_H=7.65$) + phác thảo `Odess` + Delta + LZ4 | `100%` Safe Rust (`0 unsafe`) |
| | `midas-store` | `MidasClassifier` ($K=4$ FDP), `SuperblockStore` `2 MiB`, `LeaFTL`, footer `FLSHSTRM` | `100%` Safe Rust (`0 unsafe`) |
| | `nand-womv` | `QlcNandSimulator` (FDP + Greedy GC + `WOM-v` $q=16$) & `UsbTransferSim` | `100%` Safe Rust (`0 unsafe`) |
| | `flashstream-engine` | CLI đa luồng `.fls` `pack` / `unpack` / `sync` & bộ benchmark cắt lớp 5 tầng | `100%` Safe Rust (`0 unsafe`) |
| **HyperRAM v1 (4 Crate)** | `hyperram-simd` | `SimdForArray` (`0..=32b` FoR+AVX2), `BytePlanePage`, `fast_page_hash64` 16 làn | Kiểm toán `#[target_feature(enable = "avx2")]` |
| | `hyperram-pool` | `BdiPage` 6 chế độ (thư mục `128B` $O(1)$), `VirtualRamPool` (`Zero` + `CoW` + tràn LRU) | `100%` Safe Rust (`0 unsafe`) |
| | `hyperram-win11` | X-Ray Flex-Mode `kernel32`/`user32` & thu hồi WS nền `[FG-PROTECTED]` fail-closed | RAII `OwnedHandle` (`CloseHandle`), assert `size_of` x64 |
| | `hyperram-engine` | Cầu nối tràn trang 4 tầng kiểm chứng SHA-256, CLI `status`/`optimize` | `#![forbid(unsafe_code)]` |
| **HyperRAM v2 (8 Crate)** | `hyperram-profiler` | Win32 `pdh.dll` EMI Intel RAPL (`3.6e-9 J`), `RDTSCP`, `QueryThreadCycleTime`, `IOCTL_DISK_PERFORMANCE` | RAII `OwnedPdhQuery` & `OwnedWinHandle` (`0` rò handle) |
| | `hyperram-algebra` | `SplitPlanePfor` (`8+4` tách mặt phẳng vật lý + `vpsadbw` + `QuantizedVectorStore`) | Kiểm toán intrinsic AVX2 |
| | `hyperram-competitors` | Cài đặt AVX2 công bằng cho `NativeU8/16/32`, `FastLanes-1024`, `VortexCascade` | Kiểm toán intrinsic AVX2 |
| | `hyperram-bitslice` | `BsiColumn` (`BitWeaving-V` số học lát bit dọc & lọc khoảng) | Kiểm toán intrinsic AVX2 |
| | `hyperram-jit` | Trình biên dịch mã máy runtime x86-64 VEX AVX2 `W^X` (`JitSplitPlaneFilterSum`) | Hậu kiểm `VirtualQuery == 0x20` + canary Win64 ABI |
| | `hyperram-prefetch` | Vòng tiền nạp 3 tầng `AMAC` (`CompactBdiArena`) & `ConcurrentRamPool` 64 shard | Kiểm toán `_mm_prefetch` |
| | `hyperram-adaptive` | Hiệu chuẩn vi mô `< 5 ms` + mô hình 4 thành phần + `AdaptiveBlockController` Ski-Rental | `100%` Safe Rust (`0 unsafe`) |
| | `hyperram-v2` | Kiểm chứng nhiệt/RAPL 60s, quét `4 GiB`, đối đầu SSD thật, `HyperColumnDB` & `HyperVectorKV` | Điều phối `100%` Safe Rust |
| **HyperRAM v3 & HyperVRAM (6 Crate)** | `hyperram-varpfor` | `VarWidthPforColumn` Lagrangian 13 mức + bản vá SoA cực đại bão hòa | Kiểm toán AVX2 `vpshufb`/`vpsadbw` + chuyển vị 8 làn |
| | `hyperram-jit-fusion` | Dung hợp không vật chất hóa `W^X` `JitFusedFilterGroupBySum` & `JitFusedFilterDotI8` | `VirtualQuery == 0x20` + canary inline-`asm!` GPR/XMM6..15 |
| | `hyperram-sched` | `AmacAutoTuner` (quét VIPT/LFB `3.97 ms`) + `EnergyAwareScheduler` RAPL trực tiếp | Safe Rust trên nền profiler/prefetch |
| | `hyperram-faiss-duel` | AVX2 `FaissFlatFp32`, `Sq8`, `Sq4`, `PqAdc` (`16x256` ADC), `IvfSq8` đối đầu `HyperVectorV3` | Kiểm toán intrinsic AVX2 |
| | `hyperram-vram` | Trình nạp động `OpenCL.dll` Song GPU Fused `INT4` GEMV & `KV-Cache` Flash-Decoding | RAII `clRelease*` + tự động lùi an toàn trên CI không GPU |
| | `hyperram-v3` | Bộ kiểm chứng phần cứng tổng hợp 7 hạng mục có rào cản `SuiteMemGuard <= 140 MiB` | Điều phối `100%` Safe Rust |

### 5.2 Trình Biên Dịch Runtime Win64 `W^X` & Kiểm Chứng Canary Thanh Ghi Phần Cứng

Cả `hyperram-jit` và `hyperram-jit-fusion` đều tự xây dựng bộ phát mã máy `X64Assembler` mã hóa trực tiếp tập lệnh x86-64 và tiền tố VEX 3-byte AVX2 theo quy trình `W^X` 5 bước qua `kernel32.dll`:
1. Cấp phát trang `VirtualAlloc(..., PAGE_READWRITE = 0x04)` ($W=1, X=0$) và phủ kín bằng bẫy phần cứng `0xCC` (`INT3`).
2. Ghi mã máy cùng vùng hằng số vector căn lề 32-byte định vị tương đối `RIP-relative` (`[rip + disp32]`). Để không phải đẩy/nạp stack trong vòng lặp trong, con trỏ tham số được đỗ trực tiếp vào thanh ghi khả biến `xmm3..xmm5` (`vmovq xmm4, rcx` — tốn 1 chu kỳ, `0` truy cập bộ nhớ stack) và mọi kernel đều kết thúc bằng `vzeroupper` trước `ret`.
3. Khóa quyền ghi và bật quyền thực thi bằng `VirtualProtect(..., PAGE_EXECUTE_READ = 0x20)` ($W=0, X=1$), kiểm tra `old_protect == 0x04`, gọi ngay `VirtualQuery` xác nhận `mbi.protect == 0x20 != FORBIDDEN_PAGE_EXECUTE_READWRITE (0x40)`, đồng bộ I-cache qua `FlushInstructionCache`, và tự động trả trang qua `VirtualFree(..., 0, MEM_RELEASE)` trong `Drop` (kiểm thử qua 256 chu kỳ biên dịch–chạy–hủy liên tiếp).
4. **Khung Kiểm chứng Canary Phần cứng Inline-`asm!`**: Mọi kernel JIT đều được bọc trong bệ phóng hợp ngữ `call_win64_jit_with_abi_canaries`, nạp 6 mẫu bit 64-bit (`0x5A5A5A5A10000001..6`) vào toàn bộ thanh ghi đa dụng không khả biến (`rbx, rsi, rdi, r12..r15` + con trỏ `r15`), nạp 10 mẫu bit 128-bit khác nhau vào toàn bộ `xmm6..xmm15`, gọi `call rax` chuẩn căn lề stack 16-byte + 32-byte Win64 shadow space, và khẳng định **sai khác XOR bằng `0` bit tuyệt đối** trên cả 17 thanh ghi không khả biến sau khi trở về.

### 5.3 Hiệu Chuẩn Năng Lượng Intel RAPL Sai Số `0.19%` & OpenCL 1.2 Song Hãng Không Cần Link `.lib`

- **Hiệu chuẩn Windows EMI RAPL (`hyperram-profiler`)**: Thay vì đòi hỏi driver Ring-0 đọc thanh ghi MSR (bị chặn bởi lớp bảo mật ảo hóa `VBS=2` / HVCI của Windows 11), `hyperram-profiler` đọc Giao diện Đo đếm Năng lượng chuẩn của Windows (`shared/emi.h`) qua `pdh.dll` (`\Energy Meter(RAPL_Package0_{PKG,PP0,DRAM})\Energy` và `\Power`). Đơn vị gốc của EMI là picowatt-giờ (`1 pWh = 3600 pJ = 3.6e-9 J`). Qua bài đo tải AVX2+DRAM 260.4 ms (`2.230 GHz`, `139.4%` Turbo với cờ `PDH_FMT_NOCAP100`), tổng năng lượng tích lũy khớp với tích phân công suất tức thời (`\Power * dt`) tới **sai số tương đối chỉ `0.19%`** (`PKG: 4.350337 J` so với `4.342213 J` @ `16.706 W`; `DRAM: 0.581208 J` so với `0.580123 J` @ `2.232 W`), kèm kiểm chứng `size_of` tại thời điểm biên dịch (`16B, 80B, 48B, 88B`) và `0` rò rỉ handle sau 64 vòng đóng mở (`GetProcessHandleCount`: `105 -> 101`).
- **Trình nạp Động OpenCL 1.2 Song Hãng (`hyperram-vram`)**: `src/opencl.rs` nạp `C:\Windows\System32\OpenCL.dll` ở runtime qua `LoadLibraryA` + `GetProcAddress`, bọc toàn bộ `cl_context`, `cl_command_queue` (`CL_QUEUE_PROFILING_ENABLE`), `cl_mem`, `cl_program` (tự động trích xuất `CL_PROGRAM_BUILD_LOG` nếu lỗi), `cl_kernel` và `cl_event` trong các kiểu RAII `Drop`. Nhờ tuân thủ nghiêm ngặt chuẩn **OpenCL C 1.2** (`__local` + `barrier(CLK_LOCAL_MEM_FENCE)`), cùng một mã nguồn kernel chạy mượt đồng thời trên cả `AMD Radeon (TM) 520` (`amdocl64.dll`, GCN 1.0 Hainan) và `Intel(R) UHD Graphics 620` (`igdrcl64.dll`, Gen9.5), đồng thời tự động chuyển sang kiểm thử CPU AVX2 an toàn khi chạy trên máy ảo CI đám mây không có GPU.
- **Kỷ luật Chống Phân trang (`<= 140 MiB` Low-Commit Guard)**: Vì máy trạm thường chỉ còn `1.36–2.60 GiB` Virtual Commit trống, mọi bài đo đều chạy tuần tự, gọi `drop()` tường minh ngay sau mỗi phép thử, tách riêng commit nạp DLL trình biên dịch shader OpenCL bằng bước khởi động `4 KiB` (`32x32`), và kiểm soát đỉnh cấp phát qua `SuiteMemGuard` (`<= 107.39 MiB` trên toàn bộ 7 suite v3) kết hợp cờ `-j 2 --test-threads=1` để phân trang OS không bao giờ làm nhiễu số liệu.

---

## 6. Đánh giá Thực nghiệm Phần cứng Toàn diện

Mọi con số báo cáo trong mục này đều được đo trực tiếp trên phần cứng vật lý thật với `0%` số liệu giả lập cho CPU, năng lượng RAPL, Song GPU hay I/O ổ cứng SATA/USB (ngoại trừ nơi ghi rõ sử dụng `QlcNandSimulator` để quan sát trực tiếp mức điện áp 16 trạng thái của ô nhớ QLC và bộ đếm copy nội bộ của FTL GC).

### 6.1 Môi trường Phần cứng & Giao thức Kiểm chứng

- **CPU & Bộ nhớ Chính**: `Intel Core i5-8250U` (Kaby Lake-R `15 W` TDP, `4` nhân vật lý / `8` luồng SMT, `1.60 GHz` cơ sở – `3.40 GHz` Turbo, AVX2+FMA3, **không có AVX-512**; `L1d = 4 x 32 KiB` 8-way 64-set VIPT, `L2 = 4 x 256 KiB`, `L3 = 6.00 MiB` dùng chung; `12.00 GiB` / `11.87 GiB` khả dụng DDR4-2400 cấu hình Asymmetric Flex-Mode `4 GiB ChA + 8 GiB ChB`, Windows 11 x86-64 bật `VBS=2`).
- **Phân hệ Song GPU**:
  - **GPU #0 (Rời)**: `AMD Radeon (TM) 520 (Hainan, GCN 1.0)` — `2.00 GiB (2048 MiB)` GDDR5 VRAM riêng, `5` Compute Units (`320` bộ xử lý luồng), `32 KiB` LDS (`__local`), `OpenCL C 1.2`.
  - **GPU #1 (Tích hợp)**: `Intel(R) UHD Graphics 620 (Gen9.5)` — `4.75 GiB` UMA chia sẻ DDR4, `24` Execution Units, `64 KiB` SLM (`__local`), `OpenCL C 3.0` (chạy cùng mã kernel tương thích `OpenCL C 1.2`).
- **Lưu trữ Vật lý**: Ổ `C:` (`Samsung SSD 870 EVO SATA`) và Ổ `D:` (`JMicron USB` gắn ngoài), đo trực tiếp qua `IOCTL_DISK_PERFORMANCE` (`0x00070020`) + `GetProcessIoCounters`, tự động xóa sạch mọi thư mục tạm qua RAII (`Test-Path == False` sau khi chạy).
- **Đối chiếu Tính Đúng đắn**: `100%` bài đo phân tích, truy vết con trỏ, tràn/khôi phục trang và đồng bộ tệp đều kiểm tra khớp từng bit (`u64` / `SHA-256`) với kết quả thô chưa nén; các kernel GPU `INT4` kiểm chứng độ tương đồng `Cosine >= 0.999` (`0.99955–0.999986` thực tế) so với `FP32` chính xác.

---

### 6.2 Phá Vỡ Bức Tường Băng Thông DDR4, Kiểm Chứng RAPL Liên Tục 60 Giây & Mở Rộng Tới `4 GiB`

#### 6.2.1 Quét Ngoài L3 `128.00 MiB` (`21.33x L3`, `16` Lượt = `2.00 GiB`/Phép Thử) Nội Thanh Ghi AVX2 vs. Raw AVX2
Để buộc `100%` lưu lượng đi qua bus DRAM vật lý với **`0%` gian lận bỏ qua khối (zero block-skipping)**, chúng tôi quét `33,554,432 x u32` (`128.00 MiB` logic; ngay cả dạng nén `4-bit` vẫn chiếm `17.62 MiB = 2.94x L3`, `8-bit` chiếm `33.62 MiB = 5.60x L3`, `12-bit` chiếm `49.62 MiB = 8.27x L3`) và đặt ngưỡng `count_ge` nằm nghiêm ngặt bên trong miền `[base, base + 2^w)` của mọi khối 256 phần tử, đối đầu với baseline `Raw Vec<u32>` AVX2 đã tối ưu unroll `4x` (`128 B/vòng`):

| Biểu diễn Dữ liệu (`128 MiB` Logic) | RAM Vật lý (`so với L3`) | `CR` | `sum_u64` `1T` Logic *(Vật lý)* | `sum_u64` `8T` Bền vững *(Verifier / Turbo Mát)* | `count_ge` `1T` Logic *(Vật lý)* | `count_ge` `8T` Bền vững *(Verifier / Turbo Mát)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw `Vec<u32>` AVX2 (unroll 4x)** | `128.00 MiB` (`21.3x`) | `1.00x` | `8.96` *(`8.96`)* GB/s | `14.13` *(`14.48` / `17.01`)* GB/s | `8.59` *(`8.59`)* GB/s | `12.13` *(`14.53` / `18.07`)* GB/s |
| **`SimdForArray` (`4-bit` AVX2)** | **`17.62 MiB`** (`2.94x`) | **`7.26x`** | **`55.49`** *(`7.64`)* GB/s *(Turbo `93.71`)* | **`98.43`** *(**`128.18`** / **`144.70`**)* GB/s | **`52.54`** *(`7.23`)* GB/s *(Turbo `80.26`)* | **`101.90`** *(**`129.52`** / **`141.50`**)* GB/s |
| **`SimdForArray` (`8-bit` AVX2)** | **`33.62 MiB`** (`5.60x`) | **`3.81x`** | **`29.97`** *(`7.87`)* GB/s *(Turbo `44.78`)* | **`55.52`** *(**`61.79`** / **`60.40`**)* GB/s | **`30.23`** *(`7.94`)* GB/s *(Turbo `40.56`)* | **`50.01`** *(**`61.67`** / **`61.69`**)* GB/s |
| **`SimdForArray` (`12-bit` AVX2)** | **`49.62 MiB`** (`8.27x`) | **`2.58x`** | **`14.87`** *(`5.76`)* GB/s *(Turbo `29.48`)* | **`28.58`** *(`—` / **`44.30`**)* GB/s | `6.74` *(`2.61`)* GB/s *(Turbo `12.45`)* | **`19.05`** *(`—` / **`38.53`**)* GB/s |
| **`BytePlanePage` (Triệt 2 Mặt Hằng)** | **`64.16 MiB`** (`10.7x`) | **`2.00x`** | `4.21` GB/s *(vs. `5.35` Raw 4K)* | **`17.24` GB/s** *(**`22.27`** / **`28.48`** vs. `8.90` Raw)* | `O(1) read_u32`: **`15.0–37.3 Mops/s`** | Khớp `100%` từng bit trên `32,768` trang |

Đúng như dự đoán của Định lý 1, `SimdForArray` khai thác bão hòa bus DRAM Flex-Mode thực tế ở `13.1–14.6 GB/s` đồng thời khuếch đại thông lượng xử lý logic lên **`98.43–129.52 GB/s` (`144.70 GB/s` ở Turbo mát)** tại `4-bit` và **`55.52–61.79 GB/s`** tại `8-bit` — vượt qua cả đỉnh lý thuyết `38.4 GB/s` của Dual-Channel DDR4-2400 từ **`2.56x` đến `3.77x`**.

#### 6.2.2 Thử Thách Nhiệt & Năng Lượng Intel RAPL Liên Tục 60 Giây (`512 MiB` Logic, 8T AVX2)
Để chứng minh lợi thế này không phải hiệu ứng Turbo thoáng qua mà bền vững dưới ngưỡng cắt nhiệt `PL1 = 15 W` của laptop, chúng tôi chạy 8 phân mảnh `SplitPlanePfor` (`512.0 MiB` logic $\to$ `200.0 MiB` vật lý = `2.56x`) liên tục suốt **60.60 giây** ở `100%` tải 8 luồng AVX2 đối chiếu với cửa sổ **10.18 giây** `Raw Vec<u32>` 8T:

| Chỉ số Đo kiểm Phần cứng | `SplitPlanePfor` 8T (`60.60 s` Liên tục) | `Raw Vec<u32>` AVX2 8T (`10.18 s`) | Lợi thế Bền vững |
| :--- | :---: | :---: | :---: |
| **Băng thông Logic (`Mean` / `Min` / `Max` / `StdDev`)** | **`35.07`** / `18.26` / `41.87` / `5.14 GB/s` | **`12.94`** / `9.59` / `14.38` / `1.50 GB/s` | **Nhanh hơn `2.71x` bền vững** |
| **Băng thông DRAM Vật lý (`Mean`)** | `13.70 GB/s` (tỷ lệ phys/log `0.391x`) | `12.94 GB/s` (tỷ lệ phys/log `1.000x`) | Bão hòa hoàn toàn bus DRAM |
| **Xung nhịp CPU Hiệu dụng (`APERF/MPERF`)** | `1.732 GHz` | `1.679 GHz` | Cân bằng nhiệt ổn định `15 W` PL1 |
| **Công suất RAPL `DRAM` / `PP0` (Nhân) / `PKG` (Gói)** | `2.87 W` (`173.89 J`) / `6.87 W` (`416.61 J`) / `11.39 W` (`690.01 J`) | `2.84 W` (`28.95 J`) / `6.14 W` (`62.45 J`) / `10.55 W` (`107.40 J`) | Đo phần cứng trực tiếp `pdh.dll` EMI |
| **Hiệu suất Năng lượng (`Logical GB / Package Joule`)** | **`3.079 GB/J`** (`0.3248 J/GB`) | **`1.225 GB/J`** (`0.8163 J/GB`) | **Cao hơn `2.51x` `GB/Joule`** |
| **Chu kỳ Xung nhịp / Phần tử (`Wall-Cycles/Tuple`)** | **`0.1977 chu kỳ/phần tử`** | **`0.5197 chu kỳ/phần tử`** | **Giảm `2.63x` số chu kỳ** |

#### 6.2.3 Mở Rộng Quy Mô Tập Dữ Liệu (`128 MiB -> 4 GiB` Logic Trong `<= 800 MiB` RAM Vật Lý)
Trong khi `Raw Vec<u32>` phải dừng ở `512 MiB` (`16.33 GB/s`, `131,369` lỗi trang mềm) để bảo vệ trần commit hệ thống, `SplitPlanePfor` mở rộng mượt lên **`1 GiB` (`54.44 GB/s`, `400.0 MiB` vật lý)**, **`2 GiB` (`70.79 GB/s`, `800.0 MiB` vật lý)**, và **`4 GiB` streaming (`61.05 GB/s`, cửa sổ `200.0 MiB`)**, còn `VirtualRamPool` (`BDI + CoW`) giữ trọn **`4 GiB` dữ liệu logic chỉ trong `47.7 MiB` RAM vật lý** (`22,568` lỗi trang) với tốc độ đọc **`32.08 Mops/s`** (tốc độ nạp `3.57 GB/s`).

---

### 6.3 Đấu Trường Đối Thủ (`FastLanes-1024`, `BitWeaving-V`, `VortexCascade`, `NativeU8..U32`) & Chinh Phục `Dist C`

Trên đấu trường `256 MiB` (`42.67x L3`) của `hyperram-v2`, `SplitPlanePfor` và `W^X JIT` dẫn đầu trên `Dist A` (`Uniform 8-bit sum_u64`: **`68.05 GB/s` (`0.542 J`)** so với `FastLanes-1024` `65.83 GB/s` (`0.689 J`) và `NativeU8` `60.84 GB/s`), `Dist B` (`12-bit Offset`: `1T` **`32.93 GB/s` (`0.827 J`)** và `8T` `W^X JIT` **`44.91 GB/s`** so với `FastLanes` `43.52 GB/s` và `VortexCascade` `41.90 GB/s`), và `Dist D` (lọc + tính tổng ở độ chọn lọc `10%–50%`: **`30.24 GB/s` 1T / `44.81 GB/s` 8T** so với `FastLanes` `20.50 / 41.01 GB/s`). Tuy nhiên trên phân phối lệch `Dist C` (`0.5%` ngoại lệ 32-bit), `SplitPlanePfor` cố định `8+4` của v2 (`2.52x`, `45.59 GB/s`) bị thua `FastLanes-1024` (`3.81x`, `64.49 GB/s`) và `VortexCascade` (`3.83x`, `53.95 GB/s`).

**`HyperRAM v3 VarWidthPforColumn`** (`64.00 MiB = 10.67x L3`, `16,777,216 x u32`) giải quyết triệt để điểm yếu này nhờ bộ chọn Lagrangian 13 mức của Định lý 3:

| Chế độ Phân phối Lệch & Bộ Mã Hóa | RAM Vật lý (`CR`) | `sum_u64` `1T` (`GB/s`, `PKG mJ`) | `sum_u64` `8T` (`GB/s`, `PKG mJ`) | `count_ge` `1T` (`GB/s`, `PKG mJ`) | `count_ge` `8T` (`GB/s`, `PKG mJ`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Dist C1` (lõi `4–6b` + `0.5%` 32b): `NativeU32`** | `64.00 MiB` (`1.00x`) | `11.14` (`59.9 mJ`) | `14.09` (`69.3 mJ`) | `11.70` (`48.9 mJ`) | `12.84` (`67.0 mJ`) |
| **`Dist C1`: `HyperRAM v2 SplitPlanePfor`** | `25.40 MiB` (`2.52x`) | `31.76` (**`18.5 mJ`**) | `32.60` (`25.6 mJ`) | **`25.53`** (`31.0 mJ`) | `31.09` (`33.0 mJ`) |
| **`Dist C1`: `FastLanes-1024 PFOR`** | **`10.29 MiB` (`6.22x`)** | `18.08` (`33.9 mJ`) | `31.33` (`32.1 mJ`) | `21.67` (`31.1 mJ`) | `37.26` (**`19.9 mJ`**) |
| **`Dist C1`: `VortexCascade`** | **`10.23 MiB` (`6.26x`)** | `16.68` (`46.3 mJ`) | `32.10` (`34.3 mJ`) | `20.48` (`40.3 mJ`) | **`38.75`** (`26.4 mJ`) |
| **`Dist C1`: `HyperRAM v3 VarWidthPfor`** | **`10.29 MiB` (`6.22x`)** | **`35.66`** (`23.3 mJ`) | **`45.56` (`25.5 mJ`)** | `18.89` (`32.9 mJ`) | `34.75` (`22.6 mJ`) |
| **`Dist C2` (`0/2/4/6/8/12b` + `0.5%` 32b): `NativeU32`** | `64.00 MiB` (`1.00x`) | `8.78` (`84.2 mJ`) | `4.35` (`234.5 mJ`) | `6.65` (`135.8 mJ`) | `12.11` (`51.8 mJ`) |
| **`Dist C2`: `FastLanes-1024 PFOR`** | **`11.46 MiB` (`5.59x`)** | `21.68` (`26.0 mJ`) | `36.71` (`25.2 mJ`) | **`33.80` (`19.3 mJ`)** | `41.18` (**`19.5 mJ`**) |
| **`Dist C2`: `VortexCascade`** | **`11.37 MiB` (`5.63x`)** | `18.90` (`38.3 mJ`) | `32.25` (`33.0 mJ`) | `25.01` (`24.6 mJ`) | **`42.09`** (`24.7 mJ`) |
| **`Dist C2`: `HyperRAM v3 VarWidthPfor`** | **`11.46 MiB` (`5.59x`)** | **`50.42` (`12.9 mJ`)** | **`43.55` (`17.4 mJ`)** | `25.81` (`22.8 mJ`) | `38.67` (`26.1 mJ`) |

`VarWidthPfor` san bằng tỷ lệ nén của `FastLanes-1024` (`6.22x` trên C1 với biểu đồ `[b=4: 8192, b=5: 4096, b=6: 4096]`; `5.59x` trên C2 với phân bổ hoàn hảo `[0,2,4,6,8,12]`) đồng thời đánh bại `FastLanes-1024` trên `sum_u64` tới **`1.97x–2.33x` (`1T`)** và **`1.19x–1.45x` (`8T`)**, giảm `26%–50%` điện năng gói RAPL.

---

### 6.4 Dung Hợp Toán Tử `W^X` AVX2 JIT & Phân Tích Thực Tế `ClickBench` / `HyperColumnDB`

#### 6.4.1 Quét Theo Độ Chọn Lọc (`32.00 MiB = 5.33x L3`, Xác Nhận `VirtualQuery = 0x20`)
Trên `JitFusedFilterGroupBySum` (`8,388,608` hàng, 64 nhóm), gom nhóm một lượt trong L1d nhanh hơn `Unfused` từ **`1.64x` (`1%`: `9.61` vs. `5.87 GB/s`) lên tới `3.47x` (`50%`: `2.54` vs. `0.73 GB/s`, `118.58` vs. `548.73 mJ` = tiết kiệm `4.63x` điện năng)** ở `1T` và **`1.16x -> 2.87x`** ở `8T` (nhanh hơn `Interpreted` `3.40x–5.00x`). Trên `JitFusedFilterDotI8` (`11,184,896` hàng), thuật toán tách đôi `vpmaddubsw` phi rẽ nhánh giữ băng thông phẳng (`10.96–13.81 GB/s`) ở mọi độ chọn lọc trong khi `Unfused` sụp từ `7.01` xuống `1.06 GB/s`, đạt **tăng tốc `10.38x` ở `50%` `1T` (`41.80` vs. `251.97 mJ`)** và **`5.76x` ở `50%` `8T` (`28.35` vs. `238.24 mJ` = giảm `8.40x` năng lượng)**.

#### 6.4.2 Phân Tích Thực Tế `ClickBench` `hits` + Server Telemetry (`4,000,000` Hàng) & `HyperColumnDB` (`50,000,000` Sự Kiện)
Trên bảng `4,000,000` hàng (`95.37 MiB` cột thô $\to$ **`31.29 MiB` kho lõi `VarWidthPfor` = `3.05x`**, hoặc **`42.88 MiB` = `2.22x`** khi tính minh bạch `+11.60 MiB` mảng chiếu phụ trợ cho JIT Q3), kết quả khớp bit-exact ở cả `1T` và `8T`:

| Truy vấn `ClickBench` + Telemetry (`4,000,000` Hàng) | `Raw Columnar` `1T` (`ms`, `GB/s`, `PKG/DRAM mJ`) | **`HyperRAM v3` `1T` (`ms`, `GB/s`, `PKG/DRAM mJ`)** | Tăng tốc `1T` | `Raw` `8T` (`ms`, `GB/s`) | **`HyperRAM v3` `8T` (`ms`, `GB/s`)** | Tăng tốc `8T` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CB-Q1`** (`COUNT WHERE AdvEngineID != 0`, cột nén `14.84x`) | `1.89 ms`, `8.5 GB/s` (`19.5 / 3.1 mJ`) | **`0.09 ms`, `176.9 GB/s` (`1.5 / 0.1 mJ`)** | **`20.92x`** | `1.53 ms`, `10.4` | **`0.82 ms`, `19.6`** | **`1.88x`** |
| **`CB-Q2`** (`SUM(AdvEngineID), SUM(ResolutionWidth)`) | `3.30 ms`, `9.7 GB/s` (`30.1 / 6.0 mJ`) | **`0.59 ms`, `54.5 GB/s` (`7.5 / 1.0 mJ`)** | **`5.62x`** | `2.29 ms`, `14.0` | **`1.82 ms`, `17.6`** | **`1.26x`** |
| **`CB-Q3`** (`Fused W^X JIT Filter + 64-Region GroupBy`) | `28.41 ms`, `1.4 GB/s` (`265.4 / 26.1 mJ`) | **`4.37 ms`, `9.2 GB/s` (`54.6 / 6.7 mJ`)** | **`6.50x`** | `6.59 ms`, `6.1` | **`2.29 ms`, `17.5`** | **`2.88x`** |
| **`CB-Q4`** (`Fused W^X JIT Telemetry Filter + DotI8`) | `14.45 ms`, `0.8 GB/s` (`136.7 / 15.2 mJ`) | **`0.80 ms`, `15.1 GB/s` (`6.8 / 1.7 mJ`)** | **`18.17x`** | `3.56 ms`, `3.4` | **`1.15 ms`, `10.4`** | **`3.09x`** |

Ở quy mô lớn hơn (`HyperColumnDB`: **`50,000,000` sự kiện**, `953.7 MiB -> 318.9 MiB` = nén **`2.99x`**, 8T AVX2), truy vấn gom toàn chuỗi thời gian tăng tốc **`2.03x`** (`24.82 -> 12.23 ms`, giảm `2.39x` PKG Joule), cuộn theo cửa sổ thiết bị tăng tốc **`2.08x`** (giảm `2.84x` năng lượng), và lọc vi phạm đuôi SLA `0.5%` bằng JIT tăng tốc **`3.96x`** (`18.43 -> 4.65 ms`, `43.02 GB/s`, **tiết kiệm `5.28x` năng lượng gói**: `47.56` so với `251.14 mJ/truy vấn`).

---

### 6.5 Tìm Kiếm Vector Lượng Tử Hóa Đối Đầu `FAISS` Theo Iso-Recall (`16,384 x 128d` & `131,072 x 512d`)

Chúng tôi đối chiếu `HyperVectorV3` với 5 kiến trúc chỉ mục chuẩn của `FAISS` (`FlatFp32`, `Sq8`, `Sq4`, `PqAdc M=16x256`, và `IvfSq8 L=64`) trên `16,384 x 128-dim` (`8.00 MiB` FP32, 160 truy vấn, `InnerProduct` & `L2`):

| Chỉ mục / Điểm vận hành | `Recall@1` (IP / L2) | `Recall@10` (IP / L2) | `QPS` (IP / L2) | Độ trễ `P50` (`us`, IP / L2) | Bộ nhớ (`CR`) | Mặt phẳng thấp cắt bỏ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FaissFlatFp32` (AVX2 Chính xác) | `1.0000 / 1.0000` | `1.0000 / 1.0000` | `1,577 / 1,410` | `581.8 / 601.4` | `8,192 KiB` (`1.00x`) | N/A |
| `FaissSq8 (QT_8bit)` | `0.9375 / 1.0000` | `0.9700 / 0.9663` | `2,755 / 1,954` | `337.3 / 460.9` | `2,049 KiB` (`4.00x`) | N/A |
| `FaissSq4 (QT_4bit)` | `0.4437 / 1.0000` | `0.5881 / 0.5962` | `2,735 / 1,605` | `351.5 / 533.3` | `1,025 KiB` (`7.99x`) | N/A |
| `FaissPqAdc (M=16x256 LUT)` | `0.0437 / 0.9437` | `0.1869 / 0.2531` | `5,519 / 5,089` | `166.0 / 167.6` | **`384 KiB` (`21.33x`)** | N/A |
| `FaissIvfSq8 (np=8)` | `0.9750 / 1.0000` | `0.9869 / 0.9819` | `23,066 / 13,816` | `43.2 / 70.0` | `2,145 KiB` (`3.82x`) | N/A |
| `FaissIvfSq8 (np=64, quét cạn kẹt trần)` | `0.9750 / 1.0000` | `0.9869 / 0.9819` *(kẹt)* | `2,874 / 1,921` | `306.4 / 454.5` | `2,145 KiB` (`3.82x`) | N/A |
| **`HyperVectorV3-8+4 @ R@10 >= 0.99`** | **`1.0000 / 1.0000`** | **`0.9912 / 0.9906`** | **`53,353 / 28,473`** | **`18.2 / 34.1`** | `3,296–3,360 KiB` (`2.46x`) | **`88.0% / 64.0%`** |
| **`HyperVectorV3-8+4 @ R@10 -> 1.00`** | **`1.0000 / 1.0000`** | **`1.0000 / 0.9994`** | **`36,529 / 15,401`** | **`26.6 / 60.3`** | `3,296–3,360 KiB` (`2.46x`) | **`90.6% / 59.0%`** |

Tại vùng độ chính xác cao cho RAG/LLM (`Recall@10 >= 0.99` và `1.00`), sai số lượng tử hóa 8-bit khóa cứng `FaissIvfSq8` ở trần `0.9869` (IP) và `0.9819` (L2) ngay cả khi quét cạn toàn bộ `64/64` cụm (`2,686–2,874 QPS` IP / `1,400–1,921 QPS` L2), trong khi `HyperVectorV3` (`4+4` và `8+4`) cắt tỉa `59.0%–96.1%` mặt phẳng thấp để đạt **QPS cao hơn `13.60x–18.56x` trên IP** và **`8.63x–14.82x` trên L2** (nhanh hơn `FaissFlatFp32` `23.2x` tại `Recall@10 = 1.0000`). Trên kho `HyperVectorKV` `256 MiB` (`131,072 x 512d`), chế độ `8+4 Pruned128` đạt **`Recall@10 = 1.000`** tuyệt đối (vượt `INT8` `0.963`) chỉ trong `8.23 ms/truy vấn` (**nhanh hơn `FP32` `3.61x`**) và giảm **`4.03x` năng lượng DRAM** (`16.94` so với `68.21 mJ/truy vấn`).

---

### 6.6 Đánh Giá Song GPU OpenCL `HyperVRAM` (`AMD Radeon 520` + `Intel UHD 620` + `CPU AVX2`)

#### 6.6.1 Nhân `INT4` GEMV Nhóm 32 Nội Thanh Ghi VGPR Trên Cả Hai GPU (`1024 x 2048` & `2048 x 4096`)
- **Ma trận Giải mã Cỡ Vừa (`1024 x 2048`, `8.00 MiB` FP32 $\to$ `1.133 MiB` INT4 = `7.06x`, Cosine = `0.999548`)**:
  - **`AMD Radeon 520` (`2 GiB GDDR5`)**: `HyperVRAM Fused INT4` hoàn tất trong **`0.2897 ms` (`29.00 GB/s` băng thông FP32 logic, `1.145 MiB` VRAM)** — **nhanh hơn `3.06x` so với `GPU FP32` (`0.8866 ms`, `8.012 MiB`)**, **nhanh hơn `5.20x` so với `GPU Unfused Dequant+FP32` (`1.5077 ms`, `9.145 MiB`)**, và **nhanh hơn `1.93x` so với `CPU AVX2+FMA3` (`0.5605 ms`)**.
  - **`Intel UHD 620` (`UMA`)**: `HyperVRAM Fused INT4` đạt **`0.3266 ms` (`25.72 GB/s` logic)** — **nhanh hơn `1.46x` so với `GPU FP32` (`0.4754 ms`)** và **nhanh hơn `5.15x` so với `GPU Unfused` (`1.6825 ms`)**.
- **Ma trận Giải mã Cỡ Lớn (`2048 x 4096`, `32.00 MiB` FP32 $\to$ `4.516 MiB` INT4 = `7.09x`, Cosine = `0.999786`)**:
  - **`Intel UHD 620` (24 EU, nghẽn băng thông UMA ở `16.29 GB/s`)**: `HyperVRAM Fused INT4` (`1.1348 ms`, chỉ đọc `4.19 GB/s` vật lý UMA $\to$ **`29.59 GB/s` logic**) đạt **tăng tốc `1.82x` so với `GPU FP32` (`2.0618 ms`)**, **`6.24x` so với `GPU Unfused` (`7.0824 ms`, `36.539 MiB`)**, và **`2.17x` so với `CPU AVX2` (`2.4669 ms`)**.
  - **`AMD Radeon 520` (5 CU, GDDR5 `30.07 GB/s`)**: `HyperVRAM Fused INT4` (`1.1182 ms`, `30.03 GB/s` logic) hòa tốc độ `1.00x` với `GPU FP32` (`1.1165 ms`; phân tích điểm gãy ALU tại §7.5) nhưng **giảm `7.06x` dung lượng VRAM (`4.539` vs. `32.023 MiB`)** và **nhanh hơn `5.28x` so với `GPU Unfused` (`5.9026 ms`, `36.539 MiB`)**.

#### 6.6.2 Giải Mã `KV-Cache INT4` Nén (`Flash-Decoding`) & Mở Rộng Ngữ Cảnh LLM Trong `2.00 GiB` VRAM (`7.11x`)

| Kiến trúc Attention | Thiết bị | `FP32 KV` (`ms`, `VRAM`, `GB/s`) | **`HyperVRAM INT4 KV` (`ms`, `VRAM`, `Logical GB/s`)** | Cosine Sim | Tăng tốc vs. `GPU FP32` *(vs. CPU)* |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MHA `seq=2048`** (`16Q/16KV x 128d`) | **`AMD Radeon 520`** | `1.5301 ms`, `32.00 MiB`, `21.94` | **`0.7068 ms`, `4.502 MiB`, `47.50 GB/s`** | **`0.999973`** | **`2.16x`** *(`4.64x` vs. CPU `3.2786 ms`)* |
| **MHA `seq=2048`** (`16Q/16KV x 128d`) | **`Intel UHD 620`** | `1.9073 ms`, `32.00 MiB`, `17.60` | **`1.1186 ms`, `4.502 MiB`, `30.01 GB/s`** | **`0.999973`** | **`1.71x`** *(`2.93x` vs. CPU)* |
| **GQA `seq=4096`** (`16Q/4KV x 128d`) | **`AMD Radeon 520`** | `2.4821 ms`, `16.00 MiB`, `6.77` | **`1.3292 ms`, `2.251 MiB`, `12.63 GB/s`** | **`0.999986`** | **`1.87x`** *(`5.16x` vs. CPU `6.8546 ms`)* |
| **GQA `seq=4096`** (`16Q/4KV x 128d`) | **`Intel UHD 620`** | `2.2892 ms`, `16.00 MiB`, `7.34` | **`2.1656 ms`, `2.251 MiB`, `7.75 GB/s`** | **`0.999986`** | **`1.06x`** *(`3.17x` vs. CPU)* |

Trong ngân sách `2.00 GiB` GDDR5 của `AMD Radeon 520`, `HyperVRAM` mở rộng độ dài ngữ cảnh `KV-Cache` tối đa của mô hình LLM 32 tầng lên gấp **`7.11x`**: từ **`4,096` lên `29,114` token** (MHA 16 đầu) và từ **`16,384` lên `116,457` token** (GQA 4 đầu KV chuẩn Llama-3 / Mistral).

---

### 6.7 `VirtualRamPool`, Tự Tinh Chỉnh `AMAC`, Lập Lịch RAPL Ski-Rental & Độ Bền SSD / QLC Flash

1. **RAM Ảo Dưới Trang $O(1)$ `VirtualRamPool` & Thu hồi Working Set Windows 11**: Trên `16,384` trang `4 KiB` hỗn hợp (`64.00 MiB` logic: `18.0% Zero`, `24.0% CoW` qua 96 khung gốc, `48.0% BDI 64B`, `10.0% Raw` entropy cao với `0 B` phình dữ liệu), `VirtualRamPool` nén dấu chân vật lý (tính đủ mọi bảng slot/thư mục/hash) xuống **`15.05 MiB` (nhân dung lượng `4.252x`)**, tốc độ nạp `949.95–1,375.13 MiB/s`, phục vụ `1,000,000` truy vấn ngẫu nhiên `read_u64` với độ trễ **`21.69–29.40 ns/op` (L1d)** và **`85.03–125.01 ns/op` (`64 MiB` ngoài L3)** (`16.47 Mops/s` ở 8T trên `ConcurrentRamPool` 64 shard). Phép tự thu hồi vùng đệm bẩn `32.00 MiB` (`hyperram-win11`) kéo Working Set từ **`40.71 MiB -> 0.07 MiB` (thu hồi `99.8%`)** với **`0 B` ghi đĩa** (`IOWrite_Delta = 0`) và khôi phục khớp `100%` từng bit; quét kiểm toán `--dry-run` trực tiếp phát hiện `68–73` tiến trình nền nhàn rỗi giữ `8.80–9.31 GiB` Working Set có thể thu hồi an toàn.
2. **Truy Vết Con Trỏ Phụ Thuộc Ngoài L3 & `AmacAutoTuner` `3.97 ms`**: Trên không gian `64.00 MiB` (`16,384` trang, `26.12 MiB` vật lý `CompactBdiArena`, checksum khớp bit `0xDBF883B3A3CBBFB1`), `AMAC (GROUP=16)` hạ độ trễ P50 từ `226.6 ns` (`Serial Pool`) và `112.5 ns` (`Raw Vec<u64>`) xuống chỉ còn **`47.7 ns` (nhanh hơn mảng thô chưa nén `2.36x`!)** và độ trễ đuôi P99.9 từ `2,873.6 ns` (`519.5 ns` Raw) xuống **`166.1 ns` (nhanh hơn Raw `3.13x`)**. Trên lưới 24 điểm `(G x T)` ngoài L3 (`7.00 MiB > 6 MiB L3`, checksum `0xc9d6e8dc83372e82`), `AmacAutoTuner` hoàn tất toàn bộ phép quét trong **`3.97 ms` (`<= 15 ms` SLA)**, xác nhận đường cong hình chữ U của Định lý 4 (`G=1: 268.33 ns -> G=2: 69.53 ns -> G=4: 39.06 ns -> G*=8: 36.72 ns [7.12x MLP] -> G=16: 39.84 ns -> G=32: 37.89 ns`) và tự động chọn `(G*=8, T*=1)` cho `MinP50` cùng `(G*=16, T*=8)` cho `MaxThroughput` (`35.26 Mops/s`, khớp khít cận giải tích `G_max_analytic = 16`).
3. **Biên Pareto RAPL Trực Tiếp & Kiểm Chứng Ski-Rental**: Trên `CodecCorpus` `16.00 MiB` ngoài L3, `EnergyAwareScheduler` tách bạch rõ rệt các điểm vận hành vật lý: trên tải `FullSum`, `MaxThroughput` chọn `(SplitPlane8_4, 8T)` (`0.265 ms`, `63.23 GB/s`, `14.53 W`, `3.854 mJ`), trong khi `MinEnergy` và `MinEdp` chọn **4 nhân vật lý thực không bật SMT** `(SplitPlane8_4, 4T)` (`0.289 ms`, `58.02 GB/s`, `10.64 W`, **`3.076 mJ` = `0.1833 J/GB` / `5.46 GB/J`, `EDP = 0.8894 uJ*s`**); trên tải `SelectiveCountGe`, `MinEnergy`/`MinEdp`/`SlaBounded` chọn `(BitSliceBsi, 8T)` (**`0.2558 J/GB`**, tiết kiệm `4.73x` năng lượng so với `RawU32 1T`). Dưới tải đảo pha đối kháng 24 kỷ nguyên, cơ chế trễ Ski-Rental (`gamma=0.25, decay=0.95`) đạt **`0` lần chuyển đổi so với `23` lần của greedy không trạng thái** (`1.310 ms` so với `18.149 ms` = **nhanh hơn `13.85x`** trên chuỗi 180 kỷ nguyên 5 pha), và trên các chân trời chưa biết $L \in \{1, 2, 4, 8, 16, 32\}$ (`gamma=0, decay=1`), tỷ số năng lượng `Online / OPT` xấu nhất chỉ chạm **`1.7118x <= 2.0000x`** ($L=4$).
4. **Đối Đầu Ổ Cứng Vật Lý SATA SSD & USB + Cắt Lớp 5 Tầng QLC Flash**:
   - **Đối đầu `sync_all()` `16.00 MiB` trên Ổ Cứng Vật Lý**: Thay thế `4,096 x 4 KiB` ghi ngẫu nhiên kèm `sync_all()` bằng ghi tuần tự Superblock `2 MiB` của `FlashStream` rút ngắn thời gian trên **Ổ `C:` (`Samsung SSD 870 EVO SATA`) đi `63.0x`** (`7.26 s` / `2.20 MB/s` / `8,297` lệnh ghi / `53.88 MiB` $\to$ **`0.12 s` / `138.83 MB/s` / `38` lệnh ghi / `16.23 MiB`**) và trên **Ổ `D:` (`JMicron USB`) đi `20.4x`** (`7.56 s` / `2.12 MB/s` / `8,715` lệnh ghi $\to$ **`0.37 s` / `43.16 MB/s` / `23` lệnh ghi**).
   - **Tải Tệp Tin Thực Tế**: Đóng gói `3,000` tệp JSON/cấu hình nhỏ (`24.48 MB`) tăng tốc sao chép NTFS+USB **`11.5x–23.0x`** (`10.247 s -> 0.538–0.927 s`, `WAF 1.238 -> 1.000`, `169 -> 0` lần xóa khối); đồng bộ phiên bản dự án `sync` (`41.94 MB` bị chèn lệch 37 byte đầu tệp) tái sử dụng `2,656/2,741` chunk `VectorCDC` + `62` bản vá `Odess` Delta, chỉ truyền **`0.52 MB` (`1.25%` dữ liệu dây = `2.77 GB/s` băng thông hiệu dụng trên USB 3.0 `400 MB/s`)** khớp `100%` SHA-256.
   - **Cắt Lớp Hợp Lực 5 Tầng QLC NAND & Trục Xuất Trang Lạnh Tầng 4**:
     - *Cắt lớp 5 tầng (`52.43 MB` tải host)*: `(a) FTL 1 luồng thô`: `WAF = 1.192`, `919` lần xóa, `163,840 B` chỉ mục $\to$ `(b) +VectorCDC`: `WAF = 1.624`, `809` lần xóa $\to$ `(c) +Odess Delta & LZ (ghi trang 4KB chưa gom Superblock)`: dữ liệu host giảm còn `0.61 MB` nhưng NAND phải ghi `37.58 MB` (**`WAF = 62.079`, `539` lần xóa!**) $\to$ `(d–e) +MiDAS 4 luồng FDP Superblock + LeaFTL + WOM-v`: ghi NAND sụp xuống **`0.61 MB` (`WAF = 1.008`)**, RAM chỉ mục `LeaFTL` giảm **`2.6x`** (`49,197 B`; giảm tới `15.88x–4,000x` trên dải 50k khóa liên tiếp), và **số lần xóa khối giảm từ `919` xuống `0`**! (Khi ép ghi đè vượt xa dung lượng vật lý NAND, `FDP + WOM-v` tiếp tục giảm số lần xóa khối **`7.27x`** so với `FDP` thuần — `37` so với `269` lần xóa, baseline `570` — nhờ `3,712` lần ghi đè tăng áp tại chỗ.)
     - *Tràn trang lạnh Tầng 4 dưới biến động swap tích cực (`34.00 MiB`, dự phòng `12.5%` OP)*: OS `pagefile.sys` `4 KiB` ghi `52.22 MiB` xuống NAND (`WAF = 1.536`, `4,665` trang copy rác GC, `275` lần xóa khối QLC) đối lập với `HyperRAM -> FlashStream` chỉ ghi **`9.71 MiB` (giảm `5.38x` hao mòn NAND, `WAF = 1.000`, `0` copy GC, `36` lần ghi tại chỗ `WOM-v`, `0` lần xóa khối QLC, khôi phục khớp `100%` SHA-256)**.

---

## 7. Kết quả Âm, Điều kiện Biên & Các Đe dọa Tính Hợp lệ (Negative Results & Boundary Conditions)

Sự liêm chính khoa học đòi hỏi mổ xẻ tường tận mọi chế độ tải mà tại đó biểu diễn của VMem hòa hoặc thua các đối thủ chuyên biệt, cùng các giới hạn quan sát của nền tảng:

1. **Miền Dữ liệu Hẹp Biết Trước Tĩnh (`NativeU8` Lọc Đơn Vị Từ, `Dist A`)**: Khi toàn bộ cột được đảm bảo tĩnh nằm gọn trong `[0..255]` (`0` ngoại lệ) và truy vấn chỉ kiểm tra một ngưỡng đơn `x >= 230`, `NativeU8Column` (`56.08 GB/s` 1T / `71.54 GB/s` 8T) nhanh hơn `JitFusedExprU8` (`42.39 / 56.74 GB/s`) khoảng `26%–32%`, vì `JitFusedExprU8` đánh giá đầy đủ tổ hợp 3 vị từ (`lo <= x <= hi AND (x & mask) == pat`) mỗi vòng SIMD trong khi `NativeU8` chỉ cần một phép trừ bão hòa (`vpsubb + vpcmpeqb`). Ngay khi có bất kỳ ngoại lệ nào vượt 255 (`Dist B/C`), `NativeU8` bị tràn số và không thể sử dụng.
2. **Đếm Chọn Lọc Siêu Thấp (`1%`) và Trung Bình (`27%–34.5%`) `count_ge` so với `FastLanes-1024` & `VortexCascade`**: Ở mức chọn lọc `1%` (`Dist D`), `FastLanes-1024` (`46.85 GB/s` 8T) và `BitWeaving-V` (`43.14 GB/s`) nhanh hơn `SplitPlane` JIT (`37.93 GB/s`) do `SplitPlane` kiểm tra nhánh biên khối 256 phần tử; nhưng từ mức `10%–50%` (và khi cần dung hợp lọc + tính tổng), `W^X JIT` vươn lên dẫn đầu (`44.81 GB/s`). Trên `Dist C` với phép lọc trung bình `count_ge(100,020)`, `VortexCascade` (`38.75 / 42.09 GB/s` 8T) và `FastLanes-1024` (`37.26 / 41.18 GB/s`) nhỉnh hơn `VarWidthPfor` (`34.75 / 38.67 GB/s`) khoảng `7%–10%`: `VortexCascade` chuyển khối hẹp sang từ điển `Dict8BitPack` và chỉ tìm kiếm nhị phân ngưỡng 1 lần trên từ điển, trong khi bảng tra nibble/crumb `vpshufb` của `VarWidthPfor` tốn thêm vài lệnh dịch mặt nạ bit so với `_mm256_cmpgt_epi32` đồng nhất 8 làn. Tương tự, `SimdForArray::count_ge` độ rộng lẻ `12-bit` trên 1 nhân đơn lẻ bị giới hạn bởi cổng dịch bit ALU (`6.74–12.45 GB/s` 1T) trước khi vọt lên `19.05–38.53 GB/s` trên 8 luồng.
3. **`JitFusedFilterDotI8` Phi Rẽ Nhánh Ở Điểm Siêu Thưa `1%` Đa Luồng (`0.92x` Băng thông, Tiết kiệm Điện Hơn)**: Tại đúng điểm chọn lọc `1%` đa luồng `8T`, `Unfused` (`12.82 GB/s`, `37.66 mJ`) nhỉnh hơn nhẹ về băng thông so với `JitFusedFilterDotI8` (`11.79 GB/s`, dù JIT vẫn tốn ít điện năng hơn ở **`35.48 mJ`**). Nguyên nhân là `JitFusedFilterDotI8` chủ đích chạy `100%` phi rẽ nhánh (luôn nạp đủ 3 luồng byte `filter_u8, x_u8, w_i8`), trong khi tại $\sigma = 0.01$ `Unfused` bỏ qua được $(1 - 0.01)^{64} \approx 52.6\%$ số dòng cache của `x_u8`/`w_i8`. Ngay từ $\sigma \ge 5\%$, xác suất bỏ qua dòng cache rơi xuống $3.7\%$ và `JitFusedFilterDotI8` áp đảo hoàn toàn (`1.49x -> 5.76x` 8T, `10.38x` 1T).
4. **Tìm Kiếm Vector Thô Nằm Gọn Trong L2 (`FaissIvfSq8 @ nprobe = 1`, `Recall@10 <= 0.95`)**: Khi ứng dụng chấp nhận độ chính xác thấp (`0.90–0.95`) và `nprobe = 1` chỉ quét `~256` vector nằm trọn trong bộ đệm L2, vòng lặp phẳng đơn lượt của `FaissIvfSq8` (`89,391–98,123 QPS` IP / `82,606 QPS` L2) nhanh hơn `1.07x–1.50x` so với quản lý hàng đợi rút gọn 2 pha của `HyperVectorV3` (`65,301–79,745 QPS`); bù lại `HyperVectorV3-8+4` đạt `Recall@1 = 1.0000` (so với `0.9750`) và thắng tuyệt đối **`8.63x–18.56x`** ngay khi yêu cầu `Recall@10 >= 0.99`.
5. **Bão Hòa ALU Trên 5 Compute Unit GCN 1.0 Của `AMD Radeon 520` Ở Ma Trận Lớn `2048 x 4096` (`1.00x` Hòa Thời Gian Kernel)**: Trong khi `HyperVRAM Fused INT4 GEMV` tăng tốc **`3.06x`** trên `Radeon 520` ở cỡ `1024 x 2048` (`0.2897` vs. `0.8866 ms`) và tăng tốc **`1.82x`** trên `Intel UHD 620` (24 EU, nghẽn băng thông UMA) ở cỡ `2048 x 4096`, thì trên `Radeon 520` ở cỡ `2048 x 4096` băng thông GDDR5 riêng đạt tới `30.07 GB/s` nhưng chỉ có **5 Compute Units (`320` bộ xử lý luồng)**. Chuỗi lệnh dịch bit tách từng nibble (`>> 4..28`, `& 0xF`, chuyển kiểu `uint -> float`) chạm đúng trần $B_{\text{ALU}}$ của Định lý 1 ở `30.03 GB/s` logic (`1.1182 ms` so với `1.1165 ms` FP32 = hòa `1.00x` độ trễ), nhưng vẫn **giải phóng `85.8%` (`7.06x`) dung lượng GDDR5 VRAM (`4.539` vs. `32.023 MiB`)** và **nhanh hơn `5.28x` so với `GPU Unfused`**.
6. **Giới Hạn `SHA-256` Scalar Thuần `std` & Giới Hạn Entropy Shannon**: Do ràng buộc `0` crate ngoài và dùng `SHA-256` scalar chuẩn FIPS 180-4 di động (không dùng tập lệnh phần cứng `SHA-NI`), đường ống CPU của `FlashStream` trên luồng hỗn hợp `67.11 MB` (`50%` CSPRNG) mất `0.420 s` (`158.80 MB/s` đầu-cuối); đồng thời theo định lý Shannon, các trang mật mã/TLS entropy cao ($H > 7.65$) tự động lùi an toàn về chế độ `Raw` (`1.00x`, `0%` phình dữ liệu nhờ `EntropyGate` và `BdiPage::encode -> None`).
7. **Khác Biệt Giữa Working Set và Virtual Commit trên Windows NT, Trôi Xung Nhiệt `15 W` PL1 & Ảo Hóa PMU Dưới `VBS=2`**: (a) `K32EmptyWorkingSet` thu hồi khung trang RAM vật lý (kéo hệ thống về vùng Kênh Đôi `< 8.00 GiB`) nhưng không hủy `Private Virtual Commit Charge` theo ngữ nghĩa nhân NT; để giảm trực tiếp cả Commit lẫn RAM vật lý, dữ liệu phải được cấp phát trong `VirtualRamPool` / `VarWidthPfor`. (b) Trần nhiệt `15 W` TDP tạo độ chênh xung giữa Turbo mát (`3.4 GHz`) và trạng thái xác lập PL1 (`1.73 GHz`), được kiểm soát chặt bằng giao thức đo liên tục 60 giây RAPL. (c) Trên Windows 11 bật Virtualization-Based Security (`VBS=2` / HVCI), Hyper-V chặn truy cập không đặc quyền tới thanh ghi PMU phần cứng Ring-0 (bộ đếm CAS IMC uncore và PMC trượt L1d/L3); VMem chỉ sử dụng các kênh đo chuẩn mực mức người dùng được hệ điều hành cấp phép (`pdh.dll` EMI RAPL hiệu chuẩn `0.19%`, `RDTSCP`, `QueryThreadCycleTime`, `K32GetProcessMemoryInfo`, và `IOCTL_DISK_PERFORMANCE`).

---

## 8. Công trình Liên quan (Related Work)

- **Nén Bộ nhớ Mức Hệ điều hành & Vi kiến trúc Phần cứng**: Windows `MemCompression`, Linux `zram`/`zswap`, và macOS `WKdm` [Wilson et al., USENIX ATC '99] nén các trang swap `4 KiB` bằng LZ4/LZO/WKdm, chịu khoản thuế ghi trả DRAM $(1 + 1/\text{CR})N$ của Định lý 1 và quét sạch L1d VIPT $\Theta(P)$ của Định lý 4 khi đọc ngẫu nhiên. Các bộ nén bộ nhớ phần cứng như IBM MXT [Tremaine et al., IBM JRD '01], **Base-Delta-Immediate (BDI)** [Pekhimenko et al., PACT '12], và Linearly Compressed Pages [Pekhimenko et al., MICRO '13] đòi hỏi sửa đổi silicon bộ điều khiển bộ nhớ; VMem đưa BDI dòng cache `64 B` $O(1)$ + khử trùng lặp `Exact CoW` hoàn toàn vào tầng người dùng bằng Safe Rust kết hợp tiền nạp phần mềm `AMAC` và tràn lạnh sang `FlashStream`.
- **Nén Cột SIMD & Biên dịch Truy vấn JIT**: **PFOR-Delta** [Zukowski et al., ICDE '06], **SIMD-BP128** [Lemire & Boytsov, SPE '15], **BitWeaving** [Li & Patel, SIGMOD '13], **BSI** [Rinfret et al., SIGMOD '01], **BtrBlocks** [Kuschewski et al., SIGMOD '23], **FastLanes** [Afroozeh et al., PVLDB '23], và **Vortex** tối ưu hóa cách sắp xếp bit cho quét vector. Các bộ biên dịch truy vấn như **HyPer** [Neumann, PVLDB '11] phụ thuộc vào hạ tầng LLVM nặng nề (độ trễ biên dịch hàng chục–trăm ms, hàng trăm MB nhị phân). VMem kết hợp bộ chọn Lagrangian 13 mức `VarWidthPFOR` cực đại bão hòa với trình sinh mã máy Win64 `W^X` AVX2 không phụ thuộc ngoài, dung hợp trực tiếp lọc, gom nhóm và tích vô hướng `INT8` không tràn dấu ngay trên mặt phẳng nén.
- **Tiền nạp Truy vết Con trỏ & Lập lịch Năng lượng Cạnh tranh Trực tuyến**: **AMAC** [Kocberber et al., PVLDB '15] và Group Prefetching [Chen et al., ISCA '07] che giấu độ trễ DRAM trên bảng băm không nén với kích thước nhóm cố định. VMem mở rộng `AMAC` 3 tầng sang đấu trường nén BDI đa chặng và bổ sung `AmacAutoTuner` (`3.97 ms` hiệu chuẩn VIPT + Định luật Little) cùng bộ lập lịch **Ski-Rental** 2-cạnh tranh [Karlin et al., Algorithmica '88] chạy trực tiếp trên năng lượng Intel RAPL [David et al., ISLPED '10].
- **Tìm kiếm Vector Lượng tử hóa & Suy luận LLM Trên GPU**: **Product Quantization (PQ-ADC)** [Jégou et al., TPAMI '11], **FAISS** [Johnson et al., IEEE TBD '19], và **ScaNN** [Guo et al., ICML '20] đánh đổi trần Recall lấy mã nén gọn; cắt tỉa phần dư hai tầng không thiên lệch của `HyperVectorV3` phá vỡ bức tường Recall `~0.987` của `IVF-SQ8` với tốc độ nhanh hơn `13.6x–18.6x`. Trên GPU, **GPTQ** [Frantar et al., ICLR '23], **AWQ** [Lin et al., MLSys '24], **FlashAttention / Flash-Decoding** [Dao et al., NeurIPS '22/'23], **vLLM PagedAttention** [Kwon et al., SOSP '23], và **KVQuant** [Hooper et al., NeurIPS '24] xoay quanh nhân Tensor Core CUDA của NVIDIA; `HyperVRAM` chứng minh rằng mã **OpenCL C 1.2** di động không phụ thuộc ngoài kèm nhân tử hóa đại số trong `__local` triệt tiêu hoàn toàn sự suy thoái `1.70x–5.28x` của giải lượng tử hóa hai lượt đồng thời trên cả GPU rời **AMD GCN 1.0 (`2 GiB`)** và GPU tích hợp **Intel UMA**.
- **Khử trùng lặp, Phân luồng Tuổi thọ Flash, Chỉ mục FTL Học máy & Mã WOM**: **FastCDC** [Xia et al., USENIX ATC '16], **VectorCDC** [USENIX FAST '25], và **Odess** [Zou et al., USENIX FAST '19] tăng tốc cắt khối và nén delta, nhưng như thí nghiệm cắt lớp (`WAF = 62.079`) chứng minh, giảm dung lượng dưới trang đơn thuần sẽ hủy diệt Flash GC nếu thiếu phân luồng tuổi thọ **MiDAS** [Oh et al., USENIX FAST '24] / NVMe **FDP** (`TP4146`) gom Superblock `2 MiB`, chỉ mục tuyến tính từng đoạn **LeaFTL** [Sun et al., ASPLOS '23] $O(M)$, và mã hóa điện áp đơn điệu **WOM-v** [Rivest & Shamir, IEEE TIT '82].

---

## 9. Kết luận & Khả năng Tái lập Thực nghiệm (Artifact Availability)

Xuyên suốt CPU DRAM, VRAM Song GPU và bộ nhớ QLC NAND Flash, nén dữ liệu không thể tăng tốc — thậm chí gây suy thoái nặng nề — chừng nào phần mềm còn vật chất hóa các bộ đệm giải nén trung gian hoặc bỏ qua cỡ hạt tập cache và khối xóa vật lý. Bằng cách nâng các mặt phẳng nén, thư mục dòng cache BDI, lát `INT4` nội thanh ghi VGPR và các Superblock `2 MiB` phân tách tuổi thọ thành nguyên hàm thực thi đầu-cuối, **VMem** phá vỡ trần băng thông vật lý DDR4-2400 tới **`8.9x`** (`129.52 GB/s` so với `14.53 GB/s`), duy trì hiệu suất năng lượng **`GB/Joule` cao hơn `2.51x`** suốt 60 giây trên Intel RAPL, mở rộng ngữ cảnh LLM 32 tầng trên GPU `2.00 GiB` lên **`7.11x`** (`116,457` token) với tốc độ Flash-Decoding nhanh hơn **`2.16x`**, che giấu độ trễ truy vết con trỏ nén **`7.12x`**, và cắt giảm thời gian `sync_all()` trên SSD thật **`63.0x`** với **`WAF = 1.000–1.008`** và **`0` lần xóa khối QLC** — tất cả gói gọn trong **23 crate Rust chuẩn không phụ thuộc ngoài**.

### Khả năng Tái lập Thực nghiệm (Reproducibility)

Toàn bộ mã nguồn 23 crate, chứng minh toán học chi tiết ([`docs/`](docs/)), báo cáo thực nghiệm từng giai đoạn ([`HYPERRAM_V3_REPORT_VI.md`](HYPERRAM_V3_REPORT_VI.md), [`HYPERRAM_V2_REPORT_VI.md`](HYPERRAM_V2_REPORT_VI.md), [`HYPERRAM_REPORT_VI.md`](HYPERRAM_REPORT_VI.md), [`RESEARCH_REPORT_VI.md`](RESEARCH_REPORT_VI.md)) và bộ lệnh kiểm chứng phần cứng tự động được công bố tại [`https://github.com/baobao1044/VMem`](https://github.com/baobao1044/VMem):

```powershell
# Kiểm thử toàn bộ 23 crate trong workspace (0 crate ngoài, 0 cảnh báo, an toàn commit thấp):
cargo test --workspace --release -j 2 -- --test-threads=1

# Chạy trọn bộ 7 hạng mục kiểm chứng phần cứng HyperRAM v3 + Song GPU OpenCL HyperVRAM:
cargo run --release -j 2 -p hyperram-v3 -- run-all

# Chạy bài đo nhiệt/RAPL 60 giây, quét quy mô 4 GiB, đấu trường đối thủ & đối đầu SSD vật lý:
cargo run --release -j 2 -p hyperram-v2 -- run-all

# Chạy X-Ray trực tiếp Windows 11 Flex-Mode, tràn 4 tầng & cắt lớp QLC FlashStream:
cargo run --release -j 2 -p hyperram-engine -- status
cargo run --release -j 2 -p hyperram-engine -- benchmark-all
cargo run --release -j 2 -p flashstream-engine -- benchmark-all
```

**Bản quyền & Giấy phép Kép (Dual-License Notice)**: `VMem — Virtual Memory` thuộc bản quyền độc quyền Copyright (c) 2026 **Bùi Gia Bảo (`Bui Gia Bao` / `@baobao1044`)**, cấp phép kép theo **(A) PolyForm Noncommercial License 1.0.0** ([`LICENSE`](LICENSE) — miễn phí hoàn toàn cho cá nhân, sinh viên, giảng dạy và nghiên cứu khoa học phi lợi nhuận kèm ghi nhận tác giả bắt buộc theo [`NOTICE`](NOTICE) và [`CITATION.cff`](CITATION.cff)) và **(B) Giấy phép Thương mại Doanh nghiệp VMem có thu phí** ([`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)) bắt buộc đối với mọi mục đích sử dụng thương mại hoặc hoạt động kinh doanh sinh lời.

---

## Tài liệu Tham khảo (References)

1. **[Afroozeh et al., PVLDB '23]** Azim Afroozeh, Leonardo X. Kuffo, and Peter Boncz. *The FastLanes Compression Layout: Decoding >100 Billion Integers per Second with Scalar Code*. PVLDB 16(9), 2023.
2. **[Chen et al., ISCA '07]** Shimin Chen, Anastassia Ailamaki, Phillip B. Gibbons, and Todd C. Mowry. *Improving Hash Join Performance through Prefetching*. ACM Trans. Database Syst. / ISCA, 2007.
3. **[Dao et al., NeurIPS '22/'23]** Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (NeurIPS 2022) & *Flash-Decoding for Long-Context Inference* (2023).
4. **[David et al., ISLPED '10]** Howard David, Eugene Gorbatov, Ulf R. Hanebutte, Rahul Khanna, and Christian Le. *RAPL: Memory Power Estimation and Capping*. ACM/IEEE ISLPED, 2010.
5. **[Frantar et al., ICLR '23]** Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. ICLR, 2023.
6. **[Guo et al., ICML '20]** Ruiqi Guo, Philip Sun, Erik Lindgren, Quan Geng, David Simcha, Felix Chern, and Sanjiv Kumar. *Accelerating Large-Scale Inference with Anisotropic Vector Quantization (ScaNN)*. ICML, 2020.
7. **[Hooper et al., NeurIPS '24]** Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, and Amir Gholami. *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*. NeurIPS, 2024.
8. **[Jégou et al., IEEE TPAMI '11]** Hervé Jégou, Matthijs Douze, and Cordelia Schmid. *Product Quantization for Nearest Neighbor Search*. IEEE TPAMI 33(1), 2011.
9. **[Johnson et al., IEEE TBD '19]** Jeff Johnson, Matthijs Douze, and Hervé Jégou. *Billion-Scale Similarity Search with GPUs (FAISS)*. IEEE Trans. Big Data 7(3), 2019.
10. **[Karlin et al., Algorithmica '88]** Anna R. Karlin, Mark S. Manasse, Larry Rudolph, and Daniel D. Sleator. *Competitive Snoopy Caching*. Algorithmica 3(1), 1988.
11. **[Kocberber et al., PVLDB '15]** Onur Kocberber, Boris Grot, Javier Picorel, Babak Falsafi, Kevin Lim, and Parthasarathy Ranganathan. *Meet the Walkers: Accelerating Index Traversals for In-Memory Databases (AMAC)*. PVLDB / MICRO, 2015.
12. **[Kuschewski et al., SIGMOD '23]** Maximilian Kuschewski, David Sauerwein, Adnan Alhomssi, and Viktor Leis. *BtrBlocks: Efficient Columnar Compression for Data Lakes*. ACM SIGMOD, 2023.
13. **[Kwon et al., SOSP '23]** Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. *Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)*. ACM SOSP, 2023.
14. **[Lemire & Boytsov, SPE '15]** Daniel Lemire and Leonid Boytsov. *Decoding Billions of Integers per Second through Vectorization (SIMD-BP128)*. Software: Practice and Experience 45(1), 2015.
15. **[Li & Patel, SIGMOD '13]** Yinan Li and Jignesh M. Patel. *BitWeaving: Fast Scans for Main Memory Data Processing*. ACM SIGMOD, 2013.
16. **[Lin et al., MLSys '24]** Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. *AWQ: Activation-Aware Weight Quantization for On-Device LLM Compression and Acceleration*. MLSys, 2024.
17. **[Neumann, PVLDB '11]** Thomas Neumann. *Efficiently Compiling Efficient Query Plans for Modern Hardware (HyPer)*. PVLDB 4(9), 2011.
18. **[NVMe TP4146, '23]** NVM Express Consortium. *NVM Express Flexible Data Placement (FDP) Technical Proposal 4146*, 2023.
19. **[Oh et al., USENIX FAST '24]** Miryeong Oh et al. *MiDAS: Minimizing Write Amplification in Log-Structured Systems through Adaptive Group Number and Size Configuration*. USENIX FAST, 2024.
20. **[Pekhimenko et al., PACT '12 & MICRO '13]** Gennady Pekhimenko, Vivek Seshadri, Onur Mutlu, Phillip B. Gibbons, Michael A. Kozuch, and Todd C. Mowry. *Base-Delta-Immediate Compression: Practical Data Compression for On-Chip Caches* (PACT 2012) & *Linearly Compressed Pages* (MICRO 2013).
21. **[Rinfret et al., SIGMOD '01]** Denis Rinfret, Patrick O'Neil, and Elizabeth O'Neil. *Bit-Sliced Index Arithmetic*. ACM SIGMOD, 2001.
22. **[Rivest & Shamir, IEEE TIT '82]** Ronald L. Rivest and Adi Shamir. *How to Reuse a "Write-Once" Memory (WOM Codes)*. Information and Control / IEEE TIT, 1982.
23. **[Sun et al., ASPLOS '23]** Jinghan Sun, Shaobo Li, Yunxin Sun, Chao Sun, Dejan Vucinic, and Jian Huang. *LeaFTL: A Learning-Based Flash Translation Layer for Solid-State Drives*. ACM ASPLOS, 2023.
24. **[Tremaine et al., IBM JRD '01]** R. Brett Tremaine, Peter A. Franaszek, John T. Robinson, Charles O. Schulz, T. Basil Smith, Michael E. Wazlowski, and P. Maurice Bland. *IBM Memory Expansion Technology (MXT)*. IBM J. Res. Dev. 45(2), 2001.
25. **[VectorCDC, USENIX FAST '25]** *Accelerating Content-Defined Chunking via Hashless SIMD Vector Extremum Scanning*. USENIX FAST, 2025.
26. **[Wilson et al., USENIX ATC '99]** Paul R. Wilson, Scott F. Kaplan, and Yannis Smaragdakis. *The Case for Compressed Caching in Virtual Memory Systems (`WKdm`)*. USENIX ATC, 1999.
27. **[Xia et al., USENIX ATC '16]** Wen Xia, Yukun Zhou, Hong Jiang, Dan Feng, Yu Hua, Yuchong Hu, Qing Liu, and Yucheng Zhang. *FastCDC: A Fast and Efficient Content-Defined Chunking Approach for Data Deduplication*. USENIX ATC, 2016.
28. **[Zou et al., USENIX FAST '19]** Xiangyu Zou, Jingsong Yuan, Philip Shilane, Wen Xia, Haijun Zhang, and Xuan Wang. *Odess: Fast Similarity Sketching for Content-Defined Deduplication and Delta Compression*. USENIX FAST, 2019.
29. **[Zukowski et al., ICDE '06]** Marcin Zukowski, Sandor Heman, Niels Nes, and Peter Boncz. *Super-Scalar RAM-CPU Cache Compression (`PFOR-Delta`)*. IEEE ICDE, 2006.
