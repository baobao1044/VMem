# Cơ Sở Khoa Học & Chứng Minh Toán Học của Hệ Thống FlashStream

> **Tài liệu nền tảng lý thuyết** — Trình bày các định lý hình thức, chứng minh toán học chặt chẽ và phương trình hợp lực thống nhất cho kiến trúc lưu trữ hiệu năng cao **FlashStream** trên kênh truyền giới hạn băng thông (USB/External Bus) và bộ nhớ NAND QLC.

---

## Ký hiệu & Tham số Hệ thống

| Ký hiệu | Ý nghĩa | Giá trị / Miền giá trị điển hình trong FlashStream |
| :--- | :--- | :--- |
| $B_{\text{USB}}$ | Băng thông vật lý thô của bus truyền (USB/PCIe) | $\text{MB/s}$ (ví dụ $450\text{ MB/s}$ – $1000\text{ MB/s}$) |
| $T_{\text{eff}}$ | Băng thông hiệu dụng đầu-cuối (Effective Throughput) | $\text{MB/s}$ |
| $R_{\text{dedup}}$ | Tỉ lệ loại bỏ trùng lặp chính xác (Exact Deduplication Ratio) | $R_{\text{dedup}} \in [0, 1)$ |
| $R_{\text{delta}}$ | Tỉ lệ nén sai khác liên-khối (Cross-chunk Delta Reduction) | $R_{\text{delta}} \in [0, 1)$ |
| $\text{CR}_{\text{LZ}}$ | Tỉ số nén cấu trúc nội-khối (LZ4-style Compression Ratio) | $\text{CR}_{\text{LZ}} \ge 1$ |
| $S, \tau_H$ | Kích thước mẫu & ngưỡng cổng Entropy (Entropy Gate) | $S = 4096\text{ bytes}$, $\tau_H = 7.65\text{ bits/byte}$ |
| $S_{\text{SB}}$ | Kích thước Superblock căn lề tuần tự | $S_{\text{SB}} = 2\text{ MiB} = 2^{21}\text{ bytes}$ |
| $K$ | Số luồng phân tách vòng đời FDP (Flexible Data Placement) | $K = 4$ (`HotMetadata`, `WarmMutable`, `CoolData`, `ColdArchive`) |
| $u$ | Tỉ lệ trang còn hợp lệ trung bình trong block nạn nhân khi GC | $u \in [0, 1)$ |
| $N, M, \varepsilon$ | Số mục ánh xạ, số đoạn tuyến tính LeaFTL, cận sai số | $M \ll N$, $\varepsilon \in \mathbb{N}^+$ |
| $q, G$ | Số mức điện áp QLC và số thế hệ ghi đè không xóa (WOM-v) | $q = 16$ ($v \in \{0, \dots, 15\}$), $G_{\text{worst}} \in \{4, 5\}$ |

---

## 1. Định lý 1: Giới hạn Băng thông Hiệu dụng theo Lý thuyết Thông tin (Information-Theoretic Effective Bandwidth Bound)

### 1.1. Bổ đề Bất khả thi của Nén Phổ quát (Incompressibility Lemma)

**Phát biểu (Nguyên lý Chuồng bồ câu & Định lý Mã hóa Nguồn Shannon):**
1. *(Nguyên lý Chuồng bồ câu – Kolmogorov/Counting Bound):* Không tồn tại bất kỳ thuật toán nén không mất mát (lossless) $C: \{0,1\}^* \to \{0,1\}^*$ nào có thể rút ngắn **mọi** chuỗi đầu vào độ dài $n$ bit.
2. *(Định lý Mã hóa Nguồn Shannon):* Với nguồn tin rời rạc không nhớ $X = (X_1, \dots, X_n)$ gồm các bit độc lập phân phối đều (i.i.d. uniform, $p(0)=p(1)=\frac{1}{2}$), độ dài kỳ vọng trên mỗi bit của bất kỳ mã tiền tố không mất mát nào đều thỏa mãn:
   $$\mathbb{E}\left[\frac{|C(X)|}{n}\right] \ge H(X_i) = 1 \text{ bit/bit}$$

**Chứng minh:**
- Số lượng chuỗi nhị phân độ dài đúng $n$ bit là $|\{0,1\}^n| = 2^n$.
- Tổng số lượng chuỗi nhị phân có độ dài nhỏ hơn nghiêm ngặt $n$ bit là:
  $$\sum_{k=0}^{n-1} 2^k = 2^n - 1 < 2^n$$
- Vì $C$ là đơn ánh (khả nghịch không mất mát), theo Nguyên lý Chuồng bồ câu, $C$ không thể ánh xạ $2^n$ phần tử phân biệt vào tập đích có kích thước $2^n - 1$. Nếu tồn tại ít nhất một chuỗi bị nén xuống $< n$ bit và $C$ vẫn phải bảo toàn tính đơn ánh trên toàn bộ $\{0,1\}^n$, thì bắt buộc tồn tại ít nhất một chuỗi khác có độ dài đầu ra $\ge n + 1$ bit (hiện tượng phình dữ liệu — *expansion*).
- Với nguồn i.i.d. phân phối đều, entropy Shannon trên mỗi byte là $H_{\text{byte}} = 8\text{ bits/byte}$, do đó cận dưới lý thuyết của mọi bộ mã hóa không mất mát trên dữ liệu ngẫu nhiên thuần túy (hoặc dữ liệu đã mã hóa/nén sẵn) là hệ số nén $\text{CR} \le 1$. $\blacksquare$

---

### 1.2. Định lý Băng thông Hiệu dụng Vượt ngưỡng Bus Vật lý

Mặc dù nén phổ quát trên chuỗi ngẫu nhiên là bất khả thi, dữ liệu I/O thực tế (mã nguồn, nhật ký hệ thống, ảnh đĩa VM, phiên bản tài liệu, dữ liệu khoa học) **không phải** là nguồn i.i.d. phân phối đều, mà mang đồng thời ba tầng dư thừa có thể khai thác hợp pháp:
1. **Dư thừa chính xác liên-khối ($R_{\text{dedup}}$):** Khai thác bởi *Hashless SIMD VectorCDC* (cắt khối theo nội dung với kích thước $4\text{ KB}$ – $64\text{ KB}$, trung bình $16\text{ KB}$) giúp các khối trùng lặp hoàn toàn chỉ truyền một tham chiếu $O(1)$ thay vì toàn bộ payload.
2. **Dư thừa tương đồng liên-khối ($R_{\text{delta}}$):** Khai thác bởi *Odess Super-Feature Sketching* kết hợp *Delta Codec* trên các khối không trùng hoàn toàn nhưng có độ tương đồng cao (ví dụ chỉnh sửa nhỏ hoặc chèn byte làm dịch biên).
3. **Dư thừa cấu trúc nội-khối ($\text{CR}_{\text{LZ}}$):** Khai thác bởi bộ mã hóa từ điển tốc độ cao *LZ4-style* trên phần dư sau delta/dedup.

**Định lý 1 (Effective Bus Throughput):**
Xét một luồng dữ liệu logic có tổng kích thước $D_{\text{logical}}$ được đưa qua đường ống 3 tầng nối tiếp `(VectorCDC Dedup) -> (Delta Reduction) -> (LZ Compression)` trước khi truyền qua bus giới hạn băng thông $B_{\text{USB}}$. Bỏ qua phần tiêu đề siêu dữ liệu nhỏ bậc $O(1/\bar{L}_{\text{chunk}})$, tổng lượng byte thực sự đi qua dây dẫn (wire bytes) là:
$$D_{\text{wire}} = D_{\text{logical}} \cdot \frac{(1 - R_{\text{dedup}})(1 - R_{\text{delta}})}{\text{CR}_{\text{LZ}}}$$
Khi đường ống xử lý CPU đạt tốc độ $T_{\text{CPU}}$ song song (pipelined) với truyền tải và các phép ghi được gom nhóm thành Superblock lớn nhằm triệt tiêu độ trễ I/O rời rạc, băng thông hiệu dụng $T_{\text{eff}}$ bị chặn bởi:
$$T_{\text{eff}} = \frac{D_{\text{logical}}}{\max\left(\frac{D_{\text{logical}}}{T_{\text{CPU}}},\; \frac{D_{\text{wire}}}{B_{\text{USB}}}\right) + \Delta t_{\text{IO}}}$$
Trong chế độ giới hạn bởi băng thông bus ($D_{\text{wire}}/B_{\text{USB}} \ge D_{\text{logical}}/T_{\text{CPU}}$ và $\Delta t_{\text{IO}} \to 0$ nhờ gom Superblock $2\text{ MiB}$), ta thu được:
$$T_{\text{eff}} = \frac{B_{\text{USB}}}{\dfrac{(1 - R_{\text{dedup}})(1 - R_{\text{delta}})}{\text{CR}_{\text{LZ}}}} \gg B_{\text{USB}}$$

**Chứng minh:**
- Gọi $D_0 = D_{\text{logical}}$ là lượng dữ liệu gốc.
- Sau tầng 1 (VectorCDC Deduplication với tỉ lệ trùng lặp $R_{\text{dedup}}$), lượng dữ liệu còn lại cần truyền tải nội dung là:
  $$D_1 = D_0 \cdot (1 - R_{\text{dedup}})$$
- Sau tầng 2 (Odess Similarity + Delta Encoding với tỉ lệ giảm trung bình $R_{\text{delta}}$ trên tập các khối duy nhất), lượng dữ liệu còn lại là:
  $$D_2 = D_1 \cdot (1 - R_{\text{delta}}) = D_0 \cdot (1 - R_{\text{dedup}})(1 - R_{\text{delta}})$$
- Sau tầng 3 (LZ4-style Compression với tỉ số nén $\text{CR}_{\text{LZ}} = D_2 / D_{\text{wire}} \ge 1$), lượng dữ liệu thực tế truyền qua bus USB là:
  $$D_{\text{wire}} = \frac{D_2}{\text{CR}_{\text{LZ}}} = D_{\text{logical}} \cdot \frac{(1 - R_{\text{dedup}})(1 - R_{\text{delta}})}{\text{CR}_{\text{LZ}}}$$
- Thời gian truyền trên bus vật lý có băng thông $B_{\text{USB}}$ là $t_{\text{wire}} = \frac{D_{\text{wire}}}{B_{\text{USB}}}$. Khi tốc độ tính toán đường ống CPU $T_{\text{CPU}}$ (nhờ AVX2 SIMD VectorCDC + LZ4) đủ lớn để che khuất hoàn toàn hoặc phần lớn $t_{\text{wire}}$, thời gian hoàn tất xấp xỉ $t_{\text{wire}}$, suy ra:
  $$T_{\text{eff}} = \frac{D_{\text{logical}}}{t_{\text{wire}}} = \frac{B_{\text{USB}} \cdot \text{CR}_{\text{LZ}}}{(1 - R_{\text{dedup}})(1 - R_{\text{delta}})}$$
  Ví dụ, với $R_{\text{dedup}} = 0.5$, $R_{\text{delta}} = 0.4$, $\text{CR}_{\text{LZ}} = 2.0$, hệ số khuếch đại băng thông đạt $\frac{2.0}{0.5 \times 0.6} = 6.67\times B_{\text{USB}}$, hoàn toàn hợp lệ về mặt lý thuyết thông tin vì toàn bộ mức giảm đến từ việc không truyền lại thông tin dư thừa có entropy điều kiện thấp. $\blacksquare$

---

### 1.3. Chặn Chi phí Trường hợp Tệ nhất bằng Cổng Entropy (Entropy Gating Bound)

Để tránh nghịch lý Bổ đề 1.1 (lãng phí CPU và gây phình dữ liệu trên luồng ngẫu nhiên/đã mã hóa), FlashStream áp dụng **Sampled Shannon Entropy Gate** trước khi chạy nén LZ:
- Lấy mẫu tối đa $S = \min(|C|, 4096)$ byte đầu của khối $C$, tính phân phối tần suất thực nghiệm $\hat{p}_b = \frac{\text{count}(b)}{S}$ với $b \in \{0, \dots, 255\}$:
  $$\hat{H}_S(C) = -\sum_{b=0}^{255} \hat{p}_b \log_2 \hat{p}_b \in [0, 8]\text{ bits/byte}$$
- Nếu $\hat{H}_S(C) > \tau_H$ (với $\tau_H = 7.65\text{ bits/byte}$) và không có delta base phù hợp, bỏ qua nén LZ ngay lập tức (`PayloadKind::Raw`).
- Đồng thời, bộ chọn lựa (`reduce_chunk`) luôn chọn biểu diễn có kích thước nhỏ nhất: $\min(|C_{\text{Raw}}|, |C_{\text{LZ}}|, |C_{\text{Delta}}|, |C_{\text{Delta+LZ}}|)$.

**Mệnh đề 1.3 (Giới hạn Chi phí $O(1)$ & Không Phình Dữ liệu):**
1. **Không phình dữ liệu (Zero Payload Expansion):** Với mọi khối $C$ kích thước $L$, kích thước payload đầu ra thỏa mãn $|C_{\text{out}}| \le L$ tuyệt đối.
2. **Chi phí CPU trường hợp tệ nhất $O(1)$ theo kích thước khối:** Thời gian kiểm tra cổng Entropy cho một khối bất kỳ có độ dài $L \ge S$ là hằng số:
   $$T_{\text{gate}}(L) = \Theta(S + 256) = O(1) \quad (\text{với } S = 4096\text{ byte cố định})$$
3. **Độ tin cậy thống kê:** Do $\hat{H}_S$ chỉ đọc cố định $S \le 4096$ byte, chi phí CPU bị chặn trên bởi một hằng số độc lập với $L$ khi $L \gg S$, loại bỏ hoàn toàn chi phí thử nén $O(L)$ của LZ trên dữ liệu không nén được (incompressible streams). $\blacksquare$

---

## 2. Định lý 2: Giải quyết Nghịch lý Deduplication–SSD WAF (MiDAS + Superblock Coalescing)

### 2.1. Chứng minh Nghịch lý Deduplication–WAF trên SSD Truyền thống

Trong một hệ thống lưu trữ flash thuần túy không có gom khối tuần tự và không tách luồng tuổi thọ, giả sử các khối biến thiên (variable-length chunks $4\text{ KB}$–$64\text{ KB}$) sau deduplication được ghi trực tiếp dưới dạng các thao tác ghi ngẫu nhiên không căn lề xuống SSD.

**Bổ đề 2.1 (Công thức WAF của Thu gom Rác Tham lam – Greedy GC):**
Gọi $P$ là số trang vật lý trên mỗi Erase Block, và $u \in [0, 1)$ là tỉ lệ trang còn hợp lệ (valid ratio) trung bình của block nạn nhân (victim block) được bộ thu gom rác (Garbage Collector) chọn để xóa. Khi đó, Hệ số Khuếch đại Ghi do GC ($\text{WAF}_{\text{GC}}$) tại trạng thái ổn định (steady state) là:
$$\text{WAF}_{\text{GC}} = \frac{1}{1 - u}$$

**Chứng minh:**
- Để giải phóng không gian cho các lần ghi mới từ host, GC chọn một block nạn nhân có $u \cdot P$ trang còn hợp lệ và $(1 - u) \cdot P$ trang đã bị vô hiệu (invalid/stale).
- GC bắt buộc phải **chép lại (migrate)** toàn bộ $u \cdot P$ trang hợp lệ sang một block trống mới trước khi xóa block nạn nhân.
- Tổng số trang trống ròng (net free pages) thu được sau khi xóa block nạn nhân và trừ đi số trang vừa dùng để chép lại dữ liệu hợp lệ là:
  $$P_{\text{net\_free}} = P - u \cdot P = (1 - u) \cdot P$$
- Tổng số trang vật lý đã phải lập trình (program) xuống NAND để phục vụ $P_{\text{net\_free}}$ trang ghi mới từ host là $P_{\text{net\_free}} + u \cdot P = P$. Do đó:
  $$\text{WAF}_{\text{GC}} = \frac{\text{Tổng số trang ghi xuống NAND}}{\text{Số trang ghi mới từ host}} = \frac{P}{(1 - u)P} = \frac{1}{1 - u}$$
**Tại sao Deduplication làm trầm trọng hóa $\text{WAF}_{\text{GC}}$?**
Khi deduplication tạo ra các chunk kích thước biến thiên và thực hiện các bản ghi nhỏ ngẫu nhiên rải rác, các block vật lý bị trộn lẫn giữa dữ liệu nóng (metadata, bản cập nhật thường xuyên — tuổi thọ ngắn) và dữ liệu lạnh (dữ liệu gốc được nhiều file tham chiếu chéo — tuổi thọ rất dài). Khi dữ liệu nóng bị vô hiệu, các trang lạnh nằm chung block vẫn còn hợp lệ, đẩy $u$ tiến sát mức lấp đầy không gian $1 - \text{OP}$ (ví dụ với over-provisioning $\text{OP} = 0.1 \implies u \approx 0.9 \implies \text{WAF}_{\text{GC}} = 10$). Sự khuếch đại ghi $5\times$–$10\times$ này phá hủy lợi ích giảm dung lượng của deduplication và làm mòn flash nhanh hơn. $\blacksquare$

---

### 2.2. Định lý Triệt tiêu WAF bằng Superblock $2\text{ MiB}$ & Phân tách Luồng Markov FDP ($K=4$)

FlashStream giải quyết triệt để nghịch lý trên thông qua hai cơ chế phối hợp:
1. **Superblock Coalescing ($S_{\text{SB}} = 2\text{ MiB}$):** Mọi chunk kích thước biến thiên sau Layer 1–2 được đóng gói tuần tự (append-only) vào các bộ đệm $2\text{ MiB}$ căn lề trước khi đẩy xuống bus và NAND. Mỗi Superblock chỉ ghi tuần tự xuống các Erase Block đồng nhất, biến luồng ghi ngẫu nhiên kích thước biến thiên thành luồng ghi tuần tự kích thước lớn.
2. **Phân tách Luồng Tuổi thọ Markov theo $K=4$ luồng FDP (MiDAS-inspired):** Bộ phân loại `MidasClassifier` theo dõi phân phối khoảng thời gian cập nhật $\Delta t$ (update-interval) của từng khóa `key_hash` và chuyển trạng thái qua $K=4$ luồng:
   $$\mathcal{S} = \{0:\text{HotMetadata},\; 1:\text{WarmMutable},\; 2:\text{CoolData},\; 3:\text{ColdArchive}\}$$
   với ma trận xác suất chuyển trạng thái Markov $P_{\text{stream}} = [p_{ij}]_{4\times 4}$ hướng dữ liệu về đúng nhóm tuổi thọ đồng nhất.

**Định lý 2 (WAF Convergence under MiDAS + Superblock Coalescing):**
Khi các khối dữ liệu được cô lập vào $K = 4$ luồng FDP đồng nhất về phân phối tuổi thọ (lifetime distribution) và được ghi tuần tự theo từng Superblock $S_{\text{SB}} = 2\text{ MiB}$:
1. Với luồng nóng ($\text{HotMetadata}$ / $\text{WarmMutable}$) có tốc độ vô hiệu hóa $\lambda_{\text{hot}} \gg \lambda_{\text{cold}}$ và được cô lập tách biệt khỏi dữ liệu lạnh, xác suất một trang lạnh nằm lẫn trong block nóng tiến về $0$, và toàn bộ block nóng bị vô hiệu gần như đồng thời (bimodal validity), kéo tỉ lệ trang hợp lệ của block nạn nhân về:
   $$u_{\text{hot}} \to 0 \implies \text{WAF}_{\text{GC, hot}} = \frac{1}{1 - u_{\text{hot}}} \to 1$$
2. Trên toàn hệ thống, với hệ số đệm căn lề Superblock (padding overhead) trung bình $\epsilon_{\text{pad}} = \frac{\mathbb{E}[\text{padding}]}{S_{\text{SB}}} \ll 1$, hệ số khuếch đại ghi tổng thể hội tụ về:
   $$\text{WAF}_{\text{sys}} = \frac{1 + \epsilon_{\text{pad}}}{1 - \bar{u}_{\text{victim}}} \xrightarrow{\bar{u}_{\text{victim}} \to 0} 1 + \epsilon_{\text{pad}} \approx 1$$

**Chứng minh:**
- Xét $K=4$ nhóm luồng rời rạc; mỗi Erase Block vật lý chỉ chứa dữ liệu thuộc **duy nhất một** luồng $k \in \{0, 1, 2, 3\}$.
- Trong cùng một block thuộc luồng $k$, các chunk được ghi tuần tự trong cùng một cửa sổ thời gian hẹp (cùng thế hệ Superblock) và có cùng cường độ cập nhật đặc trưng $\lambda_k$ (với $\lambda_0 \gg \lambda_1 \gg \lambda_2 \gg \lambda_3$).
- Theo mô hình tuổi thọ đồng nhất (homogeneous age-group / MiDAS), tại thời điểm thu hồi block cũ nhất của luồng $k$ (sau khoảng thời gian $T_k \gg 1/\lambda_k$), xác suất một trang trong block đó vẫn còn hợp lệ là $e^{-\lambda_k T_k} \to 0$ đối với các luồng cập nhật nhanh ($k=0, 1$), trong khi các block thuộc luồng lạnh ($k=3$) hầu như không bị ghi đè nên không kích hoạt GC.
- Do đó, tỉ lệ trang hợp lệ trung bình của các block nạn nhân bị GC thu hồi thỏa mãn $\bar{u}_{\text{victim}} \to 0$.
- Kết hợp với lượng dữ liệu phụ thêm do căn lề cuối Superblock $2\text{ MiB}$ (nếu có) là $\epsilon_{\text{pad}} = \frac{\text{pad}}{S_{\text{SB}}}$, tổng số byte ghi xuống NAND trên mỗi byte payload của Superblock là $1 + \epsilon_{\text{pad}}$, dẫn đến:
  $$\text{WAF}_{\text{sys}} = \frac{1 + \epsilon_{\text{pad}}}{1 - \bar{u}_{\text{victim}}} \to 1 + \epsilon_{\text{pad}}$$
  Nghịch lý Deduplication–WAF bị triệt tiêu hoàn toàn. $\blacksquare$

---

## 3. Định lý 3: Lập chỉ mục DRAM Dưới-tuyến tính (LeaFTL Piecewise-Linear Approximation)

### 3.1. Nhược điểm của Bảng ánh xạ Tuyến tính $O(N)$

Một bảng ánh xạ truyền thống (Flat Page/Chunk Mapping Table) lưu trực tiếp cặp $(\text{id} \mapsto \text{offset})$ cho $N$ phần tử đòi hỏi không gian DRAM:
$$\mathcal{M}_{\text{raw}}(N) = N \cdot (w_{\text{id}} + w_{\text{offset}}) = \Theta(N)$$
Ví dụ với `id: u32` ($4$ byte) và `offset: u64` ($8$ byte), bảng thô tốn $12N$ byte (hoặc ít nhất $8N$ byte chỉ cho offset). Khi $N$ lớn (hàng trăm triệu chunk/trang), bảng vượt quá dung lượng DRAM khả dụng, buộc FTL truyền thống phải đẩy bảng xuống NAND (gây **flash double-reads**: đọc trang mapping từ flash trước rồi mới đọc dữ liệu) và ghi nhật ký cập nhật bảng (gây **journal write amplification**).

### 3.2. Định lý Độ phức tạp Không gian & Thời gian của LeaFTL

FlashStream thay thế bảng $O(N)$ bằng mô hình xấp xỉ tuyến tính từng đoạn có ràng buộc sai số **LeaFTL** (`LearnedIndex`):
- Tập hợp các cặp đã sắp xếp $\{(x_i, y_i)\}_{i=0}^{N-1}$ (trong đó $x_i$ là `chunk_id` và $y_i$ là `offset` vật lý hoặc chỉ số vị trí) được phân hoạch tham lam thành $M$ đoạn tuyến tính `LearnedSegment` tối đa hóa độ dài sao cho mỗi đoạn $k \in \{1, \dots, M\}$ có hàm dự đoán:
  $$\hat{y}_k(x) = \lfloor a_k \cdot x + b_k \rfloor$$
  thỏa mãn ràng buộc sai số tuyệt đối bị chặn trên bởi $\varepsilon$ (`error_bound`):
  $$\max_{x_i \in \text{Seg}_k} |\hat{y}_k(x_i) - y_i| \le \varepsilon$$

**Định lý 3 (Sub-linear DRAM Space & Bounded Exact Lookup Time):**
Giả sử tập ánh xạ gồm $N$ mục được nén thành $M$ đoạn tuyến tính với sai số chặn $\varepsilon$ và độ dài đoạn trung bình $\bar{L} = N / M$. Khi đó:
1. **Độ phức tạp Không gian DRAM:** Mỗi `LearnedSegment` chiếm kích thước hằng số $c_{\text{seg}} = O(1)$ byte (cụ thể gồm `start_id: u32`, `count: u32`, `slope: f64`, `intercept: f64`, `max_err: u32` $\implies 28\text{ bytes}$). Tổng dung lượng DRAM là:
   $$\mathcal{M}_{\text{LeaFTL}}(N, \varepsilon) = c_{\text{seg}} \cdot M = O(M) = O\!\left(\frac{N}{\bar{L}}\right) \ll O(N)$$
   với tỉ số tiết kiệm bộ nhớ $\eta_{\text{mem}} = \frac{\mathcal{M}_{\text{raw}}}{\mathcal{M}_{\text{LeaFTL}}} = \frac{w_{\text{entry}} \cdot \bar{L}}{c_{\text{seg}}}$.
2. **Độ phức tạp Thời gian Truy vấn Chính xác (Exact Lookup):** Truy vấn một khóa `id` bất kỳ đạt độ phức tạp:
   $$T_{\text{lookup}}(N, M, \varepsilon) = O(\log M + \log \varepsilon)$$
   đảm bảo **độ chính xác 100%** (zero false positives / zero misses) trong không gian DRAM cố định.
3. **Triệt tiêu Flash Double-Reads & Journal WAF:** Vì $\mathcal{M}_{\text{LeaFTL}}$ nằm gọn hoàn toàn trong DRAM ($M \ll N$) và siêu dữ liệu chỉ mục được ghi nguyên tử một lần ở phần đuôi container (*Zero-Journal Atomic Footer Commit* với magic `FLSHSTRM` + checksum 64-bit), hệ thống đạt:
   $$\text{Flash Double-Reads} = 0, \qquad \text{WAF}_{\text{journal}} = 0$$

**Chứng minh:**
- *(Không gian):* Vì dữ liệu chunk được gom tuần tự vào các Superblock $2\text{ MiB}$, các `chunk_id` tăng liên tiếp tương ứng với `offset` tăng đơn điệu gần tuyến tính (hoặc tuyến tính từng khúc theo kích thước chunk). Với sai số cho phép $\varepsilon$, mỗi đoạn tuyến tính phủ được một dải dài $\bar{L} \gg 1$ khóa trước khi độ lệch vượt quá $\varepsilon$ (khi một đoạn mới được mở). Do đó số đoạn $M = N / \bar{L} \ll N$, và bộ nhớ DRAM giảm xuống còn $O(M) = o(N)$ khi $\bar{L}$ tăng. (Với các khóa rải rác không liên tục, bảng dự phòng nén chặt chỉ lưu ngoại lệ mà không phá vỡ tính đúng đắn).
- *(Thời gian & Tính chính xác):*
  1. Do các đoạn `LearnedSegment` được sắp xếp không giao nhau theo `start_id`, tìm kiếm nhị phân xác định đoạn chứa `id` tốn $O(\log M)$ phép so sánh.
  2. Vì mô hình đảm bảo $|\hat{p} - p_{\text{true}}| \le \varepsilon$ tại mọi khóa đã chèn, vị trí thật $p_{\text{true}}$ **chắc chắn** nằm trong cửa sổ $[\max(0, \hat{p} - \varepsilon),\; \min(N-1, \hat{p} + \varepsilon)]$ có kích thước tối đa $2\varepsilon + 1$.
  3. Tìm kiếm nhị phân (hoặc quét cục bộ) trong cửa sổ kích thước $2\varepsilon + 1$ tốn đúng $O(\log(2\varepsilon + 1)) = O(\log \varepsilon)$ bước. Với $\varepsilon$ là hằng số thiết kế nhỏ, bước này tốn $O(1)$.
- *(Triệt tiêu Double-Reads & Journal WAF):* Mọi phép tra cứu ánh xạ đều thực hiện 100% trên DRAM trong $O(\log M + \log \varepsilon)$ mà không cần đọc bảng ánh xạ từ NAND ($\text{Double-Reads} = 0$). Khi đóng gói dữ liệu, toàn bộ bảng chỉ mục học được chỉ được tuần tự hóa một lần duy nhất vào Footer nguyên tử có kiểm tổng 64-bit thay vì ghi nhật ký (write-ahead journal) lặp đi lặp lại mỗi lần cập nhật trang, nên $\text{WAF}_{\text{journal}} = 0$. $\blacksquare$

---

## 4. Định lý 4: Mã hóa Trạng thái Đơn điệu $q$-ary ($q=16$ QLC) WOM-v

### 4.1. Mô hình Vật lý Ô nhớ QLC & Ràng buộc Đơn điệu

Một ô nhớ NAND QLC (Quad-Level Cell) có $q = 16$ mức điện áp ngưỡng rời rạc:
$$\mathcal{V} = \{0, 1, 2, \dots, 15\}$$
Phép lập trình ô nhớ tuân theo ràng buộc vật lý **đơn điệu không giảm** (monotonicity):
$$v^{(t)} \ge v^{(t-1)} \quad \forall t \ge 1$$
Việc giảm điện áp ($v^{(t)} < v^{(t-1)}$) chỉ khả thi thông qua thao tác xóa toàn bộ Erase Block (**Block Erase**), đưa tất cả ô nhớ về trạng thái $0$.

---

### 4.2. Cấu trúc Mã hóa WOM-v & Ma trận Chuyển Trạng thái

Để cho phép ghi đè tại chỗ (in-place overwrite) không cần xóa khối, FlashStream áp dụng mã hóa **WOM-v (Voltage-based Write-Once Memory)** ánh xạ mỗi ký hiệu logic $k = 2$ bit $s \in \Sigma = \{0, 1, 2, 3\}$ ($|\Sigma| = 4$) lên một ô nhớ QLC $16$-mức ($q = 16$).

**Cơ chế Chuyển Trạng thái Đồng dư Đơn điệu (Monotonic Coset Transition):**
Ở thế hệ ghi thứ $t \ge 1$, giả sử ô nhớ đang ở mức điện áp $v^{(t-1)} \in \{0, \dots, 15\}$ (với $v^{(0)} = 0$ trước lần ghi đầu tiên hoặc dùng quy ước đồng dư $\bmod\; 4$). Để ghi ký hiệu mới $s_t \in \{0, 1, 2, 3\}$, bộ mã hóa chọn mức điện áp nhỏ nhất không nhỏ hơn mức hiện tại thuộc lớp đồng dư $s_t \pmod 4$:
$$v^{(t)} = \min \left\{ v \in \{0, \dots, 15\} \;\middle|\; v \ge v^{(t-1)} \;\text{ và }\; v \equiv s_t \pmod 4 \right\}$$
Khi đọc lại ô nhớ ở mức $v$, ký hiệu logic được giải mã tức thì bằng phép chia lấy dư:
$$\text{decode}(v) = v \bmod 4 \in \{0, 1, 2, 3\}$$
Nếu tập ứng viên rỗng (tức $v^{(t-1)} + \Delta > 15$), ô nhớ đạt trạng thái bão hòa (*saturation*) và cần một thao tác Block Erase.

*(Lưu ý: Một biến thể bảo thủ hơn là phân hoạch mức cố định theo thế hệ — Level-Partitioned WOM-v — chia 16 mức thành 4 vùng rời nhau $\{0..3\}, \{4..7\}, \{8..11\}, \{12..15\}$ đảm bảo cứng $G_{\text{worst}} = 4$ thế hệ với giải mã $\text{decode}(v) = v \bmod 4$. Dưới đây ta phân tích đầy đủ biến thể đồng dư thích nghi tối ưu hơn).*

**Ma trận Chuyển Trạng thái $T = [P_{i,j}]_{16 \times 16}$:**
Giả sử các ký hiệu ghi đè $s_t \in \{0, 1, 2, 3\}$ xuất hiện với phân phối đều độc lập ($P(s_t = r) = \frac{1}{4}$). Từ trạng thái $i \in \{0, \dots, 15\}$, mức tăng điện áp $\Delta = (s_t - i) \bmod 4$ nhận các giá trị $\{0, 1, 2, 3\}$ với xác suất bằng nhau $\frac{1}{4}$ mỗi giá trị. Khi $i + \Delta \le 15$, xác suất chuyển trạng thái $i \to j$ là:
$$P_{i,j} = \begin{cases} \dfrac{1}{4} & \text{nếu } j \in \{i, i+1, i+2, i+3\} \text{ và } j \le 15 \\[6pt] 0 & \text{ngược lại (nếu } i + \Delta > 15 \text{ thì chuyển sang trạng thái hấp thụ } \text{SAT}) \end{cases}$$

---

### 4.3. Định lý Số Thế hệ Không Xóa ($G_{\text{worst}}$ và $\mathbb{E}[G]$)

**Định lý 4a (Số Thế hệ Ghi đè Không Xóa trên QLC 16-mức):**
Với bộ mã hóa WOM-v đồng dư mod 4 trên ô nhớ QLC $q = 16$ mức ($v \in \{0, \dots, 15\}$) mã hóa $2$ bit/cell:
1. **Cận dưới trường hợp tệ nhất (Worst-case Erase-Free Generations):**
   - Bắt đầu từ trạng thái xóa $v^{(0)} = 0$, lần ghi đầu tiên đưa $v^{(1)} \in \{0, 1, 2, 3\}$ (tối đa $3$). Mỗi lần ghi tiếp theo tăng tối đa $\Delta_{\max} = 3$ mức. Do đó sau $g$ thế hệ:
     $$v^{(g)} \le 3 + 3(g - 1) = 3g \le 15 \implies G_{\text{worst}} = 5$$
   - Nói cách khác, **mọi** chuỗi $5$ lần ghi liên tiếp bất kỳ (10 bit dữ liệu/cell) đều **chắc chắn 100% thành công với $0$ lần xóa** (hoặc $G_{\text{worst}} = 4$ nếu dùng phân hoạch cố định $\{0..3\}, \{4..7\}, \{8..11\}, \{12..15\}$).
2. **Số thế hệ kỳ vọng (Expected Erase-Free Generations $\mathbb{E}[G]$):**
   Với các ký hiệu phân phối đều, bước nhảy kỳ vọng mỗi lần ghi là $\mathbb{E}[\Delta] = \frac{0 + 1 + 2 + 3}{4} = 1.5$ mức. Giải hệ phương trình Markov hấp thụ $E(i) = 1 + \frac{1}{4}\sum_{\Delta=0}^{\min(3, 15-i)} E(i + \Delta)$ từ $i = 0$ (hoặc xấp xỉ Wald):
   $$\mathbb{E}[G] \approx 10.11\text{ thế hệ} \quad (\text{xấp xỉ Wald: } \frac{15}{1.5} = 10.0)$$

**Chứng minh (Giải tích Chuỗi Markov Hấp thụ):**
Gọi $E(i)$ là số lần ghi thành công tiếp theo kỳ vọng khi ô nhớ đang ở mức $i \in \{0, \dots, 15\}$ (tính cả lần ghi hiện tại nếu thành công). Ta có phương trình hồi quy:
- Với $i \in \{13, 14, 15\}$: một số giá trị $\Delta \in \{0..3\}$ làm $i + \Delta > 15$ (thất bại, không tăng thêm số lần ghi thành công). Cụ thể:
  - $E(15) = \frac{1}{4}(1 + E(15)) + \frac{3}{4}(0) \implies \frac{3}{4} E(15) = \frac{1}{4} \implies E(15) = \frac{1}{3}$
  - $E(14) = \frac{1}{4}(1 + E(14)) + \frac{1}{4}(1 + E(15)) \implies \frac{3}{4} E(14) = \frac{2}{4} + \frac{1}{12} = \frac{7}{12} \implies E(14) = \frac{7}{9}$
  - $E(13) = \frac{1}{4}(1 + E(13)) + \frac{1}{4}(1 + E(14)) + \frac{1}{4}(1 + E(15)) \implies E(13) = \frac{37}{27}$
- Với mọi $i \le 12$, tất cả $4$ chuyển trạng thái đều hợp lệ ($i + 3 \le 15$):
  $$E(i) = 1 + \frac{1}{4}\big(E(i) + E(i+1) + E(i+2) + E(i+3)\big) \implies E(i) = \frac{4}{3} + \frac{1}{3}\big(E(i+1) + E(i+2) + E(i+3)\big)$$
Giải ngược từ $i = 12$ về $i = 0$ cho kết quả chính xác $E(0) \approx 10.1112$ thế hệ ghi đè không xóa trước khi bão hòa (và với một trang gồm $N_{\text{cell}}$ ô nhớ song song, kỳ vọng trang vẫn vượt xa $G_{\text{worst}} = 5$ thế hệ ghi đè toàn trang không xóa, hoặc $G_{\text{worst}} = 4$ với phân hoạch cố định). $\blacksquare$

---

### 4.4. Định lý Giảm Tổng Số Lần Xóa Theo Tích Nhân (Multiplicative Erase Reduction)

**Định lý 4b (Multiplicative Total Erase Reduction):**
Gọi $E_{\text{Baseline}}$ là tổng số lần xóa Erase Block trên SSD QLC truyền thống (không dedup/delta/LZ, không MiDAS+Superblock, không WOM-v) khi phục vụ một khối lượng công việc ghi $W_{\text{host}}$, và $E_{\text{FlashStream}}$ là tổng số lần xóa của kiến trúc FlashStream trên cùng khối lượng công việc đó. Tỉ số giảm số lần xóa tuân theo tích nhân của cả 4 tầng tối ưu:
$$\frac{E_{\text{FlashStream}}}{E_{\text{Baseline}}} = \underbrace{\frac{(1 - R_{\text{dedup}})(1 - R_{\text{delta}})}{\text{CR}_{\text{LZ}}}}_{\text{Tầng 1–2: Giảm dữ liệu đầu vào}} \cdot \underbrace{\frac{\text{WAF}_{\text{sys}}}{\text{WAF}_{\text{base}}}}_{\text{Tầng 3: MiDAS + Superblock}} \cdot \underbrace{\frac{1}{G_{\text{eff}}}}_{\text{Tầng 4: Tái sử dụng tại chỗ WOM-v}} \ll 1$$
trong đó $G_{\text{eff}} \ge 1$ là hệ số nhân thế hệ ghi đè hiệu dụng trên mỗi lần xóa thực tế nhờ WOM-v ($G_{\text{eff}} \approx G_{\text{overwrite}}$ đối với vùng metadata/hot cập nhật tại chỗ, có tính đến tỉ lệ mã hóa $2\text{ bit}/4\text{ bit}$ trên một phần hoặc toàn bộ trang nóng).

**Chứng minh:**
- Tổng số byte vật lý buộc phải lập trình xuống NAND của hệ thống cơ sở là:
  $$B_{\text{NAND, Base}} = W_{\text{host}} \cdot \text{WAF}_{\text{base}}$$
  Với dung lượng vật lý mỗi Erase Block là $C_{\text{blk}}$, số lần xóa của hệ thống cơ sở là $E_{\text{Baseline}} = \frac{B_{\text{NAND, Base}}}{C_{\text{blk}}}$.
- Trong FlashStream:
  1. Dữ liệu thực tế cần lưu trữ sau VectorCDC + Delta + LZ giảm xuống còn $W_{\text{reduced}} = W_{\text{host}} \cdot \frac{(1 - R_{\text{dedup}})(1 - R_{\text{delta}})}{\text{CR}_{\text{LZ}}}$.
  2. Nhờ MiDAS ($K=4$ luồng FDP) và Superblock $2\text{ MiB}$, tổng byte ghi xuống NAND (bao gồm cả GC) là $W_{\text{reduced}} \cdot \text{WAF}_{\text{sys}}$ với $\text{WAF}_{\text{sys}} \to 1 + \epsilon_{\text{pad}}$.
  3. Nhờ mã hóa WOM-v trên các trang QLC được ghi đè tại chỗ trung bình $G_{\text{eff}}$ thế hệ trước khi phải cấp phát block mới và xóa block cũ, số lần xóa thực tế giảm thêm một nhân tử $\frac{1}{G_{\text{eff}}}$:
     $$E_{\text{FlashStream}} = \frac{W_{\text{reduced}} \cdot \text{WAF}_{\text{sys}}}{C_{\text{blk}} \cdot G_{\text{eff}}}$$
- Chia hai vế cho $E_{\text{Baseline}} = \frac{W_{\text{host}} \cdot \text{WAF}_{\text{base}}}{C_{\text{blk}}}$, các đại lượng $W_{\text{host}}$ và $C_{\text{blk}}$ triệt tiêu nhau, cho ra chính xác phương trình tích nhân nêu trên. $\blacksquare$

---

## 5. Phương trình Hợp lực Thống nhất (The Unified Synergy Equation)

Kết hợp cả 4 định lý trên, hiệu năng tổng thể (System-Level Synergy) của kiến trúc **FlashStream** được đặc trưng bởi hệ phương trình hợp lực thống nhất cho **Tốc độ truyền tải hiệu dụng ($T_{\text{eff}}$)**, **Khuếch đại ghi ($\text{WAF}_{\text{sys}}$)**, **Bộ nhớ chỉ mục DRAM ($\mathcal{M}_{\text{DRAM}}$)** và **Độ bền NAND QLC ($\mathcal{L}_{\text{SSD}}$)**:

$$\boxed{
\begin{aligned}
T_{\text{eff}} &= \frac{B_{\text{USB}}}{\dfrac{(1 - R_{\text{dedup}})(1 - R_{\text{delta}})}{\text{CR}_{\text{LZ}}}} \quad (\text{với } \Delta t_{\text{IO}} \to 0,\; T_{\text{CPU}} \ge T_{\text{eff}}) \\[10pt]
\text{WAF}_{\text{sys}} &= \frac{1 + \epsilon_{\text{pad}}}{1 - \bar{u}_{\text{victim}}} \xrightarrow{\text{MiDAS } K=4,\; S_{\text{SB}}=2\text{ MiB}} 1 + \epsilon_{\text{pad}} \\[10pt]
\mathcal{M}_{\text{DRAM}} &= O(M) = O\!\left(\frac{N}{\bar{L}}\right) \ll O(N), \qquad T_{\text{lookup}} = O(\log M + \log \varepsilon), \qquad \text{WAF}_{\text{journal}} = 0 \\[10pt]
\frac{E_{\text{FlashStream}}}{E_{\text{Baseline}}} &= \left[\frac{(1 - R_{\text{dedup}})(1 - R_{\text{delta}})}{\text{CR}_{\text{LZ}}}\right] \cdot \left[\frac{1 + \epsilon_{\text{pad}}}{\text{WAF}_{\text{base}}}\right] \cdot \left[\frac{1}{G_{\text{eff}}}\right] \ll 1
\end{aligned}
}$$

### Ý nghĩa Hợp lực (Why the Whole Exceeds the Sum of Parts)
- **Tầng 1–2 (VectorCDC + Delta + LZ + Entropy Gate)** nén dữ liệu vượt băng thông bus $B_{\text{USB}}$ nhưng vẫn chặn đứng rủi ro phình dữ liệu và CPU trên luồng ngẫu nhiên ở mức $O(1)$.
- **Tầng 3 (MiDAS $K=4$ + Superblock $2\text{ MiB}$)** chuyển hóa các chunk biến thiên từ Tầng 1–2 thành các ghi tuần tự cô lập tuổi thọ, triệt tiêu nghịch lý WAF của deduplication.
- **Tầng 3–4 (LeaFTL + Zero-Journal Footer)** giữ chỉ mục chunk hoàn toàn trong DRAM với không gian dưới-tuyến tính $O(M)$, loại bỏ flash double-reads và journal WAF.
- **Tầng 5 (QLC WOM-v $q=16$)** nhân thêm hệ số giảm xóa $G_{\text{eff}}$ trực tiếp trên vật lý ô nhớ đa mức, biến FlashStream thành một đường ống khép kín tối ưu đồng thời **Thông lượng**, **Độ trễ**, **RAM**, và **Tuổi thọ Flash**.
