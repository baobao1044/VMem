# VMem — Virtual Memory: Commercial & Enterprise Licensing Terms
# Điều Khoản Cấp Phép Thương Mại & Doanh Nghiệp (Song Ngữ Anh – Việt)

- **SPDX Identifier**: `LicenseRef-Commercial` (Dual-Licensed alongside [`PolyForm-Noncommercial-1.0.0`](LICENSE))
- **Covered Software / Phần mềm áp dụng**: **VMem — Virtual Memory** (`HyperRAM`, `HyperVRAM`, `FlashStream`, and all 23 workspace crates, runtime `W^X` AVX2 JIT compilers, OpenCL GPU kernels, algorithms, schemas, and documentation)
- **Author & Exclusive Copyright Holder / Tác giả & Chủ sở hữu Bản quyền Độc quyền**: **Bui Gia Bao** (`@baobao1044`)
- **Official Repository / Kho mã nguồn chính thức**: <https://github.com/baobao1044/VMem>
- **Author Profile / Hồ sơ Tác giả**: <https://github.com/baobao1044>
- **Commercial Licensing Contact / Liên hệ Cấp phép Thương mại**: GitHub [`@baobao1044`](https://github.com/baobao1044) | Email ID: `baobgg1` (`baobgg1@gmail.com`)

---

## PART I — ENGLISH LEGAL TERMS (AUTHORITATIVE COMMERCIAL POLICY)

### 1. Dual-Licensing Architecture & Exclusive Ownership

**VMem — Virtual Memory** (comprising **HyperRAM**, **HyperVRAM**, and **FlashStream**) is authored and owned exclusively by **Bui Gia Bao (`@baobao1044`)**. All copyrights, patentable inventions, trade dress, architectural designs, and moral rights in the Software are expressly reserved worldwide.

The Software is NOT released under a permissive open-source license (such as MIT, Apache-2.0, or BSD). Instead, it is strictly dual-licensed:

1. **Non-Commercial Track ([`LICENSE`](LICENSE) — PolyForm Noncommercial License 1.0.0)**: Free of charge **solely** for personal non-commercial use, students, classroom education, and non-profit academic/public research, strictly conditioned on retaining all `Required Notice:` lines, [`NOTICE`](NOTICE) attribution, and [`CITATION.cff`](CITATION.cff) academic citation.
2. **Commercial Enterprise Track (This Document — `LicenseRef-Commercial`)**: Any use outside the narrow non-commercial scope of PolyForm Noncommercial License 1.0.0 **strictly requires a separate, paid, countersigned written VMem Commercial Enterprise License Agreement** executed directly with **Bui Gia Bao (`@baobao1044`)** *prior* to deployment or commercial use.

### 2. What Requires a Paid Commercial License (Zero Corporate Loopholes)

A paid **VMem Commercial Enterprise License** is legally mandatory for **any** use, reproduction, compilation, modification, linking (static, dynamic, FFI, IPC, or subprocess), benchmarking for commercial product development, deployment, or distribution of any part of **VMem — Virtual Memory** **by, within, or on behalf of** any for-profit company, corporation, limited liability company (LLC), partnership, startup (whether pre-revenue, bootstrapped, or venture-funded), sole proprietorship, independent contractor, consultancy, or any other revenue-generating entity or commercial activity.

Without limitation, a **Paid Commercial License is REQUIRED** for every one of the following scenarios — **even if you never distribute the Software or binaries externally**:

1. **Internal R&D, Staging, CI/CD, and Internal Production Servers ("Internal Use Is Commercial Use")**:
   Running `HyperRAM`, `HyperVRAM`, `FlashStream`, or any of the 23 VMem crates on internal corporate laptops, workstations, build runners, developer environments, staging clusters, or internal production servers of a for-profit organization. Unlike copyleft licenses (e.g., GPL/AGPL) that trigger only upon distribution or network access, PolyForm Noncommercial 1.0.0 restricts **use itself** to non-commercial purposes.
2. **Internal Data Analytics, Columnar Databases & Telemetry Pipelines**:
   Using VMem's `SplitPlane`, `VarWidthPFOR`, `BitSlice`, `W^X` AVX2 Fused JIT, `VirtualRamPool`, `AMAC` prefetcher, or RAPL energy scheduler for internal business intelligence, OLAP/columnar analytics, financial/quant trading, log/telemetry processing, caching, or operational cost reduction.
3. **Commercial AI, Machine Learning & LLM Training or Inference**:
   Using `HyperVRAM` (Group-32 `INT4` Fused OpenCL/AVX2 GEMV, Flash-Decoding Compressed `INT4` KV-Cache), `HyperVectorKV`, or `hyperram-faiss-duel` vector search kernels to train, fine-tune, quantize, evaluate, embed, index, or serve commercial AI/ML/LLM models, RAG pipelines, or internal enterprise AI assistants.
4. **SaaS, PaaS, DBaaS, Cloud, Managed Service & API Hosting (No Network-Wrapper Loophole)**:
   Exposing capabilities powered directly or indirectly by VMem over HTTP/REST, gRPC, WebSocket, GraphQL, RPC, cloud functions, containers, or managed virtual machines, whether billed per-request, via subscription, ad-supported, freemium, or bundled with other commercial services.
5. **Hardware, OS Driver, Memory Optimizer, Storage Controller & OEM / ISV Embedding**:
   Embedding, linking, or shipping any VMem crate, Windows 11 Working-Set Reclaimer (`hyperram-win11`), `.fls` container engine (`flashstream-engine`), `MiDAS` + `LeaFTL` superblock engine, or `WOM-v` QLC encoder inside commercial desktop utilities, system optimizers, database engines, game engines, backup appliances, USB/SSD firmware utilities, OS images, or OEM hardware.
6. **Paid Client Engagements, Consulting & Commercial Support**:
   Using VMem as a tool during paid consulting, IT optimization, data migration/archival (`flashstream-engine pack/sync`), Managed Service Provider (MSP) operations, or delivering software/reports derived from VMem to a paying client.
7. **Corporate Research Labs & Affiliated Entities**:
   An internal R&D division, AI lab, or subsidiary owned by, controlling, or under common control with a for-profit enterprise constitutes `"Your company"` under PolyForm Noncommercial License 1.0.0 and **does NOT qualify** as a "Noncommercial Organization."

### 3. What Is 100% Free (Non-Commercial Safe Harbor)

No commercial fee is required when **all** of the following conditions are met under the [PolyForm Noncommercial License 1.0.0](LICENSE):

- **Personal Hobby & Individual Self-Study**: Private individuals studying memory-hierarchy mathematics, SIMD/AVX2 assembly, `W^X` JIT compilation, OpenCL GPU kernels, or NAND Flash algorithms on personal machines without any anticipated commercial application;
- **Students & Classroom Teaching**: High-school, undergraduate, graduate, and doctoral students using VMem for coursework, theses, dissertations, or classroom demonstrations, and accredited educational institutions teaching systems architecture;
- **Non-Profit Academic & Public Scientific Research**: Non-profit universities, charitable foundations, public research institutes, and government scientific bodies conducting non-commercial research and publishing open scientific benchmarks;
- **Mandatory Attribution Condition**: You **must** retain [`LICENSE`](LICENSE) (including every `Required Notice:` line verbatim) and [`NOTICE`](NOTICE) in all copies, forks, and derivatives, and cite **Bui Gia Bao (`@baobao1044`)** via [`CITATION.cff`](CITATION.cff) in all academic papers, technical reports, slides, and benchmark publications referencing or comparing against VMem.

### 4. Commercial License Tiers & Benefits

Organizations holding a countersigned **VMem Commercial Enterprise License** receive rights prohibited under the non-commercial license:

| Tier | Target Organization | Key Commercial Rights Granted |
| :--- | :--- | :--- |
| **Startup / Indie Commercial** | Early-stage companies & small commercial teams | Right to deploy VMem internally and in 1 commercial product/service without copyleft source-disclosure obligations. |
| **Enterprise Production & SaaS/AI** | Mid-to-large corporations, AI labs, Cloud/SaaS providers | Organization-wide internal production servers, commercial AI/LLM inference & vector search clusters, SaaS/API hosting, patent grant for commercial use, and indemnify/compliance documentation. |
| **OEM / ISV Embedded Distribution** | Software vendors, PC/OS utility makers, storage/hardware OEMs | Royalty-bearing or flat-buyout license to distribute compiled VMem binaries inside proprietary commercial software, drivers, or hardware appliances while keeping licensee code 100% closed-source. |

### 5. Automatic License Termination, Audit Rights & Legal Enforcement

1. **No License & *Ab Initio* Voidance upon Unauthorized Commercial Use**:
   If you or your company deploy, integrate, or use **VMem — Virtual Memory** (or any modified version, translation, or clean-room port created after inspecting VMem's protected source expression) for any commercial or for-profit purpose without an active, fully paid written Commercial License signed by **Bui Gia Bao**, you have **zero license** to the Software. Any purported Copyright License or Patent License under PolyForm Noncommercial License 1.0.0 is **inapplicable and void *ab initio*** as to such commercial use, and terminates immediately upon failure to cure within the strict bounds of applicable law.
2. **International & Domestic Statutory Protection**:
   Unauthorized commercial deployment or removal of `Required Notice:` / [`NOTICE`](NOTICE) attribution constitutes **willful copyright infringement, removal/alteration of Copyright Management Information (CMI), and unauthorized exploitation of protected intellectual property** actionable under:
   - The **Berne Convention for the Protection of Literary and Artistic Works**;
   - The **WIPO Copyright Treaty (WCT)** and the **WTO TRIPS Agreement**;
   - The **United States Copyright Act and Digital Millennium Copyright Act (DMCA)**, `17 U.S.C. § 101 et seq.`, `17 U.S.C. § 504` (statutory damages for willful infringement), and `17 U.S.C. § 1202` (integrity of Copyright Management Information);
   - **The Law on Intellectual Property of Vietnam** (*Luật Sở hữu trí tuệ Việt Nam số 50/2005/QH11, được sửa đổi, bổ sung các năm 2009, 2019 và Luật số 07/2022/QH15*) and applicable civil, administrative, and criminal enforcement statutes in all jurisdictions where the infringer operates or distributes products.
3. **Cumulative Legal Remedies**:
   In any enforcement action against unlicensed commercial use, the Copyright Holder expressly reserves the right to seek and obtain:
   - Immediate temporary, preliminary, and permanent **injunctive relief** prohibiting operation, hosting, sale, or distribution of infringing servers, AI pipelines, or software products;
   - **Disgorgement of all direct and indirect commercial profits** and cost savings attributable to infringement, plus **statutory damages** and **retroactive Enterprise Commercial License fees** calculated at standard post-audit enforcement multipliers;
   - **Court-ordered discovery and independent compliance audits** of build systems, container registries, cloud deployments, and binary artifacts; and
   - Full recovery of **attorneys' fees, forensic expert costs, investigative expenses, and court costs**.

### 6. How to Purchase a Commercial License

To request a quote or execute a **Startup, Enterprise, or OEM Commercial License Agreement**, contact the Author and Exclusive Copyright Holder directly prior to commercial deployment:

- **Licensor**: **Bui Gia Bao** (`@baobao1044`)
- **GitHub**: <https://github.com/baobao1044> (Repository: <https://github.com/baobao1044/VMem>)
- **Email**: `baobgg1@gmail.com` (Email ID: `baobgg1`)

Please include in your inquiry:
1. Legal name, website, and jurisdiction of your company/organization;
2. Requested tier (**Startup**, **Enterprise Production / SaaS / AI**, or **OEM / ISV Embedded**);
3. Target VMem subsystems (`HyperRAM`, `HyperVRAM`, `FlashStream`, or full 23-crate workspace); and
4. Estimated deployment scale (number of developers, servers/GPU nodes, or shipped client endpoints).

---

## PHẦN II — ĐIỀU KHOẢN CẤP PHÉP THƯƠNG MẠI & DOANH NGHIỆP (BẢN TIẾNG VIỆT)

### 1. Kiến trúc Bản quyền Kép (Dual-Licensing) & Quyền Sở hữu Độc quyền

Toàn bộ hệ sinh thái **VMem — Virtual Memory** (bao gồm **HyperRAM**, **HyperVRAM**, **FlashStream**, toàn bộ 23 crate Rust thuần, trình biên dịch JIT mã máy `W^X` AVX2, các nhân OpenCL song GPU, thuật toán toán học, bộ đo kiểm và tài liệu đi kèm) là tài sản trí tuệ độc quyền của tác giả **Bùi Gia Bảo (`Bui Gia Bao` / `@baobao1044`)**. Mọi quyền tác giả, quyền nhân thân, quyền tài sản và quyền đối với sáng chế/giải pháp kỹ thuật đều được bảo lưu tuyệt đối trên phạm vi toàn cầu.

Phần mềm **KHÔNG** phát hành theo các giấy phép mã nguồn mở cho phép thương mại hóa tự do (như MIT, Apache-2.0 hay BSD), mà áp dụng cơ chế **Cấp phép Kép (Dual-Licensing)** chặt chẽ:

1. **Nhánh Phi Thương Mại ([`LICENSE`](LICENSE) — PolyForm Noncommercial License 1.0.0)**: Miễn phí **duy nhất** cho cá nhân tự học/nghiên cứu phi thương mại, học sinh – sinh viên, giảng dạy trên lớp và các viện/trường nghiên cứu khoa học phi lợi nhuận, với điều kiện bắt buộc giữ nguyên vẹn các dòng `Required Notice:`, tệp ghi công [`NOTICE`](NOTICE) và trích dẫn học thuật [`CITATION.cff`](CITATION.cff).
2. **Nhánh Thương Mại Doanh Nghiệp (Văn bản này — `LicenseRef-Commercial`)**: Mọi hành vi sử dụng nằm ngoài phạm vi phi thương mại nêu trên **bắt buộc phải có Hợp đồng Cấp phép Thương mại VMem (Paid Commercial Enterprise License) bằng văn bản có chữ ký của Bùi Gia Bảo (`@baobao1044`)** *trước khi* triển khai hoặc khai thác.

### 2. Các Trường hợp BẮT BUỘC Phải Mua Giấy Phép Thương Mại (Khép Kín Mọi Kẽ Hở Pháp Lý)

Bất kỳ tổ chức kinh doanh vì mục đích lợi nhuận nào — bao gồm doanh nghiệp, công ty cổ phần, công ty TNHH, tập đoàn, công ty khởi nghiệp (**Startup** dù chưa có doanh thu hay đã gọi vốn), hộ kinh doanh, nhà thầu độc lập, công ty tư vấn hoặc tổ chức tạo doanh thu — **đều bắt buộc phải mua Giấy phép Thương mại** cho mọi hành vi sao chép, biên dịch, chỉnh sửa, tích hợp, liên kết (static/dynamic/FFI/IPC), đo kiểm phục vụ phát triển sản phẩm thương mại, vận hành hoặc phân phối **VMem — Virtual Memory**.

Đặc biệt, **Giấy phép Thương mại là BẮT BUỘC** trong tất cả các trường hợp sau đây (kể cả khi doanh nghiệp **không hề phân phối mã nguồn hay file thực thi ra bên ngoài**):

1. **Máy chủ Nội bộ, R&D Doanh nghiệp, CI/CD & Môi trường Sản xuất Nội bộ ("Sử dụng nội bộ trong doanh nghiệp là sử dụng thương mại")**:
   Chạy `HyperRAM`, `HyperVRAM`, `FlashStream` hoặc bất kỳ crate nào của VMem trên máy trạm nhân viên, máy chủ R&D, hệ thống build/test hoặc cụm máy chủ sản xuất nội bộ của công ty vì lợi nhuận. Khác với GPL/AGPL chỉ kích hoạt khi phân phối, PolyForm Noncommercial 1.0.0 giới hạn trực tiếp ngay từ **quyền sử dụng (`Use`)**.
2. **Phân tích Dữ liệu Nội bộ, Cơ sở Dữ liệu Cột (OLAP) & Tối ưu Hạ tầng**:
   Sử dụng đại số nội thanh ghi (`SplitPlane`, `VarWidthPFOR`, `BitSlice`), `W^X` AVX2 Fused JIT, `VirtualRamPool`, `AMAC` hoặc bộ lập lịch năng lượng RAPL để tăng tốc truy vấn dữ liệu, giao dịch tài chính, xử lý log/telemetry hoặc tiết kiệm chi phí RAM/điện năng/SSD trong doanh nghiệp.
3. **Huấn luyện, Tinh chỉnh & Suy luận AI / LLM Thương mại**:
   Sử dụng `HyperVRAM` (nhân OpenCL/AVX2 `INT4` GEMV, Flash-Decoding nén `INT4` KV-Cache), `HyperVectorKV` hoặc nhân tìm kiếm vector `hyperram-faiss-duel` để huấn luyện, lượng tử hóa, nhúng vector (RAG) hoặc phục vụ suy luận mô hình AI/LLM cho sản phẩm hoặc quy trình nội bộ của doanh nghiệp.
4. **Cung cấp Dịch vụ SaaS, PaaS, Cloud, Managed Service hoặc Bọc qua API**:
   Đặt VMem phía sau REST API, gRPC, WebSocket, GraphQL, microservice hoặc nền tảng đám mây để phục vụ khách hàng (dù thu phí trực tiếp, thuê bao, freemium hay thu doanh thu quảng cáo). Việc bọc VMem sau API mạng **không** miễn trừ nghĩa vụ mua bản quyền thương mại.
5. **Nhúng vào Phần cứng, Driver, Tiện ích Hệ điều hành hoặc Sản phẩm OEM / ISV**:
   Tích hợp hoặc đóng gói VMem, bộ tối ưu Working Set Windows 11 (`hyperram-win11`), định dạng `.fls` (`flashstream-engine`), bộ lưu trữ `MiDAS` + `LeaFTL` hoặc mã hóa `WOM-v` QLC vào phần mềm thương mại, phần mềm tối ưu máy tính, engine cơ sở dữ liệu/game, thiết bị sao lưu, USB/SSD hoặc thiết bị OEM.
6. **Dịch vụ Tư vấn, Triển khai Thu phí & Hỗ trợ Kỹ thuật Thương mại**:
   Sử dụng VMem trong quá trình cung cấp dịch vụ tư vấn CNTT, tối ưu hệ thống, di chuyển/sao lưu dữ liệu hoặc bàn giao kết quả cho khách hàng trả phí.
7. **Phòng Lab Nghiên cứu Trực thuộc Tập đoàn Vì Lợi nhuận**:
   Bộ phận R&D, phòng thí nghiệm AI hoặc công ty con thuộc quyền sở hữu/kiểm soát của doanh nghiệp thương mại được định nghĩa là `"Your company"` theo PolyForm Noncommercial 1.0.0 và **không** được hưởng quy chế tổ chức phi thương mại.

### 3. Các Trường hợp Miễn Phí 100% (Vùng An Toàn Phi Thương Mại)

Bạn được sử dụng **miễn phí 100%** theo [PolyForm Noncommercial License 1.0.0](LICENSE) khi thuộc các đối tượng sau và tuân thủ đầy đủ nghĩa vụ ghi công:

- **Cá nhân tự học & Đam mê công nghệ**: Nghiên cứu toán học hệ thống, lập trình SIMD AVX2, trình biên dịch JIT `W^X`, nhân GPU OpenCL và bộ nhớ Flash trên máy tính cá nhân không nhằm mục đích thương mại;
- **Học sinh, Sinh viên & Giảng dạy Học đường**: Sử dụng cho đồ án môn học, khóa luận tốt nghiệp, luận văn thạc sĩ/tiến sĩ và giảng dạy tại các cơ sở giáo dục;
- **Nghiên cứu Khoa học Học thuật Phi lợi nhuận**: Các trường đại học công lập/phi lợi nhuận, viện nghiên cứu khoa học công bố kết quả nghiên cứu mở vì lợi ích cộng đồng;
- **Điều kiện Bắt buộc về Ghi công & Trích dẫn**: Giữ nguyên vẹn toàn văn [`LICENSE`](LICENSE) (bao gồm đầy đủ các dòng `Required Notice:`) và tệp [`NOTICE`](NOTICE) trong mọi bản sao, bản fork hoặc bản phái sinh; đồng thời trích dẫn chính thức tác giả **Bui Gia Bao (`@baobao1044`)** theo [`CITATION.cff`](CITATION.cff) trong mọi bài báo khoa học, báo cáo kỹ thuật và bài đo kiểm có sử dụng hoặc đối sánh với VMem.

### 4. Chấm dứt Quyền Tự động & Chế tài Thực thi Pháp lý

1. **Vô hiệu hóa Quyền Sử dụng Ngay từ Đầu (*Ab Initio*)**:
   Mọi hành vi triển khai, tích hợp hoặc khai thác thương mại **VMem — Virtual Memory** (hoặc bản chỉnh sửa, bản dịch chuyển ngôn ngữ dựa trên mã nguồn VMem) khi chưa có Hợp đồng Cấp phép Thương mại hợp lệ có chữ ký của **Bùi Gia Bảo** đều đồng nghĩa với việc bên vi phạm **không có bất kỳ giấy phép bản quyền hay bằng sáng chế nào** (vô hiệu *ab initio* đối với cả Copyright License và Patent License).
2. **Căn cứ Bảo hộ Pháp lý Quốc tế & Việt Nam**:
   Hành vi khai thác thương mại trái phép hoặc xóa bỏ thông tin quản lý quyền tác giả (`Required Notice:`, [`NOTICE`](NOTICE)) là hành vi **xâm phạm cố ý quyền tác giả và quyền sở hữu trí tuệ**, bị xử lý nghiêm minh theo:
   - **Luật Sở hữu trí tuệ Việt Nam** (*Luật số 50/2005/QH11, sửa đổi bổ sung năm 2009, 2019 và Luật số 07/2022/QH15*) cùng các quy định xử phạt dân sự, hành chính và hình sự hiện hành;
   - **Công ước Berne**, **Hiệp ước Bản quyền WIPO (WCT)**, **Hiệp định TRIPS**; và
   - **Đạo luật Bản quyền Hoa Kỳ & DMCA** (`17 U.S.C. § 101 et seq.`, `§ 504`, `§ 1202`).
3. **Biện pháp Khắc phục & Bồi thường**:
   Chủ sở hữu bản quyền bảo lưu toàn quyền yêu cầu Tòa án và cơ quan có thẩm quyền áp dụng biện pháp khẩn cấp tạm thời và lệnh cấm vĩnh viễn (**injunctive relief**) buộc ngừng vận hành máy chủ/sản phẩm vi phạm, thu hồi toàn bộ lợi nhuận bất chính, truy thu phí bản quyền Enterprise kèm hệ số phạt vi phạm cố ý, kiểm toán độc lập hệ thống (**audit/discovery**), và buộc bên vi phạm thanh toán toàn bộ chi phí luật sư, giám định kỹ thuật và án phí.

### 5. Thông Tin Liên Hệ Mua Bản Quyền Thương Mại (Startup / Enterprise / OEM)

Để nhận báo giá và ký kết Hợp đồng Cấp phép Thương mại (**Startup**, **Enterprise Production / SaaS / AI**, hoặc **OEM / ISV Embedded**), vui lòng liên hệ trực tiếp Tác giả & Chủ sở hữu Bản quyền Độc quyền:

- **Tác giả & Chủ sở hữu Bản quyền**: **Bui Gia Bao (Bùi Gia Bảo)** — GitHub: [`@baobao1044`](https://github.com/baobao1044)
- **Kho mã nguồn chính thức**: <https://github.com/baobao1044/VMem>
- **Email liên hệ cấp phép**: `baobgg1@gmail.com` (Email ID: `baobgg1`)
