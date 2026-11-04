# Smart Dormitory AI Service

Service AI (FastAPI) của hệ thống quản lý ký túc xá. Service làm **ba việc**:

| Phần | Làm gì | Dùng gì |
|---|---|---|
| **1. Hỏi đáp nội quy (RAG)** | Sinh viên hỏi, AI trả lời **dựa trên tài liệu nội quy** và ghi rõ nguồn `[S1]`, `[S2]`... | MongoDB Atlas Vector Search + Gemini |
| **2. Phát hiện bất thường điện nước** | Mỗi giờ chấm điểm rủi ro 0–1 cho từng phòng (rò nước, quá tải, sụt áp...) | Isolation Forest (scikit-learn) + luật nghiệp vụ |
| **3. Tra cứu dữ liệu nghiệp vụ** | Đề nghị tool theo quyền; Spring thực thi trên database và AI tổng hợp từ chứng cứ | Gemini function calling + kiểm chứng số liệu |

```text
React ──► Spring Boot ──► AI Service (FastAPI)
                              ├─ RAG ─────────► MongoDB Atlas (tài liệu + vector) + Gemini (embedding, trả lời)
                              └─ Bất thường ──► model trong app/modules/anomaly/models
IoT service ── mỗi giờ ──► POST /anomaly/predict
```

Spring Boot giữ tài khoản, phân quyền và dữ liệu nghiệp vụ. AI service chỉ giữ tài liệu, vector,
lịch sử hỏi đáp và model. Xem thêm [docs/architecture.md](docs/architecture.md).

Tra cứu database không cấp SQL tùy ý cho model. Xem [triển khai và đánh giá](docs/chat-database-evaluation.md) về 30 tool ở backend, nguồn dữ liệu, 32 fixture offline và bước nghiệm thu Gemini thật.

---

## Chạy nhanh

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
copy .env.example .env        # rồi điền MONGODB_URI, GEMINI_API_KEY (mục Cấu hình)
uvicorn app.main:app --reload
```

- Swagger: `http://localhost:8000/docs`
- Kiểm tra sống: `POST http://localhost:8000/api/sdms/v1/health/live`
- Kiểm tra sẵn sàng (MongoDB + cấu hình Gemini): `POST /api/sdms/v1/health/ready`

Phần phát hiện bất thường chạy được ngay, không cần MongoDB hay Gemini, vì model đã đóng sẵn trong repo.

---

## Cấu hình (`.env`)

| Biến | Bắt buộc | Ý nghĩa |
|---|---|---|
| `MONGODB_URI` | RAG | URI MongoDB Atlas (password đã URL-encode) |
| `MONGODB_DATABASE` | | Mặc định `smart_dormitory_ai` |
| `GEMINI_API_KEY` | RAG | Key Google AI Studio, **có tính phí**. Chỉ để trong `.env`, không commit |
| `GEMINI_LLM_MODEL` / `GEMINI_EMBEDDING_MODEL` | | `gemini-2.5-flash` / `gemini-embedding-001` |
| `MONGODB_GEMINI_VECTOR_INDEX`, `EMBEDDING_DIMENSIONS` | | `rag_gemini_vector_index`, 1536 |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | | Độ dài đoạn cắt tài liệu (mặc định 350 ký tự, không chồng lấn) |
| `RETRIEVAL_LIMIT`, `RETRIEVAL_CANDIDATES` | | Đưa cho Gemini tối đa 6 nguồn (trọn Điều/mục), chọn từ 20 đoạn ứng viên |
| `RETRIEVAL_MIN_SCORE`, `RETRIEVAL_SOURCE_MAX_CHARS` | | Bỏ đoạn có điểm < 0,78; mỗi nguồn tối đa 1.800 ký tự |
| `RETRIEVAL_HYBRID`, `RETRIEVAL_LEXICAL_WEIGHT` | | Xếp hạng lại thêm bằng khớp từ khóa (mặc định tắt, xem mục D) |
| `GEMINI_RETRY_ATTEMPTS`, `GEMINI_RETRY_MAX_DELAY` | | Tự gọi lại khi Gemini báo 500/502/503/504: tối đa 4 lần, chờ tối đa 30 giây; không tự gọi lại lỗi quota 429 |
| `LLM_ANSWER_TEMPERATURE`, `LLM_ANSWER_THINKING_BUDGET` | | Bước trả lời: nhiệt độ 0,2, suy luận 512 token (chỉ gemini-2.5-flash) |
| `SERVICE_AUTH_ENABLED`, `INTERNAL_SERVICE_TOKEN` | Production | Spring Boot gửi token này khi gọi AI. Local để `false` |
| `ANOMALY_MODEL_STORE_DIR` | Nút Train lại | Thư mục ghi được để lưu model train lại (Docker volume). Để trống thì tắt nút |
| `IOT_MONGODB_URI`, `IOT_MONGODB_DATABASE` | | Chỉ đặt khi telemetry IoT nằm ở MongoDB khác. Để trống thì dùng `MONGODB_*` |

`GEMINI_API_KEY` (gọi model) và `INTERNAL_SERVICE_TOKEN` (xác thực giữa các service) là hai thứ
khác nhau, không thay thế cho nhau.

### Khi chat báo hết hạn mức Gemini

Gemini trả `429 RESOURCE_EXHAUSTED` khi project vượt hạn mức. Kiểm tra quota của đúng
project chứa API key đang dùng trên VPS trong [Google AI Studio](https://ai.dev/rate-limit).
Hạn mức áp dụng theo project, không theo API key; tạo key khác trong cùng project không
làm tăng quota. Xem [tài liệu giới hạn Gemini](https://aistudio.google.com/docs/rate-limits).
Nếu hết quota ngày, chờ quota được đặt lại hoặc cấu hình billing/quota phù hợp cho project đó.
Khởi động lại container không đặt lại quota.

AI service dừng lượt hỏi ngay khi nhận 429, kể cả ở bước phân loại hoặc viết lại câu hỏi;
không tiếp tục gọi Gemini qua luồng dự phòng. Phản hồi gồm:

- HTTP `429`, mã `ai_quota_exhausted` nếu hết quota ngày, hoặc `ai_rate_limited` với giới hạn khác.
- `Retry-After` và `retry_after_seconds` nếu Gemini cung cấp thời gian thử lại.
- Thông báo an toàn cho người dùng, không trả nguyên payload lỗi của nhà cung cấp.

Backend giữ HTTP 429 và `Retry-After`, đổi mã thành `AI_QUOTA_EXHAUSTED` hoặc
`AI_RATE_LIMITED` cho web/mobile. Lỗi dịch vụ ngoài khác vẫn trả 502.
Health check sống trả 200 chỉ xác nhận service đang chạy, không xác nhận Gemini còn quota.

Sau khi đồng bộ mã nguồn đã sửa lên VPS, build và tạo lại **cả AI service lẫn backend**:

```bash
cd /opt/sdms/smart-dormitory-management-system-iot
sudo docker compose -f deploy/compose.stack.yml build ai-service backend
sudo docker compose -f deploy/compose.stack.yml up -d --no-deps ai-service backend
```

Nếu thay đổi cấu hình trong `.env` của AI service, cần tạo lại container `ai-service`
để nạp giá trị mới. Bản sửa xử lý lỗi không tự tăng quota Gemini.

---

## Phần 1: Hỏi đáp nội quy (RAG)

### Ý tưởng

LLM không biết nội quy KTX. Vì vậy trước khi trả lời, hệ thống **tìm các đoạn nội quy liên quan**
rồi đưa cho Gemini cùng câu hỏi, và yêu cầu Gemini **chỉ trả lời từ các đoạn đó, có ghi nguồn**.
Đó là RAG (Retrieval-Augmented Generation).

### A. Nạp tài liệu (`POST /documents`)

```text
File PDF/DOCX/TXT/MD
  → kiểm tra đuôi file, kích thước (≤ 10 MB), trùng nội dung (SHA-256)
  → đọc chữ theo trang
  → cắt đoạn ~350 ký tự theo đoạn văn/câu, gắn tiêu đề "Chương › Điều"
  → Gemini tạo vector 1536 chiều cho mỗi đoạn (kèm tiêu đề để đoạn ngắn vẫn có ngữ cảnh)
  → lưu đoạn + vector vào MongoDB (có số phiên bản tài liệu)
```

Tài liệu có thể bật/tắt (`PATCH /documents/{id}/availability`) hoặc xóa kèm vector.

### B. Trả lời câu hỏi (`POST /chat`)

```text
Câu hỏi
  1. Nếu là câu hỏi nối tiếp ("thế còn phòng 8 người?") → Gemini viết lại thành câu hỏi đầy đủ
  2. Gemini tạo vector cho câu hỏi
  3. Atlas Vector Search lấy 20 đoạn ứng viên, bỏ đoạn có điểm < 0,78 và đoạn trùng
  4. Không còn đoạn nào → "Chưa tìm thấy thông tin phù hợp trong tài liệu của KTX."
  5. Gom đoạn thành ≤ 6 nguồn: mỗi nguồn là trọn Điều/mục chứa đoạn tìm được (≤ 1.800 ký tự),
     nhiều đoạn cùng Điều chỉ chiếm một nguồn; tài liệu không có Chương/Điều thì lấy đoạn liền kề
  6. Gửi Gemini: câu hỏi + các nguồn đánh số [S1], [S2]...
  7. Chỉ giữ trích dẫn mà câu trả lời thật sự nhắc tới (kể cả dạng [S1, S3]);
     không trích nguồn nào ⇒ grounded = false
  8. Lưu lịch sử hỏi đáp (để hỏi tiếp và để đánh giá 1–5 sao)
```

Ví dụ:

```json
{ "question": "Sinh viên phải về ký túc xá trước mấy giờ?", "user_id": "student-001" }
```

Kết quả gồm `answer`, `citations` (tên file, trang, mục, trích đoạn), `grounded`,
`conversation_id` (gửi lại để hỏi tiếp) và `interaction_id` (dùng để đánh giá).

### C. Thiết lập lần đầu trên MongoDB Atlas

1. Tạo database user và cho phép IP máy trong **Network Access**.
2. Điền `MONGODB_URI` vào `.env`. Service tự tạo database `smart_dormitory_ai`.
3. Tạo Vector Search index (chạy lại nhiều lần vẫn an toàn):
   ```powershell
   .\.venv\Scripts\python.exe -m scripts.create_vector_index
   ```
4. Nếu đã có tài liệu cũ (vector OpenAI trước đây), tạo vector Gemini cho chúng. Script này chạy
   tiếp được nếu bị ngắt:
   ```powershell
   .\.venv\Scripts\python.exe -m scripts.reembed_existing_chunks
   ```

Nếu đổi model embedding hoặc `EMBEDDING_DIMENSIONS` thì phải tạo index và bộ vector mới; không trộn
vector của các model khác nhau.

### D. Test và đo chất lượng RAG

**Tập test RAG** là một file JSONL, mỗi dòng là một câu hỏi kèm đáp án mong đợi:

| File | Trạng thái |
|---|---|
| `tests/evaluation/datasets/rag_eval_vi.example.jsonl` | **Chỉ là mẫu định dạng** (3 dòng giữ chỗ) |
| `tests/evaluation/datasets/rag_eval_vi.jsonl` | **Chưa có.** Cần soạn 60–100 câu từ nội quy KTX thật đã upload |
| `tests/evaluation/rag_eval_report.json` | Kết quả, do script ghi ra sau khi chạy |

Ví dụ (nội dung minh họa):

```json
{"id": "Q01", "question": "Sinh viên phải về KTX trước mấy giờ?", "expected_contains": ["23 giờ"]}
{"id": "Q02", "question": "Nếu vi phạm thì sao?", "expected_contains": ["khiển trách"], "history": [["Sinh viên phải về KTX trước mấy giờ?", "..."]]}
{"id": "Q03", "question": "Giá vé xe buýt là bao nhiêu?", "must_refuse": true}
```

- `expected_contains`: cụm từ phải có trong **đoạn tài liệu đúng**.
- `history`: các lượt hỏi trước, để test câu hỏi nối tiếp.
- `must_refuse`: tài liệu không có thông tin, nên AI phải **không** trả lời có căn cứ.

Nên có đủ các nhóm: tra cứu trực tiếp, câu cần nhiều điều khoản, câu nối tiếp, câu có số liệu hoặc
mức phạt, và câu ngoài tài liệu.

**Cách test:** với mỗi câu, script hỏi đúng như người dùng (qua MongoDB + Gemini thật), rồi đo:

| Chỉ số | Ý nghĩa |
|---|---|
| **Hit@k** | Đoạn đúng có nằm trong k đoạn tìm được không (mặc định k = 5) |
| **MRR** | Đoạn đúng xếp hạng càng cao càng tốt (hạng 1 → 1, hạng 2 → 0,5, ...) |
| **Trả lời có căn cứ đúng** | Câu trả lời trích dẫn đúng đoạn chứa `expected_contains` |
| **Từ chối đúng** | Câu `must_refuse` được trả lời "không tìm thấy" |
| **Độ trễ P50/P95** | Thời gian trả lời |

| **Đáp án trong ngữ cảnh** (`context_hit`, `context_mrr`) | Nguồn (trọn Điều) gửi cho Gemini có chứa `expected_contains` không, và xếp thứ mấy |

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_rag.py tests/evaluation/datasets/rag_eval_vi.jsonl --k 5
# Chỉ đo truy xuất (không gọi Gemini trả lời) — hợp với hạn mức gói miễn phí
.\.venv\Scripts\python.exe scripts/evaluate_rag.py tests/evaluation/datasets/rag_eval_nghiep_vu_vi.jsonl --retrieval-only
# Đo cả câu trả lời nhưng nghỉ giữa các câu để không vượt 5 lượt/phút
.\.venv\Scripts\python.exe scripts/evaluate_rag.py tests/evaluation/datasets/rag_eval_nghiep_vu_vi.jsonl --limit 10 --delay 30
```

Câu hỏi đánh giá được lưu với `user_id=rag-eval` để dễ lọc hoặc xóa.

**Hạn mức Gemini gói miễn phí** (kiểm tra 10/10/2026): `gemini-2.5-flash` 5 lượt/phút và **20 lượt/ngày**,
embedding 1.000 lượt/ngày, tính chung cho cả project. Một lần chạy đánh giá đầy đủ 56 câu dùng hết hạn mức
sinh văn bản của cả ngày, nên chỉ chạy `--retrieval-only` hoặc `--limit` trên project dùng cho sản phẩm.

**Kết quả trên bộ 56 câu nghiệp vụ** (chỉ truy xuất, 10/10/2026):

| Cấu hình | Đáp án trong ngữ cảnh | MRR ngữ cảnh |
|---|---|---|
| Trước đợt 3: 5 đoạn rời, ngưỡng 0,65 | 0,962 | 0,74 |
| Mở rộng trọn Điều, 6 nguồn (mặc định) | **1,000** | 0,833 |
| + khớp từ khóa, trọng số 0,5 (`RETRIEVAL_HYBRID=true`) | 0,981 | **0,873** |

Câu ngoài phạm vi có điểm cao nhất 0,82–0,85, câu có đáp án từ 0,85 trở lên (cơ sở chọn ngưỡng 0,78).

### E. Tra cứu dữ liệu thật theo vai trò (`POST /chat/agent`, `/chat/agent/continue`)

Sinh viên hỏi dữ liệu của chính mình (công nợ, phòng, điện nước, yêu cầu...), quản lý hỏi số liệu
(doanh thu, lấp đầy, sự cố...). AI service **không** đọc dữ liệu nghiệp vụ: Spring Boot gửi danh
sách công cụ đã lọc theo vai trò + quyền của người hỏi, Gemini chỉ đề nghị gọi công cụ, Spring Boot
kiểm tra lại quyền, tự thực thi trong phiên đăng nhập của người hỏi rồi gửi kết quả về.

```text
Câu hỏi → phân loại DATA / REGULATION / GENERAL
  REGULATION, GENERAL → luồng RAG ở trên (giữ nguyên)
  DATA → Gemini + khai báo công cụ → tool_calls (lưu lượt chờ vào chat_agent_turns, TTL 10 phút)
       → Spring Boot thực thi, gửi kết quả → Gemini viết câu trả lời (tối đa 3 vòng, 6 lượt gọi)
       → không có kết quả dữ liệu hợp lệ nào ⇒ trả câu từ chối chuẩn do Spring Boot gửi
```

Mỗi câu hỏi dữ liệu tốn 2–3 lượt gọi Gemini (phân loại, chọn công cụ, trả lời). Cấu hình:
`AGENT_MAX_ROUNDS`, `AGENT_MAX_TOOL_CALLS`, `AGENT_TURN_TTL_SECONDS`, `AGENT_RESULT_MAX_CHARS`,
`AGENT_THINKING_BUDGET`.

---

## Phần 2: Phát hiện bất thường điện nước

> Giải thích đầy đủ (dữ liệu, cách train, chỉ số, cổng chất lượng):
> **[KE_HOACH_TRAIN_MODEL_TOAN_BO_DU_LIEU.md](KE_HOACH_TRAIN_MODEL_TOAN_BO_DU_LIEU.md)**

### A. Khi chạy

Mỗi giờ IoT gửi số đo của phòng + 168 giờ lịch sử + số người ở → AI dựng 19 đặc trưng điện / 18 đặc
trưng nước → 2 Isolation Forest chấm điểm → đổi sang rủi ro 0–1 → luật nghiệp vụ nâng điểm khi có
dấu hiệu rõ (sụt áp, nước chảy lúc 1–5h sáng, vượt mức cao nhất từng thấy...) → **≥ 0,70 là bất
thường**, kèm lý do bằng tiếng Việt.

Model chỉ học **"thế nào là bình thường"**, nên không cần dữ liệu sự cố có nhãn để train.

### B. Train model

Model được train trên **toàn bộ giờ bình thường** của 3 nguồn: dữ liệu AI tự sinh, simulator của IoT
trong MongoDB và thiết bị thật. Giờ có sự cố bị loại. MongoDB chỉ được đọc.

```powershell
# Thử nhanh (~12 phút), không thay model
.\.venv\Scripts\python.exe scripts/train_best_model.py --quick --dry-run

# Chạy thật (~1 giờ): dò 72 cấu hình → train 100% dữ liệu → đánh giá độc lập
#   → chỉ thay model trong app/modules/anomaly/models khi đạt cổng chất lượng
.\.venv\Scripts\python.exe scripts/train_best_model.py

# Chấm lại model đang đóng sẵn (không train)
.\.venv\Scripts\python.exe scripts/iot/evaluate.py
```

Tùy chọn: `--no-mongo` (chỉ dùng dữ liệu sinh), `--version <tên>`. Mỗi lần chạy lưu **hồ sơ JSON**
vào `app/modules/anomaly/models/history/<id>.json` (dữ liệu, cấu hình, mọi chỉ số, so sánh với model
cũ). Hồ sơ được xem trên trang **Model AI** của web (*Lịch sử các lượt train* → Xem chi tiết); AI
service chỉ trả dữ liệu, mọi giao diện nằm ở FE.

Sau khi model mới được đóng gói, cần **build lại image AI** để deploy.

### C. Train lại từ giao diện

Trang **Model AI** trên web có nút **Train lại** (cần đặt `ANOMALY_MODEL_STORE_DIR`). AI chạy job
nền theo các bước: đọc dữ liệu (MongoDB lỗi thì dừng, giữ model cũ) → train ứng viên → so với model
đang chạy → qua cổng chất lượng → train 100% dữ liệu → áp dụng ngay. Mọi lượt train đều được lưu
lịch sử. Các kết luận "Báo nhầm" / "Sự cố thật" của nhân viên khi đóng sự cố được dùng làm dữ liệu
cho lần train sau.

### D. Tập test và cách đo độ tin cậy

Chưa có sự cố thật được gán nhãn, nên **sự cố để test là sự cố mô phỏng** (9 loại × 24 sự kiện, gắn
nhãn từng giờ). Giờ **bình thường** để đo báo nhầm lấy từ phần dữ liệu **không đưa vào train**.

| Tập test | Dùng khi | Nội dung |
|---|---|---|
| Giờ bình thường giữ riêng | Chọn cấu hình, nút Train lại | 20% cuối (theo thời gian) của mỗi chuỗi giờ + 9 phòng tòa C không bao giờ train |
| Kịch bản sự cố seed A = 7 | Chọn cấu hình, nút Train lại | 216 phòng giả × 21 ngày (14 ngày bình thường rồi mới có sự cố) |
| Phòng mới độc lập | Đánh giá cuối (một lần) | 18 phòng tòa N, thời gian sau dữ liệu train |
| Kịch bản sự cố seed B = 2026 | Đánh giá cuối (một lần) | Như seed A nhưng khác phòng, giờ, mức độ |

**File dữ liệu test:** các tập sinh từ seed cố định (luôn giống hệt nhau) và được xuất sẵn, đi kèm repo
và image. Chạy lại khi đổi hồ sơ tiêu thụ, kịch bản hoặc seed:

```powershell
.\.venv\Scripts\python.exe scripts/iot/export_test_data.py        # thêm --with-mongo để gộp giờ MongoDB
```

| File | Nội dung |
|---|---|
| `app/modules/anomaly/test_sets/normal_test_split.jsonl.gz` | Giờ bình thường giữ riêng (16.938 giờ phần mô phỏng) |
| `app/modules/anomaly/test_sets/scenarios_seedA_7.jsonl.gz` | Kịch bản seed A (108.864 giờ, 5.688 giờ sự cố) |
| `app/modules/anomaly/test_sets/independent_normal.jsonl.gz` | 18 phòng mới (`evaluated=true` là giờ được chấm) |
| `app/modules/anomaly/test_sets/scenarios_seedB_2026.jsonl.gz` | Kịch bản seed B |
| `app/modules/anomaly/test_sets/manifest.json` | Số giờ, số sự kiện theo loại, danh sách phòng, sha256 |

**Cách test:** mỗi giờ được chấm giống hệt khi chạy thật (số đo + 168 giờ lịch sử + số người). Sau
đó đo **precision** (theo đợt cảnh báo), **recall** (theo sự kiện), **F1**, **báo nhầm/phòng/ngày**,
**độ trễ phát hiện** và **PR-AUC**, rồi so với cổng chất lượng và với model đang chạy.

**Xem trên giao diện:** trang **Model AI** có mục *Dữ liệu test* (xem / tải từng tập), nút **Mở tập
test** (chọn phòng → biểu đồ và bảng từng giờ với điểm do model đang chạy chấm), mục *Model hoạt
động thế nào* và chi tiết từng lượt train (dữ liệu, cổng chất lượng, top cấu hình, báo nhầm theo
nhóm).

**Kết quả test nằm ở:** `app/modules/anomaly/models/history/<id>.json` (hồ sơ từng lượt train, xem
trên trang Model AI), `data/iot/evaluation_report.json` (kết quả của `scripts/iot/evaluate.py`).

Chi tiết (cách tạo từng loại sự cố, ví dụ tính chỉ số, giới hạn của con số):
[KE_HOACH_TRAIN_MODEL_TOAN_BO_DU_LIEU.md, mục 5 và 5b](KE_HOACH_TRAIN_MODEL_TOAN_BO_DU_LIEU.md).

### E. Lưu ý khi đổi thư viện

Model được lưu bằng đúng phiên bản `scikit-learn`/`numpy` trong `requirements.txt` (ghi trong
`model_manifest.json` → `library_versions`). Đổi phiên bản thì phải train lại và commit model mới.

---

## API

Tiền tố: `/api/sdms/v1`. Khi `SERVICE_AUTH_ENABLED=true`, mọi request phải có token nội bộ.

| Method | Endpoint | Chức năng |
|---|---|---|
| `POST` | `/chat` | Hỏi nội quy (RAG) |
| `POST` | `/interactions/{id}/feedback` | Đánh giá câu trả lời 1–5 sao |
| `POST` | `/documents` | Upload và index tài liệu |
| `POST` | `/documents/searchRequest` | Danh sách tài liệu / phiên bản |
| `PATCH` | `/documents/{id}/availability` | Bật/tắt tài liệu khi truy xuất |
| `DELETE` | `/documents/{id}` | Xóa tài liệu và vector |
| `POST` | `/anomaly/predict` | Chấm điểm rủi ro một giờ telemetry |
| `POST` | `/anomaly/models/status` | Model đang chạy, các phiên bản, job gần nhất |
| `POST` | `/anomaly/models/evaluation` | Báo cáo độ tin cậy của model đang chạy |
| `POST` | `/anomaly/models/retrain` | Bắt đầu train lại (chạy nền) |
| `POST` | `/anomaly/models/jobs` | Lịch sử train (bản rút gọn) |
| `POST` | `/anomaly/models/jobs/details` | Hồ sơ đầy đủ của một lượt train |
| `POST` | `/anomaly/models/methodology` | Cách model chấm điểm, train, test, cổng chất lượng |
| `POST` | `/anomaly/models/test-sets` | Các tập test: tóm tắt + danh sách phòng |
| `POST` | `/anomaly/models/test-sets/series` | Từng giờ của một phòng trong tập test, kèm điểm model chấm |
| `POST` | `/anomaly/models/test-sets/download` | Tải file tập test (`.jsonl.gz`) |
| `POST` | `/health/live`, `/health/ready` | Kiểm tra service |

Lỗi luôn trả về thông báo tiếng Việt, kèm `code` cố định để Spring Boot xử lý:

```json
{
  "code": "request_validation_error",
  "message": "Dữ liệu yêu cầu không hợp lệ.",
  "details": [{ "field": "body.question", "message": "Chuỗi phải có ít nhất 2 ký tự." }],
  "request_id": "..."
}
```

---

## Cấu trúc thư mục

```text
app/
  core/                 cấu hình, log, xác thực service, lỗi
  api/v1/               ghép router, health
  modules/rag/          Phần 1 – RAG (kiến trúc sạch)
    domain/             thực thể, cổng (port), cắt đoạn văn bản
    application/        use case: nạp tài liệu, hỏi đáp
    infrastructure/     Gemini, MongoDB, đọc PDF/DOCX, prompt
    api/                router + schema
  modules/anomaly/      Phần 2 – phát hiện bất thường
    service.py          chấm điểm khi chạy (model + luật + lý do)
    feature_builder.py  dựng đặc trưng
    training/           sinh dữ liệu, đọc MongoDB, train, đo chỉ số, cổng chất lượng, job train lại
    models/             model đóng sẵn + manifest + lịch sử train
    test_sets/          tập test đóng sẵn (xem được trên trang Model AI)
scripts/                tạo index, re-embed, đánh giá RAG, train model (xem scripts/README.md)
tests/                  unit + integration (pytest)
artifacts/              bản sao lưu model cũ khi thay model (models_backup/)
deploy/                 Dockerfile, docker-compose
```

---

## Kiểm thử tự động (pytest)

Kiểm thử tự động **không cần** MongoDB hay Gemini thật: RAG dùng bộ giả lập trong `tests/fakes.py`,
còn phần bất thường dùng dữ liệu sinh và model đóng sẵn.

| File | Kiểm tra gì |
|---|---|
| `tests/unit/modules/rag/test_ask_question.py` | Chỉ trả trích dẫn thật sự được nhắc, bỏ đoạn trùng, không gọi LLM khi không có ngữ cảnh, câu ngoài phạm vi, câu nối tiếp được viết lại, trả lời không trích nguồn thì `grounded=false` |
| `tests/unit/modules/rag/test_ingest_document.py` | Nạp tài liệu, embed kèm tiêu đề nhưng lưu đoạn gốc |
| `tests/unit/modules/rag/test_text_chunker.py` | Cắt đoạn đúng kích thước, không trộn điều khoản, giữ ngữ cảnh Chương/Điều |
| `tests/unit/modules/rag/test_parser_registry.py` | Đọc file text, từ chối định dạng lạ |
| `tests/unit/modules/rag/test_gemini_provider.py` | Gọi Gemini đúng loại embedding, số chiều, prompt, ngôn ngữ |
| `tests/unit/modules/test_anomaly_detection.py` | Nạp model, đặc trưng, giờ bình thường không bị báo, bắt quá tải / rò nước đêm / công tơ đứng / phòng trống có người |
| `tests/unit/modules/test_consumption_profile.py` | Hồ sơ tiêu thụ khớp bảng chung với IoT, dữ liệu bình thường không kích hoạt luật |
| `tests/unit/modules/test_anomaly_training_data.py` | Loader MongoDB: lọc nguồn, loại giờ quanh sự cố, phản hồi nhân viên; cách tính precision/recall/độ trễ |
| `tests/unit/modules/test_anomaly_evaluation_sets.py` | Xuất/đọc tập test, chấm từng phòng, mô tả phương pháp, API tập test |
| `tests/unit/modules/test_anomaly_retraining.py` | Cổng chất lượng, job Train lại (áp dụng / từ chối / MongoDB lỗi → FAILED), API lịch sử train |
| `tests/integration/api/test_health.py` | Health, lỗi trả tiếng Việt, API không mở phương thức GET |

```powershell
pytest                                   # chạy toàn bộ (~1–2 phút)
pytest tests/unit/modules/rag            # chỉ RAG
pytest --cov=app --cov-report=term-missing
ruff check app tests scripts
ruff format --check app tests scripts
mypy app
```

## Docker

```powershell
docker compose -f deploy/compose/docker-compose.ai.yml up --build
```

Compose đọc secret từ `.env`. Ở production, nên đưa secret qua secret manager thay vì để file `.env`
trên server.

**Khi chuyển từ OpenAI sang Gemini trên server:** cập nhật `.env` (`GEMINI_API_KEY`), deploy image
mới, chạy `create_vector_index`, chạy `reembed_existing_chunks`, rồi kiểm tra `/health/ready` và thử
chat. Nếu chỉ tạo lại container mà không tạo index và vector mới thì sẽ không tìm được tài liệu cũ.

## Gặp lỗi thường gặp

| Hiện tượng | Nguyên nhân thường gặp |
|---|---|
| `/health/ready` báo MongoDB lỗi | Sai URI/password, IP chưa được cho phép trong Network Access |
| Chat luôn trả "Chưa tìm thấy thông tin..." | Chưa tạo vector index, chưa re-embed, hoặc tài liệu đang bị tắt |
| Gemini lỗi ở lần hỏi đầu tiên | Key sai hoặc hết quota (readiness không gọi model để tiết kiệm token) |
| `/anomaly/predict` trả `isFallback=true` | File model thiếu/hỏng, sai checksum hoặc không khớp bộ đặc trưng (xem log khi khởi động) |
| Nút Train lại báo 503 | Chưa đặt `ANOMALY_MODEL_STORE_DIR` |
| Train lại `FAILED` "Không đọc được telemetry" | AI không kết nối được MongoDB của IoT; model cũ được giữ nguyên |
