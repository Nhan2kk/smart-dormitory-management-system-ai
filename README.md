# Smart Dormitory AI Service

Microservice RAG hỏi đáp nội quy cho hệ thống quản lý ký túc xá. Service dùng MongoDB
Atlas Vector Search để truy xuất tri thức và Gemini API để tạo embedding cũng như sinh
câu trả lời có dẫn nguồn.

## Chức năng hiện có

- Upload và đọc PDF, DOCX, TXT, Markdown.
- Kiểm tra định dạng, giới hạn kích thước và phát hiện tài liệu trùng bằng SHA-256.
- Chia đoạn, tạo embedding và lưu vào MongoDB Atlas.
- Quản lý phiên bản và trạng thái tài liệu.
- Hỏi đáp RAG tiếng Việt, có citations và ngưỡng relevance.
- Từ chối trả lời khi không có ngữ cảnh đủ liên quan.
- Lưu lịch sử tương tác và feedback 1–5 sao.
- Liveness/readiness, request ID và structured JSON logging.
- Service token tùy chọn khi tích hợp với Spring Boot.

## Kiến trúc

```text
React -> Spring Boot -> FastAPI AI Service
                            |-- MongoDB Atlas Vector Search
                            `-- Gemini API
                                |-- gemini-2.5-flash
                                `-- gemini-embedding-001
```

Spring Boot sở hữu tài khoản, phân quyền và dữ liệu nghiệp vụ. AI service chỉ sở hữu tài
liệu, vector index và lịch sử tương tác AI. Xem [tài liệu kiến trúc](docs/architecture.md).

## 1. Cấu hình MongoDB Atlas

1. Tạo database user và cho phép IP máy phát triển trong Network Access.
2. Không dùng collection `Products`; service tự tạo database `smart_dormitory_ai`.
3. Dán URI đã URL-encode password vào `MONGODB_URI` trong `.env`.
4. Tạo Vector Search index sau khi cấu hình `.env`:

```powershell
.\.venv\Scripts\python.exe scripts\create_vector_index.py
```

Index Gemini mặc định có 1536 chiều và dùng trường `gemini_embedding`, tách biệt với
index/vector OpenAI trước đây. Không xóa index hay vector cũ. Sau khi tạo index, chạy
script tái tạo embedding cho tài liệu đã có:

```powershell
.\.venv\Scripts\python.exe scripts\reembed_existing_chunks.py
```

Script có thể chạy lại nếu bị gián đoạn. Nếu đổi `EMBEDDING_DIMENSIONS` hoặc model
embedding về sau, cần một index và bộ vector mới tương ứng; không trộn các model.

## 2. Tạo Gemini API key

Tạo API key trong Google AI Studio. Chỉ dán key vào `.env`; không dán vào
`.env.example`, mã nguồn, ảnh chụp màn hình hay commit Git. Nên đặt giới hạn ngân sách
và theo dõi usage của project.

## 3. Cấu hình môi trường

Sao chép `.env.example` thành `.env`, sau đó điền:

```env
MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>/
GEMINI_API_KEY=<gemini-api-key>
GEMINI_LLM_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
MONGODB_GEMINI_VECTOR_INDEX=rag_gemini_vector_index
EMBEDDING_DIMENSIONS=1536
```

`GEMINI_API_KEY` là key gọi model và có thể tính phí theo usage. `INTERNAL_SERVICE_TOKEN` là
secret riêng để Spring Boot xác thực với AI service; hai giá trị này không thay thế nhau.

Khi chạy local trực tiếp, có thể giữ:

```env
SERVICE_AUTH_ENABLED=false
```

Khi Spring Boot gọi service trong staging/production:

```env
SERVICE_AUTH_ENABLED=true
INTERNAL_SERVICE_TOKEN=<chuỗi-bí-mật-dài-tự-tạo>
```

## 4. Cài dependency và chạy

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

Các địa chỉ chính:

- Swagger UI: `http://localhost:8000/docs`
- Liveness: `POST http://localhost:8000/api/sdms/v1/health/live`
- Readiness: `POST http://localhost:8000/api/sdms/v1/health/ready`

Readiness chỉ xác nhận Gemini client đã được cấu hình, không gọi model để tránh tốn token.
Key sai hoặc hết quota sẽ được phát hiện ở lần ingest/hỏi đáp đầu tiên.

## API

| Method | Endpoint | Chức năng |
|---|---|---|
| `POST` | `/api/sdms/v1/documents` | Upload và index tài liệu |
| `POST` | `/api/sdms/v1/documents/searchRequest` | Tìm danh sách phiên bản tài liệu |
| `DELETE` | `/api/sdms/v1/documents/{id}` | Xóa tài liệu và vector |
| `POST` | `/api/sdms/v1/chat` | Hỏi nội quy bằng RAG |
| `POST` | `/api/sdms/v1/interactions/{id}/feedback` | Đánh giá câu trả lời |
| `POST` | `/api/sdms/v1/health/live` | Kiểm tra process |
| `POST` | `/api/sdms/v1/health/ready` | Kiểm tra MongoDB và cấu hình Gemini |

Mọi thông báo lỗi và cảnh báo do ứng dụng trả về đều sử dụng tiếng Việt. Thuộc tính
`code` vẫn dùng định danh kỹ thuật ổn định để Spring Boot xử lý theo chương trình. Ví dụ:

```json
{
  "code": "request_validation_error",
  "message": "Dữ liệu yêu cầu không hợp lệ.",
  "details": [
    {
      "field": "body.question",
      "message": "Chuỗi phải có ít nhất 2 ký tự."
    }
  ],
  "request_id": "..."
}
```

Ví dụ hỏi đáp:

```json
{
  "question": "Sinh viên phải về ký túc xá trước mấy giờ?",
  "user_id": "student-001"
}
```

## Kiểm tra chất lượng

```powershell
ruff check app tests scripts
ruff format --check app tests scripts
mypy app
pytest --cov=app --cov-report=term-missing
```

## Docker

```powershell
docker compose -f deploy/compose/docker-compose.ai.yml up --build
```

Compose đọc `MONGODB_URI` và `GEMINI_API_KEY` từ `.env`. Ở production, nên inject chúng
từ secret manager thay vì lưu file `.env` trên server.

Khi đổi từ OpenAI sang Gemini trên server: cập nhật `.env` của AI service với
`GEMINI_API_KEY`, cài/deploy image AI mới, chạy `scripts/create_vector_index.py`,
chạy `scripts/reembed_existing_chunks.py`, rồi kiểm tra `/health/ready` và chat.
Chỉ recreate container mà không tạo index và tái tạo vector sẽ không truy xuất được
tài liệu cũ.

## Phạm vi tương lai

Điện nước, cảnh báo bất thường và NL2SQL phải được triển khai thành module riêng, lấy dữ
liệu đã phân quyền thông qua Spring Boot; không đưa logic đó vào module RAG nội quy.
