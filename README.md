# Smart Dormitory AI Service

Microservice RAG hỏi đáp nội quy cho hệ thống quản lý ký túc xá. Service dùng MongoDB
Atlas Vector Search để truy xuất tri thức, OpenAI Embeddings để tạo vector và OpenAI
Responses API để sinh câu trả lời có dẫn nguồn.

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
                            `-- OpenAI API
                                |-- Responses API
                                `-- text-embedding-3-small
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

Index mặc định có 1536 chiều, khớp với `text-embedding-3-small`. Nếu trước đây đã tạo
index 768 chiều hoặc đổi model/số chiều, phải xóa dữ liệu embedding cũ và tạo lại vector
index trước khi ingest tài liệu.

## 2. Tạo OpenAI API key

Tạo project key trong OpenAI Platform. Chỉ dán key vào `.env`; không dán vào
`.env.example`, mã nguồn, ảnh chụp màn hình hay commit Git. Nên đặt giới hạn ngân sách
và theo dõi usage cho project trên OpenAI Platform.

## 3. Cấu hình môi trường

Sao chép `.env.example` thành `.env`, sau đó điền:

```env
MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>/
OPENAI_API_KEY=<openai-project-key>
OPENAI_LLM_MODEL=gpt-5.6-luna
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSIONS=1536
```

`OPENAI_API_KEY` là key gọi model và có tính phí theo usage. `INTERNAL_SERVICE_TOKEN` là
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

Readiness chỉ xác nhận OpenAI client đã được cấu hình, không gọi model để tránh tốn token.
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
| `POST` | `/api/sdms/v1/health/ready` | Kiểm tra MongoDB và cấu hình OpenAI |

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

Compose đọc `MONGODB_URI` và `OPENAI_API_KEY` từ `.env`. Ở production, nên inject chúng
từ secret manager thay vì lưu file `.env` trên server.

## Phạm vi tương lai

Điện nước, cảnh báo bất thường và NL2SQL phải được triển khai thành module riêng, lấy dữ
liệu đã phân quyền thông qua Spring Boot; không đưa logic đó vào module RAG nội quy.
