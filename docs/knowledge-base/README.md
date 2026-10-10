# Kho tri thức nghiệp vụ cho Trợ lý AI

Thư mục này chứa tài liệu nghiệp vụ dùng để nạp vào RAG của Trợ lý AI. **Không nạp file README này.**

## Cách nạp

Cách 1, qua web quản lý (khuyên dùng): đăng nhập tài khoản quản trị, vào **Cấu hình hệ thống → Quy định KTX**,
tạo danh mục "Hướng dẫn nghiệp vụ" rồi tải lên từng file `.md` dưới đây, chọn **công khai** (tài liệu ẩn không được
AI dùng). Backend lưu file lên Cloudinary và gọi AI service lập chỉ mục. Kiểm tra trong **Cấu hình Chat AI** rằng nguồn
`regulations` đang bật.

Cách 2, gọi thẳng AI service: `POST /api/sdms/v1/documents` với file `.md` (xem Swagger của AI service).

Khi nội dung thay đổi: xóa tài liệu cũ rồi tải lại bản mới (hệ thống chặn file trùng nội dung theo SHA-256).

## Quy ước viết (bắt buộc giữ khi sửa)

- Bộ cắt đoạn (`app/modules/rag/domain/services/text_chunker.py`) chỉ nhận tiêu đề dạng dòng bắt đầu bằng
  `Chương I.` và `Điều 1.`. **Không** thêm `#` trước các dòng này, nếu không đoạn văn sẽ mất ngữ cảnh.
- Mỗi đoạn văn hoặc mỗi gạch đầu dòng được tìm kiếm riêng lẻ (khoảng 350 ký tự). Viết sao cho đoạn đó tự hiểu
  được: nhắc lại chủ thể ("Khi trả phòng, sinh viên…"), không viết "Sau đó…", "Như trên…".
- Không dùng bảng, sơ đồ hay khối code: khi cắt đoạn sẽ vỡ nghĩa.
- Viết theo góc nhìn người dùng (bấm gì, ở màn hình nào), không theo góc nhìn API.
- Số liệu (24 giờ, 3 ngày, 7 ngày...) là giá trị mặc định đang cấu hình ở backend. Đổi cấu hình thì sửa tài liệu.

## Danh sách tài liệu

| File | Nội dung |
|---|---|
| `01-tong-quan-he-thong.md` | Các vai trò, ứng dụng web/mobile, các màn hình chính |
| `02-tai-khoan-dang-nhap.md` | Tài khoản, đăng nhập, đổi và quên mật khẩu, phân quyền |
| `03-dang-ky-ktx.md` | Đợt đăng ký, chọn giường, giữ chỗ, thanh toán, hủy, hết hạn |
| `04-nhan-phong.md` | Biên bản nhận phòng, kiểm tra tài sản, ký xác nhận |
| `05-chuyen-phong.md` | Điều kiện, kiểm tra tài sản, chênh lệch tiền, tất toán |
| `06-tra-phong.md` | Kiểm tra phòng, hoàn tiền thuê, cấn trừ công nợ, giải phóng giường |
| `07-ho-tro-bao-tri.md` | Báo sự cố, tiếp nhận, sửa chữa, xác nhận, chi phí |
| `08-hoa-don-cong-no.md` | Hóa đơn, thanh toán, công nợ, chặn đăng ký lại |
| `09-dien-nuoc-iot.md` | Theo dõi điện nước, giá điện nước, cảnh báo bất thường IoT và AI |
| `10-thong-bao.md` | Hộp thông báo, thông báo của BQL, thông báo tự động |
| `11-tro-ly-ai.md` | Trợ lý AI làm được gì và không làm được gì |
| `12-hoi-dap-thuong-gap.md` | Câu hỏi thường gặp dạng hỏi đáp |

## Đo chất lượng sau khi nạp

Bộ 56 câu hỏi đánh giá nằm ở `tests/evaluation/datasets/rag_eval_nghiep_vu_vi.jsonl` (53 câu có đáp án, 3 câu ngoài
phạm vi phải từ chối). Mọi cụm `expected_contains` đã được kiểm tra là có trong đúng một đoạn của bộ tài liệu này.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_rag.py tests/evaluation/datasets/rag_eval_nghiep_vu_vi.jsonl --k 5
```

Câu nào trượt: xem đoạn đúng có được tìm thấy không (Hit@k). Không tìm thấy thì viết lại đoạn đó rõ chủ đề hơn
hoặc tách nhỏ; tìm thấy mà trả lời sai thì đoạn đó đang thiếu ngữ cảnh.

Nguồn đối chiếu khi viết: code backend (`smart-dormitory-management-system-server`, các `*Service.java` và
`enums`), service IoT (`IotRiskRuleEngineService`, `TelemetryRiskEvaluator`), AI service và giao diện web/mobile,
tại thời điểm 10/10/2026.
