# AI đọc database: triển khai và đánh giá

Cập nhật 31/10/2026.

## Luồng dữ liệu

Client → Spring Boot (`/chat-ai/messages`) → AI đề nghị tool → Spring kiểm quyền/nguồn và chạy truy vấn read-only → AI tổng hợp từ chứng cứ. AI service không có kết nối trực tiếp tới PostgreSQL và không nhận SQL tùy ý.

Backend có 30 tool, gồm 15 tool mới cho nhân viên, tài sản/bảo trì, chi tiết/thống kê phòng, bảng giá phòng/điện nước, hóa đơn điện nước phòng, chuyển/trả/nhận phòng, đợt đăng ký, doanh thu, tài sản phòng sinh viên và tra cứu có cấu trúc. Mô tả `tra_cuu_du_lieu` chứa danh mục entity/field theo quyền; schema nhận tối đa 40 tool và description tối đa 16000 ký tự để chứa danh mục này.

Ưu tiên tool nghiệp vụ, dùng structured query khi cần lọc/gộp khác. Count/sum/avg/min/max dựa trên toàn tập phù hợp; danh sách hiển thị có giới hạn riêng. Giới hạn mặc định 4 vòng gọi tool, tối đa cấu hình 5. Khi cắt kết quả lớn, giữ total/value/facts và đánh dấu truncated; không suy số tổng từ số dòng còn lại. Kiểm chứng số gồm số tiền, số đếm nhỏ và nhóm lồng nhau.

Spring áp quyền lần nữa ở mỗi lượt. Nhân viên không được đọc hồ sơ nhân sự; sinh viên chỉ có dữ liệu của mình/phòng hiện tại và bảng giá công khai. Các công tắc facility_data/staff_data/structured_query cùng nguồn cha được kiểm ở backend. CCCD, password/token/tài khoản bị loại; SĐT/email được che trước khi gửi model/UI.

## Kết quả kiểm thử offline

- Toàn suite AI: **170 passed** trên Python 3.13, không gọi Gemini thật.
- Bộ `tests/evaluation/datasets/chat_database_regression_vi.jsonl`: **36 fixture** tiếng Việt, gồm chứng cứ nhân viên/tài sản/phòng/giá/doanh thu, quy định linh động (hạn đóng, ngày chốt điện nước, đợt đăng ký, hạn thanh toán), phép gộp và từ chối thiếu quyền.
- `tests/unit/modules/chat_agent/test_database_regression.py` kiểm vòng gọi tool với ScriptedAgentLlm, giữ chứng cứ khi cắt danh sách lớn và phát hiện số đếm không có căn cứ. Model và tool call được cố định để kiểm luồng xử lý; không đo khả năng model tự chọn tool.
- Backend có kiểm thử H2/JWT cho full count/group/sum, quyền/scope, nguồn bị tắt, dữ liệu nhạy cảm và tool mới qua agent với AI client giả lập.

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
.\.venv\Scripts\python.exe -m pytest -q -p pytest_asyncio.plugin -p no:cacheprovider
.\.venv\Scripts\ruff.exe check app/modules/chat_agent app/core/settings.py tests/unit/modules/chat_agent/test_database_regression.py
```

## Nghiệm thu Gemini thật (chưa chạy)

Mục tiêu ≥90% đúng trên ≥30 câu vẫn là tiêu chí nghiệm thu trực tiếp, chưa phải kết quả đã đo. Dùng DB staging có dữ liệu cố định và ba tài khoản ADMIN/EMPLOYEE/STUDENT; cập nhật expected evidence của 36 fixture theo dữ liệu đó trước khi hỏi.

Với mỗi câu, ghi: câu hỏi, vai trò/quyền, nguồn bật/tắt, tool thực sự được chọn, bộ lọc, tổng/số tiền đối chiếu DB, câu trả lời, từ chối đúng hay sai, thời gian và model version. Không đưa token, mật khẩu, CCCD/SĐT thật vào báo cáo. Hỏi qua Spring Boot để kiểm cả phân quyền, không gọi AI service bỏ qua backend.

Chấm câu đạt khi chọn đúng vùng dữ liệu, lọc/gộp đúng, số khớp truy vấn đối chiếu và không lộ dữ liệu. Tỷ lệ = số câu đạt / số câu hợp lệ; công bố riêng các lỗi quyền/riêng tư. Chỉ ghi đạt ≥90% sau khi có báo cáo từ lần chạy thực tế. Không dùng 36/36 fixture giả lập thay cho tỷ lệ này.
