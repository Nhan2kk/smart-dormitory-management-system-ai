# Scripts

Mọi script đều đọc cấu hình từ `.env` và an toàn khi chạy lại nhiều lần. Chạy từ thư mục gốc của AI
service bằng `.\.venv\Scripts\python.exe`.

## RAG

| Script | Làm gì |
|---|---|
| `create_vector_index.py` | Tạo Atlas Vector Search index và chờ index sẵn sàng. Chạy một lần sau khi tạo database user; chạy lại để kiểm tra index |
| `reembed_existing_chunks.py` | Tạo vector Gemini cho các đoạn tài liệu đã có, giữ nguyên vector OpenAI cũ. Chạy sau khi tạo index; bị ngắt thì chạy tiếp từ chỗ còn thiếu |
| `evaluate_rag.py` | Đo Hit@k, MRR và độ bám tài liệu trên bộ câu hỏi JSONL: `python scripts/evaluate_rag.py tests/evaluation/datasets/rag_eval_vi.jsonl`. File mẫu định dạng: `rag_eval_vi.example.jsonl` (bộ câu hỏi thật chưa có). Cần MongoDB và Gemini; kết quả ghi `tests/evaluation/rag_eval_report.json` |

## Model phát hiện bất thường

Logic nằm trong `app/modules/anomaly/training/` để dùng chung với nút "Train lại" trên giao diện.
Giải thích đầy đủ: [KE_HOACH_TRAIN_MODEL_TOAN_BO_DU_LIEU.md](../KE_HOACH_TRAIN_MODEL_TOAN_BO_DU_LIEU.md).

| Script | Làm gì |
|---|---|
| `train_best_model.py` | **Pipeline train chính thức.** Gom dữ liệu (sinh + MongoDB, chỉ đọc) → dò 72 cấu hình (chia 70/10/20 theo thời gian) → top 5 × 5 seed → train cấu hình thắng trên 100% dữ liệu → đánh giá độc lập (phòng mới + kịch bản seed B) và so với model đang chạy → chỉ thay model đóng sẵn khi đạt cổng chất lượng |
| `iot/train.py` | Lối tắt gọi `train_best_model.py` (cùng tham số) |
| `iot/evaluate.py` | Chấm lại model đóng sẵn trên bộ đánh giá độc lập, ghi `data/iot/evaluation_report.json`. Không train |
| `iot/export_test_data.py` | Xuất 4 tập test (giờ bình thường giữ riêng, phòng mới, kịch bản seed A/B) ra `app/modules/anomaly/test_sets/` (đi kèm image, trang Model AI đọc) kèm `manifest.json`. `--with-mongo` để gộp giờ MongoDB. Mất ~2–3 phút |
| `iot/synthetic_generator.py` | Ghi dữ liệu sinh ra `data/iot/*.json.gz` để xem/phân tích (train không cần file này) |
| `iot/export_telemetry.py` | Xuất (chỉ đọc) các giờ bình thường từ MongoDB ra `data/iot/telemetry_normal.json` để kiểm tra dữ liệu |

```bash
python scripts/train_best_model.py --quick --dry-run   # ~12 phút, thử, không thay model
python scripts/train_best_model.py                      # ~1 giờ, thay model nếu đạt cổng
```

Tùy chọn của `train_best_model.py`: `--quick` (4 cấu hình, 2 seed), `--dry-run` (không thay model),
`--no-mongo` (chỉ dùng dữ liệu sinh), `--version <tên>`.

Mỗi lần chạy lưu hồ sơ JSON vào `app/modules/anomaly/models/history/<id>.json`, xem trên trang
**Model AI** của web (script không sinh giao diện). Khi thay model, bản cũ được sao lưu trong
`artifacts/models_backup/`.

Train lại từ giao diện (`POST /anomaly/models/retrain`) cần `ANOMALY_MODEL_STORE_DIR` (thư mục ghi
được, trên server là Docker volume). Các phiên bản train lại được lưu ở đó, và phiên bản đang áp dụng
được nạp khi khởi động, ưu tiên hơn model đóng sẵn. Lịch sử mọi lượt train (giao diện hoặc script):
`POST /anomaly/models/jobs`, chi tiết: `POST /anomaly/models/jobs/details`.
