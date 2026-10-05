"""Xuất các tập TEST của model bất thường ra ``app/modules/anomaly/test_sets/`` (đi kèm image).

Trang Dev → Model AI đọc các file này để xem từng phòng của tập test và tải về. Tập test sinh
từ seed cố định nên chạy lại luôn ra cùng nội dung; chỉ cần chạy lại khi đổi profile, kịch bản
hoặc seed.
Mất khoảng 2–3 phút (sinh kịch bản là phần chậm nhất).

- ``normal_test_split``: giờ bình thường giữ riêng khi chọn cấu hình (20% cuối mỗi chuỗi + tòa C).
  ``--with-mongo`` gộp cả giờ bình thường MongoDB (IOT_SIMULATED, REAL); phần này đổi theo thời
  điểm đọc.
- ``scenarios_seedA_7``: kịch bản sự cố khi chọn cấu hình và khi bấm "Train lại".
- ``independent_normal``: 18 phòng mới tòa N cho đánh giá độc lập (``evaluated=true``: giờ được
  chấm).
- ``scenarios_seedB_2026``: kịch bản sự cố cho đánh giá độc lập.

Mỗi file ``<tên>.jsonl.gz`` có một dòng cho mỗi phòng: ``{"room": ..., "hours": [...]}``; mỗi giờ có
``timestamp``, ``occupantsCount``, ``reading`` (số đo như IoT gửi) và nhãn ``is_anomaly``,
``anomaly_type``, ``event_id``, ``severity``. ``manifest.json``: tóm tắt, danh mục phòng, sha256.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from train_best_model import load_normal  # noqa: E402

from app.modules.anomaly.training.evaluation_sets import (  # noqa: E402
    EVALUATION_SETS_DIR,
    EvaluationSetBuilder,
    EvaluationSetRepository,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-mongo", action="store_true", help="gộp giờ bình thường từ MongoDB (chỉ đọc)"
    )
    parser.add_argument("--out", type=Path, default=EVALUATION_SETS_DIR, help="thư mục ghi")
    args = parser.parse_args()

    normal, _ = load_normal(args.with_mongo)
    manifest = EvaluationSetRepository(args.out).export(EvaluationSetBuilder().build(normal))
    for name, info in manifest["sets"].items():
        print(f"{name}: {info['hours']} giờ, {info['rooms']} phòng, {info['sizeBytes']:,} byte")
    print(f"Đã ghi vào {args.out}")


if __name__ == "__main__":
    main()
