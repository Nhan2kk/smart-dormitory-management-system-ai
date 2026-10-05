"""Lối tắt cũ: chuyển sang pipeline train chính thức ``scripts/train_best_model.py``.

Bản trước của script này train thẳng vào ``app/modules/anomaly/models`` với tên cố định
``v2.0.0-iforest`` và cấu hình mặc định, nên có thể ghi đè model đã chọn và làm lệch với
``evaluation.json``. Nay mọi lần train đi qua cùng một quy trình: dò cấu hình,
train trên toàn bộ dữ liệu, đánh giá độc lập và chỉ thay model khi đạt cổng chất lượng.

Chạy: ``python scripts/iot/train.py [--quick] [--no-mongo] [--dry-run] [--version <tên>]``
(các tham số giống ``train_best_model.py``).
"""

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from train_best_model import main  # noqa: E402


def train(*args: str) -> None:
    """Gọi từ notebook: ``train("--quick", "--dry-run")``."""
    sys.argv = [str(SCRIPTS_DIR / "train_best_model.py"), *args]
    main()


if __name__ == "__main__":
    main()
