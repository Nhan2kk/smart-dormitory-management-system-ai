"""Train model đóng sẵn trong image (``app/modules/anomaly/models``) từ dữ liệu trong ``data/iot``.

- Nguồn: ``synthetic_normal.json.gz`` (chạy ``synthetic_generator.py`` trước) và
  ``real_normal.json`` nếu là bản export REAL hợp lệ; bản export không hợp lệ bị bỏ qua cả file.
- Logic train nằm trong ``app.modules.anomaly.training.trainer``, dùng chung với nút "Train lại"
  trên giao diện (bản train lại qua giao diện được lưu vào kho model, không ghi đè thư mục này).
"""

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.anomaly.training.dataset import load_records  # noqa: E402
from app.modules.anomaly.training.provenance import verified_source  # noqa: E402
from app.modules.anomaly.training.trainer import train_models  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "iot"
MODELS_DIR = PROJECT_ROOT / "app" / "modules" / "anomaly" / "models"
MODEL_VERSION = "v2.0.0-iforest"


def load_verified_samples() -> list[dict]:
    samples = []
    for name in ("synthetic_normal.json.gz", "real_normal.json"):
        records = load_records(DATA_DIR / name)
        if not records:
            continue
        try:
            for record in records:
                record["dataSource"] = verified_source(record, name)
        except ValueError as exc:
            print(f"WARNING: {exc}; ignoring {name}")
            continue
        samples.extend(records)
        print(f"Loaded {len(records)} records from {name}")
    return samples


def train() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    samples = load_verified_samples()
    if not samples:
        raise SystemExit("No training data found! Run scripts/iot/synthetic_generator.py first.")
    train_models(samples, MODELS_DIR, MODEL_VERSION)
    print(f"Saved models and manifest {MODEL_VERSION} to {MODELS_DIR}")


if __name__ == "__main__":
    train()
