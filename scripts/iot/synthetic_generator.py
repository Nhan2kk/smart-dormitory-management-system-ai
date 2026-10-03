"""Ghi dữ liệu mô phỏng ra ``data/iot/`` để train/đánh giá offline bằng script.

Logic sinh dữ liệu nằm trong ``app.modules.anomaly.training.synthetic`` (dùng chung với chức năng
train lại qua API).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.anomaly.training.dataset import write_records  # noqa: E402
from app.modules.anomaly.training.synthetic import (  # noqa: E402
    generate_anomalies,
    generate_normal,
)

DATA_DIR = PROJECT_ROOT / "data" / "iot"
NORMAL_FILE = DATA_DIR / "synthetic_normal.json.gz"
ANOMALY_FILE = DATA_DIR / "synthetic_anomalies.json.gz"


def generate_all() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    normal = generate_normal()
    write_records(NORMAL_FILE, normal)
    print(
        f"Normal: {len(normal)} hours, {len({s['room_code'] for s in normal})} rooms"
        f" -> {NORMAL_FILE.name}"
    )
    anomalies = generate_anomalies()
    write_records(ANOMALY_FILE, anomalies)
    labelled = sum(1 for s in anomalies if s["is_anomaly"])
    events = len({s["event_id"] for s in anomalies if s["event_id"]})
    print(
        f"Anomaly: {len(anomalies)} hours ({labelled} anomalous hours, {events} events)"
        f" -> {ANOMALY_FILE.name}"
    )


if __name__ == "__main__":
    generate_all()
