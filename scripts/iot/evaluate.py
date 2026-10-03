"""Đánh giá model đóng sẵn trên dữ liệu trong ``data/iot`` và in bảng kết quả.

Logic đánh giá nằm trong ``app.modules.anomaly.training.evaluation`` (dùng chung với cổng chất lượng
của chức năng train lại). Mọi số liệu là trên dữ liệu mô phỏng; kết quả ghi vào
``data/iot/evaluation_report.json``.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.anomaly.service import AnomalyDetectionService  # noqa: E402
from app.modules.anomaly.training.dataset import load_records  # noqa: E402
from app.modules.anomaly.training.evaluation import evaluate_models  # noqa: E402
from app.modules.anomaly.training.trainer import MANIFEST_FILE  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "iot"
MODELS_DIR = PROJECT_ROOT / "app" / "modules" / "anomaly" / "models"
REPORT_FILE = DATA_DIR / "evaluation_report.json"


def print_table(title: str, table: dict) -> None:
    print(f"\n=== {title} ===")
    for key, values in table.items():
        print(f"{key:<26} " + "  ".join(f"{name}={value}" for name, value in values.items()))


def evaluate() -> dict:
    service = AnomalyDetectionService(models_dir=MODELS_DIR)
    if not service.models_verified:
        raise RuntimeError("No verified model with the current feature schema; run train.py first")
    manifest = json.loads((MODELS_DIR / MANIFEST_FILE).read_text(encoding="utf-8"))
    report = evaluate_models(
        service,
        load_records(DATA_DIR / "synthetic_normal.json.gz"),
        load_records(DATA_DIR / "synthetic_anomalies.json.gz"),
        manifest["dataset"]["splits"],
    )
    report["profile_version"] = manifest.get("profile_version")
    REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Model {report['model_version']} (profile {report['profile_version']})"
        " - SIMULATED data only"
    )
    print_table(
        "False alerts per room-day on normal test data (group|occupants)",
        report["normal_test_false_alerts"],
    )
    print_table("Scenario detection", report["scenarios"])
    print(
        f"\nFalse alerts per room-day on normal hours of scenario rooms: "
        f"{report['scenario_rooms_false_alerts_per_room_day']}"
    )
    print(f"Report written to {REPORT_FILE}")
    return report


if __name__ == "__main__":
    evaluate()
