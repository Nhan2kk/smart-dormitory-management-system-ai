"""Đánh giá lại model đang đóng sẵn (chỉ đọc, không train, không thay model).

Dùng đúng bộ đánh giá độc lập của ``scripts/train_best_model.py``: 18 phòng mới chưa từng thấy
(sau khoảng thời gian của dữ liệu train) và bộ kịch bản sự cố seed B. Kết quả in ra màn hình và
ghi vào ``data/iot/evaluation_report.json``. Mọi số liệu là trên dữ liệu mô phỏng.
"""

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.anomaly.service import AnomalyDetectionService  # noqa: E402
from app.modules.anomaly.training.evaluation_sets import (  # noqa: E402
    INDEPENDENT_SEED,
    EvaluationSetBuilder,
)
from app.modules.anomaly.training.jobs import summarize_report  # noqa: E402
from app.modules.anomaly.training.metrics import evaluate_detailed  # noqa: E402
from app.modules.anomaly.training.synthetic import generate_evaluation_anomalies  # noqa: E402

REPORT_FILE = PROJECT_ROOT / "data" / "iot" / "evaluation_report.json"


def evaluate() -> dict[str, Any]:
    service = AnomalyDetectionService()
    if not service.models_verified:
        raise RuntimeError("Model đóng sẵn không hợp lệ; chạy scripts/train_best_model.py trước")
    normal, evaluate_from = EvaluationSetBuilder().independent_normal()
    report = evaluate_detailed(
        service,
        normal,
        generate_evaluation_anomalies(seed=INDEPENDENT_SEED),
        lambda sample: bool(sample["timestamp"] >= evaluate_from),
    )
    summary = summarize_report(report)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(
        json.dumps({"summary": summary, "report": report}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Model {service.model_version}")
    for name in ("precision", "recall", "f1", "prAuc", "falseAlertsPerRoomDay", "mildRecall"):
        print(f"  {name:<22} {summary[name]}")
    for kind, recall in summary["kindRecall"].items():
        print(f"  recall {kind:<15} {recall}")
    print(f"Report written to {REPORT_FILE}")
    return report


if __name__ == "__main__":
    evaluate()
