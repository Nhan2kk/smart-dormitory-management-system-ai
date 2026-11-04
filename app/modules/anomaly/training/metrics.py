"""Chỉ số độ tin cậy của model bất thường, tính đúng như hệ thống chạy thật (ML + luật).

Định nghĩa (xem KE_HOACH_TRAIN_MODEL_TOAN_BO_DU_LIEU.md mục 2.1):

- Giờ đánh giá: giờ bình thường giữ riêng (``normal_samples`` mà ``keep_normal`` chọn) + toàn bộ
  chuỗi kịch bản. Trong chuỗi kịch bản, ``POST_EVENT_HOURS`` giờ ngay sau sự cố không tính là
  bình thường (cửa sổ 24h vẫn còn chứa sự cố) và không tính là sự cố.
- **Recall** theo sự kiện: sự kiện được bắt khi có ít nhất một giờ cảnh báo trong lúc xảy ra.
- **Precision** theo đợt cảnh báo: các giờ cảnh báo liên tiếp của một chuỗi gộp thành một đợt
  (giống cách IoT gộp cảnh báo lặp thành một sự cố); đợt đúng khi chạm ít nhất một giờ sự cố.
- **F1** = 2PR/(P+R). **Báo nhầm/phòng/ngày** = số giờ cảnh báo trên giờ bình thường / số ngày.
- **PR-AUC** = average precision của điểm rủi ro theo giờ (không phụ thuộc ngưỡng).
- **Độ trễ**: số giờ từ giờ đầu của sự cố tới giờ cảnh báo đầu tiên trong sự cố.

Số liệu trên dữ liệu mô phỏng chỉ cho thấy model khớp với bộ mô phỏng, không phải độ chính xác
trên phòng thật; dữ liệu thật được báo cáo tách riêng.
"""

from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve  # type: ignore

from app.modules.anomaly.schemas import AnomalyPredictRequest
from app.modules.anomaly.service import ANOMALY_THRESHOLD
from app.modules.anomaly.training.chart_data import EvaluationChartData
from app.modules.anomaly.training.dataset import group_by_series, iter_requests, series_key
from app.modules.anomaly.training.evaluation import rule_alert

if TYPE_CHECKING:
    from app.modules.anomaly.service import AnomalyDetectionService

BATCH_SIZE = 4096
POST_EVENT_HOURS = 24
METHODS = ("ml", "combined")
PR_CURVE_POINTS = 40


def score_hours(
    service: "AnomalyDetectionService",
    samples: list[dict[str, Any]],
    keep: Callable[[dict[str, Any]], bool],
) -> list[dict[str, Any]]:
    """Chấm điểm các giờ được ``keep`` chọn; lịch sử vẫn dùng mọi giờ trước đó của chuỗi."""
    rows: list[dict[str, Any]] = []
    pending: list[tuple[dict[str, Any], AnomalyPredictRequest]] = []

    def flush() -> None:
        responses = service.predict_many([request for _, request in pending])
        for (sample, request), response in zip(pending, responses, strict=True):
            rules = rule_alert(request.reading)
            ml_score = float(response.mlRiskScore)
            rows.append(
                {
                    "series": series_key(sample),
                    "room": sample["room_code"],
                    "source": sample.get("source", "SYNTHETIC"),
                    "split": sample.get("split") or "train",
                    "timestamp": sample["timestamp"],
                    "occupants": sample["occupantsCount"],
                    "is_anomaly": bool(sample.get("is_anomaly", False)),
                    "anomaly_type": sample.get("anomaly_type"),
                    "event_id": sample.get("event_id"),
                    "severity": sample.get("severity", "NORMAL"),
                    "ml_score": ml_score,
                    "combined_score": 1.0 if rules else ml_score,
                    "ml": bool(response.isAnomaly),
                    "combined": bool(response.isAnomaly or rules),
                }
            )
        pending.clear()

    for series in group_by_series(samples).values():
        for sample, request in iter_requests(series):
            if keep(sample):
                pending.append((sample, request))
                if len(pending) >= BATCH_SIZE:
                    flush()
    if pending:
        flush()
    return rows


def _hours_between(start: str, end: str) -> float:
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 3600.0


def label_rows(rows: list[dict[str, Any]]) -> None:
    """Gắn ``role``: ``anomaly`` | ``normal`` | ``ignore`` (giờ ngay sau sự cố)."""
    event_end: dict[str, str] = {}
    for row in rows:
        if row["is_anomaly"]:
            event_end[row["series"]] = max(
                event_end.get(row["series"], row["timestamp"]), row["timestamp"]
            )
    for row in rows:
        if row["is_anomaly"]:
            row["role"] = "anomaly"
            continue
        end = event_end.get(row["series"])
        after = end is not None and 0 < _hours_between(end, row["timestamp"]) <= POST_EVENT_HOURS
        row["role"] = "ignore" if after else "normal"


def _episodes(rows: list[dict[str, Any]], method: str) -> list[list[dict[str, Any]]]:
    """Gộp giờ cảnh báo liên tiếp (cách nhau ≤ 1 giờ) của cùng chuỗi thành đợt."""
    by_series: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row[method] and row["role"] != "ignore":
            by_series[row["series"]].append(row)
    episodes: list[list[dict[str, Any]]] = []
    for items in by_series.values():
        items.sort(key=lambda item: item["timestamp"])
        current: list[dict[str, Any]] = []
        for row in items:
            if current and _hours_between(current[-1]["timestamp"], row["timestamp"]) > 1.0:
                episodes.append(current)
                current = []
            current.append(row)
        if current:
            episodes.append(current)
    return episodes


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def method_metrics(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    normal = [row for row in rows if row["role"] == "normal"]
    anomalous = [row for row in rows if row["role"] == "anomaly"]
    events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in anomalous:
        events[row["event_id"]].append(row)

    episodes = _episodes(rows, method)
    true_episodes = sum(any(row["role"] == "anomaly" for row in episode) for episode in episodes)
    precision = true_episodes / len(episodes) if episodes else 1.0
    detected = 0
    delays: list[float] = []
    for items in events.values():
        items.sort(key=lambda item: item["timestamp"])
        hits = [row for row in items if row[method]]
        if hits:
            detected += 1
            delays.append(_hours_between(items[0]["timestamp"], hits[0]["timestamp"]))
    recall = detected / len(events) if events else 0.0

    tp = sum(row[method] for row in anomalous)
    fn = len(anomalous) - tp
    fp = sum(row[method] for row in normal)
    tn = len(normal) - fp
    labels = np.array([1] * len(anomalous) + [0] * len(normal))
    scores = np.array([row[f"{method}_score"] for row in anomalous + normal])
    pr_auc = float(average_precision_score(labels, scores)) if anomalous and normal else 0.0
    room_days = len(normal) / 24.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(_f1(precision, recall), 4),
        "prAuc": round(pr_auc, 4),
        "falseAlertsPerRoomDay": round(fp / room_days, 4) if room_days else 0.0,
        "falseAlertEpisodes": len(episodes) - true_episodes,
        "alertEpisodes": len(episodes),
        "events": len(events),
        "detectedEvents": detected,
        "hourRecall": round(tp / len(anomalous), 4) if anomalous else 0.0,
        "medianDelayHours": round(float(np.median(delays)), 2) if delays else None,
        "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
    }


def pr_curve(rows: list[dict[str, Any]], method: str) -> list[dict[str, float]]:
    """Đường Precision–Recall theo giờ, rút gọn còn ``PR_CURVE_POINTS`` điểm để hiển thị."""
    scored = [row for row in rows if row["role"] in ("anomaly", "normal")]
    labels = np.array([row["role"] == "anomaly" for row in scored], dtype=int)
    if labels.sum() == 0 or labels.sum() == len(labels):
        return []
    scores = np.array([row[f"{method}_score"] for row in scored])
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    indexes = np.unique(np.linspace(0, len(thresholds) - 1, PR_CURVE_POINTS).astype(int))
    return [
        {
            "threshold": round(float(thresholds[i]), 4),
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
        }
        for i in indexes
    ]


def evaluate_detailed(
    service: "AnomalyDetectionService",
    normal_samples: list[dict[str, Any]],
    anomaly_samples: list[dict[str, Any]],
    keep_normal: Callable[[dict[str, Any]], bool],
    bootstrap_iterations: int = 0,
) -> dict[str, Any]:
    """Báo cáo đầy đủ cho một model: chỉ số tổng, theo loại sự cố, mức độ, số người, nguồn.

    ``bootstrap_iterations`` > 0 thì tính thêm khoảng tin cậy 95% (tốn thời gian).
    """
    normal_rows, scenario_rows = score_evaluation_rows(
        service, normal_samples, anomaly_samples, keep_normal
    )
    return build_detailed_report(
        service.model_version, normal_rows, scenario_rows, bootstrap_iterations
    )


def score_evaluation_rows(
    service: "AnomalyDetectionService",
    normal_samples: list[dict[str, Any]],
    anomaly_samples: list[dict[str, Any]],
    keep_normal: Callable[[dict[str, Any]], bool],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Chấm điểm từng giờ và gắn ``role``; dùng lại được cho báo cáo và biểu đồ."""
    normal_rows = score_hours(service, normal_samples, keep_normal)
    scenario_rows = score_hours(service, anomaly_samples, lambda _sample: True)
    for row in normal_rows:
        row["role"] = "normal"
    label_rows(scenario_rows)
    return normal_rows, scenario_rows


def build_detailed_report(
    model_version: str,
    normal_rows: list[dict[str, Any]],
    scenario_rows: list[dict[str, Any]],
    bootstrap_iterations: int = 0,
) -> dict[str, Any]:
    """Tính báo cáo từ các giờ đã chấm điểm (xem ``score_evaluation_rows``)."""
    rows = normal_rows + scenario_rows
    gated = [row for row in rows if row["severity"] != "MILD"]

    def kind_table(method: str) -> dict[str, Any]:
        table = {}
        kinds = sorted({row["anomaly_type"] for row in rows if row["role"] == "anomaly"})
        for kind in kinds:
            event_rows = [
                row
                for row in scenario_rows
                if row["role"] == "anomaly" and row["anomaly_type"] == kind
            ]
            metrics = method_metrics([{**row, "role": "anomaly"} for row in event_rows], method)
            table[kind] = {
                "events": metrics["events"],
                "recall": metrics["recall"],
                "hourRecall": metrics["hourRecall"],
                "medianDelayHours": metrics["medianDelayHours"],
                "severity": event_rows[0]["severity"] if event_rows else "NORMAL",
            }
        return table

    def false_alert_breakdown(method: str, key: str) -> dict[str, float]:
        buckets: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            if row["role"] == "normal":
                buckets[row[key]].append(row)
        return {
            str(group): round(sum(row[method] for row in items) / (len(items) / 24.0), 4)
            for group, items in sorted(buckets.items(), key=lambda pair: str(pair[0]))
            if items
        }

    return {
        "modelVersion": model_version,
        "threshold": ANOMALY_THRESHOLD,
        "note": (
            "Đo trên kịch bản mô phỏng và giờ bình thường giữ riêng; số liệu nguồn REAL "
            "chỉ có báo nhầm vì chưa có sự cố thật được gán nhãn."
        ),
        "evaluatedHours": {
            "normal": sum(row["role"] == "normal" for row in rows),
            "anomalous": sum(row["role"] == "anomaly" for row in rows),
        },
        # Số giờ bình thường đã chấm theo nguồn: cho biết chỉ số của từng nguồn có đủ mẫu không.
        "normalHoursBySource": dict(
            sorted(Counter(row["source"] for row in rows if row["role"] == "normal").items())
        ),
        "overall": {method: method_metrics(gated, method) for method in METHODS},
        "mildSensitivity": {
            method: method_metrics(
                [row for row in rows if row["severity"] == "MILD" or row["role"] == "normal"],
                method,
            )
            for method in METHODS
        },
        "byKind": {method: kind_table(method) for method in METHODS},
        "falseAlertsByOccupancy": {
            method: false_alert_breakdown(method, "occupants") for method in METHODS
        },
        "falseAlertsBySource": {
            method: false_alert_breakdown(method, "source") for method in METHODS
        },
        # ``holdout``: phòng chưa từng đưa vào train (đo khả năng áp dụng cho phòng mới).
        "falseAlertsBySplit": {
            method: false_alert_breakdown(method, "split") for method in METHODS
        },
        "prCurve": {method: pr_curve(gated, method) for method in METHODS},
        "charts": EvaluationChartData(gated, bootstrap_iterations).build(),
    }
