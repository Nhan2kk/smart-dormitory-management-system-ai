"""Dữ liệu biểu đồ đánh giá model bất thường (chỉ số liệu; giao diện vẽ ở FE).

Từ các giờ đã chấm điểm (``metrics.score_evaluation_rows``) tính:

- ``rocCurve``: đường ROC theo giờ cho từng phương pháp, kèm ROC-AUC;
- ``scoreHistogram``: phân bố điểm rủi ro ML của giờ bình thường và giờ bất thường;
- ``thresholdSweep``: precision / recall / F1 theo giờ khi đổi ngưỡng điểm ML;
- ``confidence``: khoảng tin cậy 95% của các chỉ số tổng, bootstrap theo phòng (lấy mẫu lại cả
  chuỗi giờ của một phòng vì các giờ cùng phòng không độc lập). Bỏ qua khi số lần bootstrap = 0.
"""

from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve  # type: ignore

from app.modules.anomaly.service import ANOMALY_THRESHOLD

METHODS = ("ml", "combined")
CURVE_POINTS = 60
HISTOGRAM_BINS = 40
SWEEP_THRESHOLDS = np.round(np.linspace(0.05, 0.95, 91), 2)
CONFIDENCE_METRICS = ("precision", "recall", "f1", "prAuc", "rocAuc", "falseAlertsPerRoomDay")


class HourlyLabels:
    """Nhãn (1 = giờ sự cố) và điểm của các giờ được đánh giá (bỏ giờ ``ignore``)."""

    @staticmethod
    def of(rows: list[dict[str, Any]], method: str) -> tuple[np.ndarray, np.ndarray]:
        scored = [row for row in rows if row["role"] in ("anomaly", "normal")]
        labels = np.array([row["role"] == "anomaly" for row in scored], dtype=int)
        scores = np.array([row[f"{method}_score"] for row in scored], dtype=float)
        return labels, scores

    @staticmethod
    def has_both(labels: np.ndarray) -> bool:
        return 0 < int(labels.sum()) < len(labels)


class PointMetrics:
    """Chỉ số tổng của một phương pháp (giống ``method_metrics``) cộng PR-AUC, ROC-AUC theo giờ."""

    @staticmethod
    def compute(rows: list[dict[str, Any]], method: str) -> dict[str, float]:
        from app.modules.anomaly.training.metrics import method_metrics

        metrics = method_metrics(rows, method)
        labels, scores = HourlyLabels.of(rows, method)
        both = HourlyLabels.has_both(labels)
        return {
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "f1": float(metrics["f1"]),
            "prAuc": float(average_precision_score(labels, scores)) if both else 0.0,
            "rocAuc": float(roc_auc_score(labels, scores)) if both else 0.0,
            "falseAlertsPerRoomDay": float(metrics["falseAlertsPerRoomDay"]),
        }


class RoomBootstrap:
    """Lấy mẫu lại theo phòng để ước lượng khoảng tin cậy 95% của các chỉ số tổng."""

    def __init__(self, rows: list[dict[str, Any]], iterations: int, seed: int = 42) -> None:
        self._by_series: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            self._by_series[row["series"]].append(row)
        self._series = sorted(self._by_series)
        self._iterations = iterations
        self._seed = seed

    def intervals(self, method: str) -> dict[str, dict[str, float]]:
        rng = np.random.default_rng(self._seed)
        samples: dict[str, list[float]] = defaultdict(list)
        for _ in range(self._iterations):
            for name, value in PointMetrics.compute(self._resample(rng), method).items():
                samples[name].append(value)
        return {
            name: {
                "low": round(float(np.percentile(values, 2.5)), 4),
                "high": round(float(np.percentile(values, 97.5)), 4),
            }
            for name, values in samples.items()
        }

    def _resample(self, rng: np.random.Generator) -> list[dict[str, Any]]:
        picked = rng.choice(len(self._series), size=len(self._series), replace=True)
        rows: list[dict[str, Any]] = []
        for copy, index in enumerate(picked):
            suffix = f"#{copy}"
            for row in self._by_series[self._series[index]]:
                event = row["event_id"]
                rows.append(
                    {
                        **row,
                        "series": row["series"] + suffix,
                        "event_id": event + suffix if event else event,
                    }
                )
        return rows


class EvaluationChartData:
    """Gom dữ liệu các biểu đồ đánh giá; ``rows`` là các giờ đã bỏ sự cố mức nhẹ (MILD)."""

    def __init__(self, rows: list[dict[str, Any]], bootstrap_iterations: int = 0) -> None:
        self._rows = rows
        self._bootstrap_iterations = bootstrap_iterations

    def build(self) -> dict[str, Any]:
        return {
            "rocCurve": {method: self._roc(method) for method in METHODS},
            "scoreHistogram": self._histogram(),
            "thresholdSweep": self._sweep(),
            "confidence": self._confidence(),
        }

    def _roc(self, method: str) -> dict[str, Any]:
        labels, scores = HourlyLabels.of(self._rows, method)
        if not HourlyLabels.has_both(labels):
            return {"auc": None, "points": []}
        fpr, tpr, _ = roc_curve(labels, scores)
        indexes = np.unique(np.linspace(0, len(fpr) - 1, CURVE_POINTS).astype(int))
        return {
            "auc": round(float(roc_auc_score(labels, scores)), 4),
            "points": [
                {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in indexes
            ],
        }

    def _histogram(self) -> dict[str, Any]:
        labels, scores = HourlyLabels.of(self._rows, "ml")
        edges = np.linspace(0.0, 1.0, HISTOGRAM_BINS + 1)
        normal, _ = np.histogram(scores[labels == 0], bins=edges)
        anomalous, _ = np.histogram(scores[labels == 1], bins=edges)
        return {
            "threshold": ANOMALY_THRESHOLD,
            "bins": [
                {
                    "from": round(float(edges[i]), 3),
                    "to": round(float(edges[i + 1]), 3),
                    "normal": int(normal[i]),
                    "anomalous": int(anomalous[i]),
                }
                for i in range(HISTOGRAM_BINS)
            ],
        }

    def _sweep(self) -> list[dict[str, float]]:
        labels, scores = HourlyLabels.of(self._rows, "ml")
        points = []
        for threshold in SWEEP_THRESHOLDS:
            predicted = scores >= threshold
            tp = int((predicted & (labels == 1)).sum())
            fp = int((predicted & (labels == 0)).sum())
            fn = int((~predicted & (labels == 1)).sum())
            precision = tp / (tp + fp) if tp + fp else 1.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            points.append(
                {
                    "threshold": float(threshold),
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1": round(f1, 4),
                }
            )
        return points

    def _confidence(self) -> dict[str, Any] | None:
        if self._bootstrap_iterations <= 0:
            return None
        bootstrap = RoomBootstrap(self._rows, self._bootstrap_iterations)
        return {
            "iterations": self._bootstrap_iterations,
            "level": 0.95,
            "methods": {
                method: {
                    "point": {
                        key: round(value, 4)
                        for key, value in PointMetrics.compute(self._rows, method).items()
                    },
                    "interval": bootstrap.intervals(method),
                }
                for method in METHODS
            },
        }
