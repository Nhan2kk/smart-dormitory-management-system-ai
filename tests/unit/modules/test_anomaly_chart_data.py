from datetime import datetime, timedelta
from typing import Any

from app.modules.anomaly.training.chart_data import (
    HISTOGRAM_BINS,
    SWEEP_THRESHOLDS,
    EvaluationChartData,
)

START = datetime(2026, 1, 1)


def _rows() -> list[dict[str, Any]]:
    """4 phòng x 48 giờ; phòng 0 và 1 có một sự cố 3 giờ, điểm ML cao trong sự cố."""
    rows: list[dict[str, Any]] = []
    for room in range(4):
        for hour in range(48):
            anomalous = room < 2 and 20 <= hour < 23
            score = 0.9 if anomalous else 0.1 + 0.005 * hour
            rows.append(
                {
                    "series": f"R{room}",
                    "timestamp": (START + timedelta(hours=hour)).isoformat(),
                    "role": "anomaly" if anomalous else "normal",
                    "event_id": f"E{room}" if anomalous else None,
                    "ml_score": score,
                    "combined_score": score,
                    "ml": score >= 0.7,
                    "combined": score >= 0.7,
                }
            )
    return rows


def test_charts_cover_roc_histogram_and_sweep() -> None:
    charts = EvaluationChartData(_rows()).build()

    roc = charts["rocCurve"]["ml"]
    assert roc["auc"] == 1.0
    assert roc["points"][0] == {"fpr": 0.0, "tpr": 0.0}
    assert roc["points"][-1] == {"fpr": 1.0, "tpr": 1.0}

    bins = charts["scoreHistogram"]["bins"]
    assert len(bins) == HISTOGRAM_BINS
    assert sum(item["anomalous"] for item in bins) == 6
    assert sum(item["normal"] for item in bins) == 4 * 48 - 6

    sweep = charts["thresholdSweep"]
    assert len(sweep) == len(SWEEP_THRESHOLDS)
    at_threshold = next(point for point in sweep if point["threshold"] == 0.7)
    assert at_threshold["precision"] == 1.0
    assert at_threshold["recall"] == 1.0
    assert charts["confidence"] is None


def test_bootstrap_intervals_contain_point_estimate() -> None:
    confidence = EvaluationChartData(_rows(), bootstrap_iterations=20).build()["confidence"]

    assert confidence["iterations"] == 20
    for values in confidence["methods"].values():
        for name, point in values["point"].items():
            interval = values["interval"][name]
            assert interval["low"] <= interval["high"]
            assert interval["low"] - 1e-9 <= point <= interval["high"] + 1e-9
