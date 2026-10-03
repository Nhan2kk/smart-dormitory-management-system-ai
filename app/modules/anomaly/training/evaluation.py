"""Đánh giá model bất thường trên dữ liệu bình thường giữ riêng và các kịch bản sự cố.

So sánh ba cách phát hiện:
- ``rules``: bản Python của bộ luật ngưỡng trong IoT service (``IotRiskRuleEngineService``,
  cấu hình mặc định);
- ``ml``: kết quả ``AnomalyDetectionService`` (Isolation Forest đã hiệu chỉnh + guardrail);
- ``combined``: cảnh báo khi một trong hai phát hiện, giống ``finalRisk = max(...)`` của IoT.

Báo cáo gồm số cảnh báo giả mỗi phòng mỗi ngày trên phần test (theo mốc chia trong manifest và
phòng holdout) và recall theo giờ/theo sự cố của từng kịch bản. Số liệu trên dữ liệu mô phỏng
không phải độ chính xác trên phòng thật.
"""

from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from app.modules.anomaly.schemas import AnomalyPredictRequest, ReadingPayload
from app.modules.anomaly.training.dataset import group_by_room, iter_requests

if TYPE_CHECKING:
    from app.modules.anomaly.service import AnomalyDetectionService

BATCH_SIZE = 2048
METHODS = ("rules", "ml", "combined")


def rule_alert(reading: ReadingPayload) -> bool:
    """Bộ luật mặc định của IoT service; giờ là giờ VN của mốc kết thúc."""
    return (
        reading.peakPowerW >= 2000.0
        or (0 < reading.minVoltageV < 190.0)
        or reading.avgVoltageV > 242.0
        or reading.peakFlowRateLpm >= 12.0
        or (
            1 <= reading.hourOfDay <= 5
            and reading.avgFlowRateLpm >= 0.2
            and reading.activeMinutes >= 15
        )
    )


def score_rooms(
    service: "AnomalyDetectionService",
    samples: list[dict[str, Any]],
    keep: Callable[[dict[str, Any]], bool],
) -> list[dict[str, Any]]:
    """Chấm điểm các giờ mà ``keep(sample)`` chọn; lịch sử vẫn dùng toàn bộ các giờ trước đó."""
    rows: list[dict[str, Any]] = []
    pending: list[tuple[dict[str, Any], AnomalyPredictRequest]] = []

    def flush() -> None:
        responses = service.predict_many([request for _, request in pending])
        for (sample, request), response in zip(pending, responses, strict=True):
            rules = rule_alert(request.reading)
            rows.append(
                {
                    "room": sample["room_code"],
                    "timestamp": sample["timestamp"],
                    "occupants": sample["occupantsCount"],
                    "source": sample.get("dataSource", "SIMULATED"),
                    "split": sample.get("split"),
                    "is_anomaly": sample.get("is_anomaly", False),
                    "anomaly_type": sample.get("anomaly_type"),
                    "event_id": sample.get("event_id"),
                    "rules": rules,
                    "ml": response.isAnomaly,
                    "combined": rules or response.isAnomaly,
                }
            )
        pending.clear()

    for room_samples in group_by_room(samples).values():
        for sample, request in iter_requests(room_samples):
            if keep(sample):
                pending.append((sample, request))
                if len(pending) >= BATCH_SIZE:
                    flush()
    if pending:
        flush()
    return rows


def _per_room_day(rows: list[dict[str, Any]], method: str) -> float:
    return round(sum(row[method] for row in rows) / (len(rows) / 24.0), 4) if rows else 0.0


def false_alert_table(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["source"] == "REAL":
            group = "real_rooms"
        else:
            group = "holdout_rooms" if row["split"] == "holdout" else "seen_rooms"
        buckets[(group, row["occupants"])].append(row)
    return {
        f"{group}|{occupants}": {
            "hours": len(items),
            **{
                f"{method}_false_alerts_per_room_day": _per_room_day(items, method)
                for method in METHODS
            },
        }
        for (group, occupants), items in sorted(buckets.items())
    }


def scenario_table(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["is_anomaly"]:
            by_type[row["anomaly_type"]].append(row)
    table = {}
    for kind, items in sorted(by_type.items()):
        events: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in items:
            events[row["event_id"]].append(row)
        table[kind] = {
            "anomalous_hours": len(items),
            "events": len(events),
            **{
                f"{method}_hour_recall": round(sum(r[method] for r in items) / len(items), 3)
                for method in METHODS
            },
            **{
                f"{method}_event_recall": round(
                    sum(any(r[method] for r in event) for event in events.values()) / len(events),
                    3,
                )
                for method in METHODS
            },
        }
    return table


def evaluate_models(
    service: "AnomalyDetectionService",
    normal_samples: list[dict[str, Any]],
    anomaly_samples: list[dict[str, Any]],
    splits: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Báo cáo đánh giá; ``splits`` là mốc chia trong manifest của model đang được đánh giá."""

    def is_test(sample: dict[str, Any]) -> bool:
        split = splits.get(f"{sample['room_code']}|{sample.get('dataSource', 'SIMULATED')}")
        return split is not None and (split["holdout"] or sample["timestamp"] >= split["testStart"])

    normal_rows = score_rooms(service, normal_samples, is_test)
    anomaly_rows = score_rooms(service, anomaly_samples, lambda _sample: True)

    # Giờ bình thường của phòng kịch bản: tách trước sự cố và sau sự cố (cửa sổ 24h còn chứa sự cố).
    first_event: dict[str, str] = {}
    last_event: dict[str, str] = {}
    for row in anomaly_rows:
        if row["is_anomaly"]:
            room, timestamp = row["room"], row["timestamp"]
            first_event[room] = min(first_event.get(room, timestamp), timestamp)
            last_event[room] = max(last_event.get(room, timestamp), timestamp)
    before_event = [
        r for r in anomaly_rows if not r["is_anomaly"] and r["timestamp"] < first_event[r["room"]]
    ]
    after_event = [
        r for r in anomaly_rows if not r["is_anomaly"] and r["timestamp"] > last_event[r["room"]]
    ]
    return {
        "model_version": service.model_version,
        "note": "Simulated scenarios; not a measurement of real-room accuracy.",
        "normal_test_false_alerts": false_alert_table(normal_rows),
        "scenario_rooms_false_alerts_per_room_day": {
            period: {method: _per_room_day(rows, method) for method in METHODS}
            for period, rows in (("before_event", before_event), ("after_event", after_event))
        },
        "scenarios": scenario_table(anomaly_rows),
    }


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    """Các chỉ số chính để hiển thị và so sánh giữa hai model."""
    false_alerts = [
        values["ml_false_alerts_per_room_day"]
        for values in report["normal_test_false_alerts"].values()
    ]
    return {
        "maxFalseAlertsPerRoomDay": max(false_alerts, default=0.0),
        "falseAlertsBeforeEventPerRoomDay": report["scenario_rooms_false_alerts_per_room_day"][
            "before_event"
        ]["ml"],
        "eventRecall": {
            kind: values["ml_event_recall"] for kind, values in report["scenarios"].items()
        },
        "combinedEventRecall": {
            kind: values["combined_event_recall"] for kind, values in report["scenarios"].items()
        },
    }
