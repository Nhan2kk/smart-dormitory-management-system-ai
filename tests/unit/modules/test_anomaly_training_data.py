"""Bộ lọc dữ liệu train từ MongoDB, khóa chuỗi theo nguồn và chỉ số độ tin cậy."""

from datetime import UTC, datetime, timedelta
from typing import Any

from app.modules.anomaly.training.dataset import series_key
from app.modules.anomaly.training.metrics import label_rows, method_metrics
from app.modules.anomaly.training.telemetry_data import select_normal_samples

START = datetime(2026, 10, 3, 0, tzinfo=UTC)


def document(hour: int, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "deviceId": "SIM_B102",
        "roomCode": "B102",
        "dataSource": "SIMULATED",
        "firmwareVersion": "simulator-2.0.0",
        "simulationScenarioId": "NORMAL",
        "timestamp": START + timedelta(hours=hour),
        "occupantsCount": 2,
        "sensorReadOk": True,
        "qualityFlags": [],
        "riskProcessing": {"status": "PROCESSED", "finalRiskScore": 0.1},
        "electricity": {"consumptionKwh": 0.2, "peakPowerW": 400.0, "avgPowerW": 200.0},
        "water": {"consumptionLiters": 10.0, "activeMinutes": 5.0, "avgFlowRateLpm": 2.0},
    }
    base.update(overrides)
    return base


def test_selects_real_and_simulator_v2_and_counts_exclusions() -> None:
    documents = [
        document(0),
        document(1, deviceId="ESP32_IOT_01", roomCode="A101", dataSource="REAL"),
        document(2, firmwareVersion="simulator-1.0.0"),
        document(3, electricity={"consumptionKwh": None}),
        document(4, simulationScenarioId="DEMO_LEAK"),
        document(5, qualityFlags=["PARTIAL_INTERVAL"]),
        document(6, occupantsCount=None),
        document(7, sensorReadOk=False),
        document(0),  # trùng giờ
    ]
    result = select_normal_samples(documents)

    assert {sample["source"] for sample in result.samples} == {"IOT_SIMULATED", "REAL"}
    assert len(result.samples) == 2
    assert result.excluded == {
        "SIMULATOR_V1_OR_UNKNOWN": 1,
        "MISSING_CONSUMPTION": 1,
        "DEMO_SCENARIO": 1,
        "PARTIAL_INTERVAL": 1,
        "MISSING_OCCUPANTS": 1,
        "SENSOR_ERROR": 1,
        "DUPLICATE_HOUR": 1,
    }


def test_excludes_hours_around_suspected_incidents() -> None:
    risky = {"status": "PROCESSED", "finalRiskScore": 0.95}
    documents = [document(hour) for hour in range(10)]
    documents[5] = document(5, riskProcessing=risky)
    kept = {sample["timestamp"] for sample in select_normal_samples(documents).samples}

    removed = {(START + timedelta(hours=hour)).isoformat() for hour in range(3, 8)}
    assert not kept & removed
    assert len(kept) == 5


def test_series_key_separates_sources_with_same_device_code() -> None:
    synthetic = {"deviceId": "SIM_A101", "room_code": "A101", "source": "SYNTHETIC"}
    iot = {"deviceId": "SIM_A101", "room_code": "A101", "source": "IOT_SIMULATED"}
    assert series_key(synthetic) != series_key(iot)


def row(series: str, hour: int, alert: bool, anomaly: bool = False, event: str | None = None):
    return {
        "series": series,
        "timestamp": (START + timedelta(hours=hour)).isoformat(),
        "is_anomaly": anomaly,
        "event_id": event,
        "ml": alert,
        "ml_score": 0.9 if alert else 0.1,
    }


def test_precision_recall_and_delay_by_event_and_alert_episode() -> None:
    rows = [
        # Sự cố A: giờ 10–12, báo từ giờ 11 (trễ 1 giờ).
        row("A", 10, False, True, "A"),
        row("A", 11, True, True, "A"),
        row("A", 12, True, True, "A"),
        # Ngay sau sự cố: bỏ qua, không tính là báo nhầm.
        row("A", 13, True),
        # Sự cố B bị bỏ sót.
        row("B", 10, False, True, "B"),
        # Một đợt báo nhầm (2 giờ liên tiếp) trên phòng bình thường.
        row("C", 30, True),
        row("C", 31, True),
        *[row("C", hour, False) for hour in range(40, 64)],
    ]
    label_rows(rows)
    metrics = method_metrics(rows, "ml")

    assert metrics["recall"] == 0.5
    assert metrics["precision"] == 0.5  # 1 đợt đúng / 2 đợt
    assert metrics["f1"] == 0.5
    assert metrics["medianDelayHours"] == 1.0
    assert metrics["falseAlertEpisodes"] == 1


def test_feedback_relearns_false_alarms_and_always_drops_confirmed_incidents() -> None:
    risky = {"status": "PROCESSED", "finalRiskScore": 0.95}
    documents = [document(hour) for hour in range(20)]
    documents[3] = document(3, riskProcessing=risky)  # nhân viên kết luận: báo nhầm
    documents[15] = document(15, riskProcessing=risky)  # không có kết luận
    feedback = [
        {
            "deviceId": "SIM_B102",
            "start": START + timedelta(hours=3),
            "end": START + timedelta(hours=3),
            "verdict": "FALSE_ALARM",
        },
        {
            "deviceId": "SIM_B102",
            "start": START + timedelta(hours=9),
            "end": START + timedelta(hours=9),
            "verdict": "TRUE_INCIDENT",
        },
    ]
    result = select_normal_samples(documents, feedback)
    kept = {sample["timestamp"] for sample in result.samples}

    hour = lambda h: (START + timedelta(hours=h)).isoformat()  # noqa: E731
    assert hour(3) in kept and hour(2) in kept  # báo nhầm được đưa lại vào train
    assert not {hour(h) for h in range(7, 12)} & kept  # sự cố thật ±2 giờ luôn bị loại
    assert not {hour(h) for h in range(13, 18)} & kept  # giờ rủi ro cao chưa kết luận vẫn bị loại
    assert result.excluded["CONFIRMED_INCIDENT"] == 5
    assert result.relearned_false_alarms == 5
