"""Unit tests for IoT anomaly detection service and feature engineering."""

from datetime import datetime, timedelta

import pytest

from app.modules.anomaly.feature_builder import (
    ELECTRICITY_FEATURE_NAMES,
    WATER_FEATURE_NAMES,
    OccupancyBaseline,
    build_feature_vectors,
)
from app.modules.anomaly.schemas import (
    AnomalyPredictRequest,
    HistoryItem,
    MasterContext,
    ReadingPayload,
)
from app.modules.anomaly.service import anomaly_service
from app.modules.anomaly.training.profile import VN_ZONE, for_hour

START = datetime(2026, 10, 5, tzinfo=VN_ZONE)


def simulated_request(
    room: str,
    occupants: int,
    hours: int = 200,
    reported_occupants: int | None = None,
    leak_last_night: bool = False,
) -> AnomalyPredictRequest:
    """Request cho giờ cuối của chuỗi mô phỏng, lịch sử 168 giờ trước đó lấy từ cùng profile."""
    usages = []
    for hour in range(hours):
        end = START + timedelta(hours=hour + 1)
        usages.append(
            (end, for_hour(room, "T", occupants, end, leak_last_night and hour >= hours - 24))
        )
    history = [
        HistoryItem(
            timestamp=end.isoformat(),
            consumptionKwh=usage.electricity_kwh,
            peakPowerW=usage.peak_power_w,
            consumptionLiters=usage.water_liters,
            avgFlowRateLpm=usage.avg_flow_rate_lpm,
        )
        for end, usage in usages[:-1]
    ][::-1][:168]
    end, usage = usages[-1]
    return AnomalyPredictRequest(
        reading=ReadingPayload(**usage.to_reading(end)),
        history=history,
        masterContext=MasterContext(
            roomCode=room,
            occupantsCount=occupants if reported_occupants is None else reported_occupants,
        ),
    )


def test_verified_model_is_loaded():
    assert anomaly_service.models_verified is True
    assert anomaly_service.model_version.startswith("v2.")
    assert anomaly_service.baseline is not None


def test_feature_vector_shapes_and_empty_room():
    reading = ReadingPayload(
        consumptionKwh=0.003, avgPowerW=3.0, peakPowerW=3.5, hourOfDay=3, dayOfWeek=2
    )
    history = [HistoryItem(consumptionKwh=0.003, peakPowerW=3.5)]
    baseline = OccupancyBaseline({0: 0.004, 4: 0.22}, {0: 0.1, 4: 16.0})

    elec_vec, water_vec, stats = build_feature_vectors(
        reading, history, MasterContext(roomCode="A104", occupantsCount=0), baseline
    )

    assert elec_vec.shape == (len(ELECTRICITY_FEATURE_NAMES),)
    assert water_vec.shape == (len(WATER_FEATURE_NAMES),)
    assert stats["occupants"] == 0
    assert elec_vec[ELECTRICITY_FEATURE_NAMES.index("occupantsCount")] == 0
    assert stats["expected_kwh_per_hour"] == pytest.approx(0.004)


def test_baseline_interpolates_and_extrapolates_occupancy():
    baseline = OccupancyBaseline({0: 0.0, 2: 0.2, 4: 0.4}, {0: 0.0, 2: 8.0, 4: 16.0})
    assert baseline.expected_kwh(3) == pytest.approx(0.3)
    assert baseline.expected_kwh(10) == pytest.approx(1.0)
    assert baseline.expected_liters(6) == pytest.approx(24.0)


def test_occupancy_is_required():
    with pytest.raises(ValueError):
        MasterContext(roomCode="A101")


@pytest.mark.parametrize("occupants", [0, 1, 4, 8])
def test_normal_simulated_hour_is_not_anomalous(occupants):
    res = anomaly_service.predict(simulated_request(f"T10{occupants}", occupants))

    assert res.isFallback is False
    assert res.isAnomaly is False
    assert res.mlRiskScore < 0.70


def test_empty_room_used_like_occupied_room_is_flagged():
    request = simulated_request("T200", occupants=2, reported_occupants=0)
    res = anomaly_service.predict(request)

    assert res.isAnomaly is True
    assert any("không có sinh viên cư trú" in reason for reason in res.reasons)


def test_overload_anomaly_prediction():
    request = simulated_request("T304", 4)
    request.reading.peakPowerW = 3200.0
    request.reading.avgPowerW = 2800.0
    request.reading.consumptionKwh = 2.8
    request.reading.maxCurrentA = 14.5
    res = anomaly_service.predict(request)

    assert res.isAnomaly is True
    assert res.mlElectricRisk >= 0.70


def test_night_water_leak_prediction():
    request = simulated_request("T400", 0)
    request.reading.hourOfDay = 3
    request.reading.consumptionLiters = 30.0
    request.reading.activeMinutes = 60
    request.reading.avgFlowRateLpm = 0.5
    request.reading.peakFlowRateLpm = 0.6
    res = anomaly_service.predict(request)

    assert res.isAnomaly is True
    assert res.mlWaterRisk >= 0.70
    assert any("đêm" in r.lower() or "rò rỉ" in r.lower() for r in res.reasons)


def test_frozen_meter_is_flagged():
    request = simulated_request("T504", 4)
    request.reading.consumptionKwh = 0.0
    request.reading.avgPowerW = 0.0
    request.reading.peakPowerW = 0.0
    res = anomaly_service.predict(request)

    assert res.isAnomaly is True
    assert any("cảm biến" in reason for reason in res.reasons)


def test_predict_many_matches_single_predictions():
    requests = [simulated_request("T600", 3), simulated_request("T200", 2, reported_occupants=0)]
    assert anomaly_service.predict_many(requests) == [anomaly_service.predict(r) for r in requests]
