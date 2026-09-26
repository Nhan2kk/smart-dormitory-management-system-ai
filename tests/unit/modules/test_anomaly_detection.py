"""Unit tests for IoT anomaly detection service and feature engineering."""

import pytest
from app.modules.anomaly.feature_builder import build_feature_vectors
from app.modules.anomaly.schemas import (
    AnomalyPredictRequest,
    ReadingPayload,
    HistoryItem,
    MasterContext,
)
from app.modules.anomaly.service import anomaly_service


def test_feature_vector_shapes():
    reading = ReadingPayload(
        consumptionKwh=0.25,
        peakPowerW=450.0,
        avgPowerW=250.0,
        minVoltageV=219.0,
        avgVoltageV=220.0,
        maxCurrentA=2.1,
        consumptionLiters=15.0,
        activeMinutes=10,
        avgFlowRateLpm=1.5,
        peakFlowRateLpm=2.2,
        hourOfDay=14,
        dayOfWeek=3,
        isWeekend=False,
    )
    history = [
        HistoryItem(consumptionKwh=0.2, peakPowerW=400.0, consumptionLiters=10.0, avgFlowRateLpm=1.0)
    ]
    master = MasterContext(roomCode="A101", occupantsCount=4)

    elec_vec, water_vec, stats = build_feature_vectors(reading, history, master)

    assert elec_vec.shape == (17,)
    assert water_vec.shape == (16,)
    assert stats["occupants"] == 4
    assert stats["elec_consumption"] == 0.25


def test_normal_telemetry_prediction():
    reading = ReadingPayload(
        consumptionKwh=0.15,
        peakPowerW=200.0,
        avgPowerW=150.0,
        minVoltageV=220.0,
        avgVoltageV=220.0,
        maxCurrentA=1.0,
        consumptionLiters=5.0,
        activeMinutes=5,
        avgFlowRateLpm=1.0,
        peakFlowRateLpm=1.5,
        hourOfDay=10,
        dayOfWeek=2,
        isWeekend=False,
    )
    req = AnomalyPredictRequest(reading=reading, history=[], masterContext=MasterContext(roomCode="A101", occupantsCount=4))
    res = anomaly_service.predict(req)

    assert res.isAnomaly is False
    assert res.mlRiskScore < 0.70
    assert res.modelVersion == "v1.0.0"


def test_overload_anomaly_prediction():
    reading = ReadingPayload(
        consumptionKwh=2.8,
        peakPowerW=3200.0,
        avgPowerW=2800.0,
        minVoltageV=215.0,
        avgVoltageV=218.0,
        maxCurrentA=14.5,
        consumptionLiters=0.0,
        activeMinutes=0,
        avgFlowRateLpm=0.0,
        peakFlowRateLpm=0.0,
        hourOfDay=19,
        dayOfWeek=4,
        isWeekend=False,
    )
    req = AnomalyPredictRequest(reading=reading, history=[], masterContext=MasterContext(roomCode="A101", occupantsCount=4))
    res = anomaly_service.predict(req)

    assert res.isAnomaly is True
    assert res.mlElectricRisk >= 0.70
    assert len(res.reasons) > 0


def test_night_water_leak_prediction():
    reading = ReadingPayload(
        consumptionKwh=0.05,
        peakPowerW=60.0,
        avgPowerW=50.0,
        minVoltageV=220.0,
        avgVoltageV=220.0,
        maxCurrentA=0.3,
        consumptionLiters=30.0,
        activeMinutes=60,
        avgFlowRateLpm=0.5,
        peakFlowRateLpm=0.6,
        hourOfDay=3,  # 3 AM
        dayOfWeek=1,
        isWeekend=False,
    )
    req = AnomalyPredictRequest(reading=reading, history=[], masterContext=MasterContext(roomCode="A101", occupantsCount=4))
    res = anomaly_service.predict(req)

    assert res.isAnomaly is True
    assert res.mlWaterRisk >= 0.70
    assert any("đêm" in r.lower() or "rò rỉ" in r.lower() for r in res.reasons)
