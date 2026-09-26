"""Pydantic schemas for IoT anomaly detection requests and responses."""

from typing import Any
from pydantic import BaseModel, Field


class ReadingPayload(BaseModel):
    consumptionKwh: float = Field(default=0.0, ge=0.0)
    peakPowerW: float = Field(default=0.0, ge=0.0)
    avgPowerW: float = Field(default=0.0, ge=0.0)
    minVoltageV: float = Field(default=220.0, ge=0.0)
    avgVoltageV: float = Field(default=220.0, ge=0.0)
    maxCurrentA: float = Field(default=0.0, ge=0.0)

    consumptionM3: float = Field(default=0.0, ge=0.0)
    consumptionLiters: float = Field(default=0.0, ge=0.0)
    activeMinutes: float = Field(default=0.0, ge=0.0, le=60.0)
    avgFlowRateLpm: float = Field(default=0.0, ge=0.0)
    peakFlowRateLpm: float = Field(default=0.0, ge=0.0)

    hourOfDay: int = Field(default=12, ge=0, le=23)
    dayOfWeek: int = Field(default=1, ge=1, le=7)
    isWeekend: bool = False
    timestamp: str | None = None


class HistoryItem(BaseModel):
    timestamp: str | None = None
    consumptionKwh: float = 0.0
    peakPowerW: float = 0.0
    consumptionLiters: float = 0.0
    avgFlowRateLpm: float = 0.0


class MasterContext(BaseModel):
    roomCode: str = "A101"
    occupantsCount: int = Field(default=4, ge=0, le=10)


class AnomalyPredictRequest(BaseModel):
    reading: ReadingPayload
    history: list[HistoryItem] = Field(default_factory=list)
    masterContext: MasterContext = Field(default_factory=MasterContext)


class AnomalyPredictResponse(BaseModel):
    mlElectricRisk: float = Field(ge=0.0, le=1.0)
    mlWaterRisk: float = Field(ge=0.0, le=1.0)
    mlRiskScore: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    modelVersion: str = "v1.0.0"
    isAnomaly: bool = False
    isFallback: bool = False
