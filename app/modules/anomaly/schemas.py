"""Pydantic schemas for IoT anomaly detection requests and responses."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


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
    roomCode: str
    # Số sinh viên đang cư trú; bắt buộc để không âm thầm coi phòng là 4 người.
    occupantsCount: int = Field(ge=0, le=50)


class AnomalyPredictRequest(BaseModel):
    reading: ReadingPayload
    history: list[HistoryItem] = Field(default_factory=list)
    masterContext: MasterContext


class AnomalyPredictResponse(BaseModel):
    mlElectricRisk: float = Field(ge=0.0, le=1.0)
    mlWaterRisk: float = Field(ge=0.0, le=1.0)
    mlRiskScore: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    modelVersion: str = "unknown"
    isAnomaly: bool = False
    isFallback: bool = False


class FeedbackWindow(BaseModel):
    """Khung giờ nhân viên đã kết luận khi đóng sự cố."""

    deviceId: str = Field(min_length=1, max_length=100)
    start: str
    end: str
    verdict: str = Field(pattern="^(FALSE_ALARM|TRUE_INCIDENT)$")


class RetrainRequest(BaseModel):
    requestedBy: str | None = Field(default=None, max_length=200)
    feedback: list[FeedbackWindow] = Field(default_factory=list, max_length=10000)


class RetrainJob(BaseModel):
    """Một lượt train (lại); giữ mọi trường của hồ sơ lịch sử."""

    model_config = ConfigDict(extra="allow")

    id: str
    trigger: str | None = None
    status: str
    stage: str | None = None
    requestedBy: str | None = None
    startedAt: str
    finishedAt: str | None = None
    durationSeconds: float | None = None
    previousVersion: str | None = None
    candidateVersion: str | None = None
    activeVersion: str | None = None
    message: str | None = None
    gateReasons: list[str] = Field(default_factory=list)
    gateChecks: list[dict[str, Any]] = Field(default_factory=list)
    data: dict[str, Any] | None = None
    config: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    environment: dict[str, Any] | None = None
    artifacts: dict[str, Any] | None = None


class RetrainJobDetailsRequest(BaseModel):
    id: str = Field(min_length=1, max_length=100)


class ReevaluateRequest(BaseModel):
    requestedBy: str | None = Field(default=None, max_length=200)


class ReevaluationJob(BaseModel):
    """Lượt đánh giá lại model đang chạy (không train), xem ``training.reevaluation``."""

    status: str  # RUNNING | SUCCEEDED | FAILED
    modelVersion: str
    requestedBy: str | None = None
    startedAt: str
    finishedAt: str | None = None
    message: str | None = None


class RetrainJobListRequest(BaseModel):
    limit: int = Field(default=50, ge=1, le=200)


class ModelVersionInfo(BaseModel):
    version: str
    createdAt: str | None = None
    active: bool = False
    summary: dict[str, Any] | None = None


class AnomalyModelStatus(BaseModel):
    activeVersion: str
    source: str  # RETRAINED | BUNDLED | FALLBACK
    createdAt: str | None = None
    verified: bool
    summary: dict[str, Any] | None = None
    trainConfig: dict[str, Any] | None = None
    trainingMode: str | None = None
    dataset: dict[str, Any] | None = None
    retrainEnabled: bool
    versions: list[ModelVersionInfo] = Field(default_factory=list)
    job: RetrainJob | None = None
    evaluationJob: ReevaluationJob | None = None


class EvaluationSetDownloadRequest(BaseModel):
    set: str = Field(min_length=1, max_length=100, pattern="^[A-Za-z0-9_]+$")


class EvaluationSetSeriesRequest(EvaluationSetDownloadRequest):
    room: str = Field(min_length=1, max_length=50)
