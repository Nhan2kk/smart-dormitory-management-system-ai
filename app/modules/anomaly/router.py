"""Router for IoT telemetry anomaly prediction."""

from fastapi import APIRouter, status

from app.modules.anomaly.schemas import (
    AnomalyPredictRequest,
    AnomalyPredictResponse,
)
from app.modules.anomaly.service import anomaly_service

router = APIRouter(prefix="/anomaly", tags=["IoT Anomaly Detection"])


@router.post(
    "/predict",
    response_model=AnomalyPredictResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict anomaly risk from hourly IoT telemetry",
)
async def predict_anomaly(request: AnomalyPredictRequest) -> AnomalyPredictResponse:
    """Predict risk score for electricity and water telemetry using Isolation Forest and XAI rules."""
    return anomaly_service.predict(request)
