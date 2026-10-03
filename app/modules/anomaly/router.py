"""Router for IoT telemetry anomaly prediction and model retraining."""

from fastapi import APIRouter, HTTPException, status

from app.modules.anomaly.dependencies import anomaly_service, model_registry, retrain_jobs
from app.modules.anomaly.schemas import (
    AnomalyModelStatus,
    AnomalyPredictRequest,
    AnomalyPredictResponse,
    ModelVersionInfo,
    RetrainJob,
    RetrainRequest,
)
from app.modules.anomaly.service import BUNDLED_MODELS_DIR
from app.modules.anomaly.training.jobs import RetrainUnavailableError

router = APIRouter(prefix="/anomaly", tags=["IoT Anomaly Detection"])


@router.post(
    "/predict",
    response_model=AnomalyPredictResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict anomaly risk from hourly IoT telemetry",
)
async def predict_anomaly(request: AnomalyPredictRequest) -> AnomalyPredictResponse:
    """Predict risk score for electricity and water telemetry using Isolation Forest and rules."""
    return anomaly_service.predict(request)


@router.post(
    "/models/status",
    response_model=AnomalyModelStatus,
    summary="Current anomaly model, stored versions and the latest retraining job",
)
async def get_model_status() -> AnomalyModelStatus:
    bundle = anomaly_service.bundle
    if not bundle.verified:
        source = "FALLBACK"
    elif bundle.models_dir == BUNDLED_MODELS_DIR:
        source = "BUNDLED"
    else:
        source = "RETRAINED"
    evaluation = model_registry.evaluation(bundle.models_dir) if source == "RETRAINED" else None
    job = retrain_jobs.current_job()
    return AnomalyModelStatus(
        activeVersion=bundle.model_version,
        source=source,
        createdAt=bundle.created_at,
        verified=bundle.verified,
        summary=evaluation.get("summary") if evaluation else None,
        retrainEnabled=retrain_jobs.enabled,
        realDataConfigured=retrain_jobs.real_data_configured,
        versions=[ModelVersionInfo(**item) for item in model_registry.list_versions()],
        job=RetrainJob(**job) if job else None,
    )


@router.post(
    "/models/retrain",
    response_model=RetrainJob,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Retrain the anomaly model in the background and activate it if it passes the gate",
)
async def retrain_model(request: RetrainRequest) -> RetrainJob:
    try:
        job = retrain_jobs.start(request.requestedBy)
    except RetrainUnavailableError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail={"message": exc.message}
        ) from exc
    return RetrainJob(**job)
