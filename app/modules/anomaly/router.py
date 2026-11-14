"""Router for IoT telemetry anomaly prediction and model retraining."""

from typing import Any

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from app.modules.anomaly.dependencies import (
    anomaly_service,
    evaluation_sets,
    model_methodology,
    model_reevaluator,
    model_registry,
    retrain_jobs,
    series_scorer,
)
from app.modules.anomaly.schemas import (
    AnomalyModelStatus,
    AnomalyPredictRequest,
    AnomalyPredictResponse,
    EvaluationSetDownloadRequest,
    EvaluationSetSeriesRequest,
    ModelVersionInfo,
    ReevaluateRequest,
    ReevaluationJob,
    RetrainJob,
    RetrainJobDetailsRequest,
    RetrainJobListRequest,
    RetrainRequest,
)
from app.modules.anomaly.service import BUNDLED_MODELS_DIR
from app.modules.anomaly.training.evaluation_sets import EvaluationSetNotFoundError
from app.modules.anomaly.training.evaluation_stamp import EVALUATED_AT_KEY, STAMP_KEY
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
    evaluation = (
        model_registry.checked_evaluation(bundle.models_dir)[0] if bundle.verified else None
    )
    manifest = model_registry.manifest(bundle.models_dir) if bundle.verified else None
    job = retrain_jobs.current_job()
    evaluation_job = model_reevaluator.current_job()
    return AnomalyModelStatus(
        activeVersion=bundle.model_version,
        source=source,
        createdAt=bundle.created_at,
        verified=bundle.verified,
        summary=evaluation.get("summary") if evaluation else None,
        trainConfig=(manifest or {}).get("train_config"),
        trainingMode=(manifest or {}).get("training_mode"),
        dataset=_dataset_overview(manifest),
        retrainEnabled=retrain_jobs.enabled,
        versions=[ModelVersionInfo(**item) for item in model_registry.list_versions()],
        job=RetrainJob(**job) if job else None,
        evaluationJob=ReevaluationJob(**evaluation_job) if evaluation_job else None,
    )


@router.post(
    "/models/retrain",
    response_model=RetrainJob,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Retrain the anomaly model in the background and activate it if it passes the gate",
)
async def retrain_model(request: RetrainRequest) -> RetrainJob:
    try:
        job = retrain_jobs.start(
            request.requestedBy, [item.model_dump() for item in request.feedback]
        )
    except RetrainUnavailableError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail={"message": exc.message}
        ) from exc
    return RetrainJob(**job)


def _dataset_overview(manifest: dict[str, Any] | None) -> dict[str, Any] | None:
    if not manifest:
        return None
    dataset = dict(manifest.get("dataset") or {})
    dataset.pop("splits", None)  # mốc chia theo từng chuỗi: quá chi tiết cho giao diện
    return dataset


@router.post(
    "/models/evaluation",
    summary="Reliability report and chart data of the active model, checked against its files",
)
async def get_model_evaluation() -> dict[str, Any]:
    """Báo cáo đánh giá kèm ``modelCheck``: chỉ trả số liệu khi báo cáo được tính trên đúng các
    file model đang chạy (``MATCH``) hoặc là báo cáo cũ chưa có dấu vân tay (``UNSTAMPED``)."""
    bundle = anomaly_service.bundle
    evaluation, check = (
        model_registry.checked_evaluation(bundle.models_dir) if bundle.verified else (None, None)
    )
    if check is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, detail={"message": "Model chưa có báo cáo đánh giá"}
        )
    if evaluation is None:
        stale = model_registry.evaluation(bundle.models_dir) or {}
        return {
            "modelVersion": bundle.model_version,
            "modelCheck": check,
            "evaluatedModel": stale.get(STAMP_KEY),
            "evaluatedAt": stale.get(EVALUATED_AT_KEY),
            "summary": None,
            "report": None,
        }
    return {"modelVersion": bundle.model_version, "modelCheck": check, **evaluation}


@router.post(
    "/models/evaluation/refresh",
    response_model=ReevaluationJob,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Re-evaluate the active model in the background (no training) and store its report",
)
async def refresh_model_evaluation(request: ReevaluateRequest) -> ReevaluationJob:
    """Tính lại báo cáo + dữ liệu biểu đồ cho model đang chạy; tiến độ ở ``evaluationJob``
    của ``/models/status``."""
    return ReevaluationJob(**model_reevaluator.start(request.requestedBy))


@router.post(
    "/models/jobs",
    response_model=list[RetrainJob],
    summary="Training history (newest first) without the heavy per-run evaluation report",
)
async def list_training_jobs(request: RetrainJobListRequest) -> list[RetrainJob]:
    jobs = []
    for job in model_registry.list_jobs(request.limit):
        light = {key: value for key, value in job.items() if key != "evaluation"}
        jobs.append(RetrainJob(**light))
    return jobs


@router.post(
    "/models/jobs/details",
    response_model=RetrainJob,
    summary="Full record of one training run, including its evaluation report",
)
async def get_training_job(request: RetrainJobDetailsRequest) -> RetrainJob:
    job = model_registry.get_job(request.id)
    if not job:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, detail={"message": "Không tìm thấy lượt train"}
        )
    return RetrainJob(**job)


@router.post(
    "/models/methodology",
    summary="How the anomaly model is scored, trained, tested and gated (from code constants)",
)
def get_methodology() -> dict[str, Any]:
    return model_methodology.describe()


@router.post(
    "/models/test-sets",
    summary="Test sets used to measure reliability: summary and list of rooms of each set",
)
def list_test_sets() -> dict[str, Any]:
    manifest = evaluation_sets.manifest()
    if not manifest:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            detail={"message": "Chưa xuất tập test (chạy scripts/iot/export_test_data.py)"},
        )
    return manifest


@router.post(
    "/models/test-sets/series",
    summary="Hours of one room of a test set, scored by the active model",
)
def get_test_series(request: EvaluationSetSeriesRequest) -> dict[str, Any]:
    try:
        series = evaluation_sets.read_series(request.set, request.room)
    except EvaluationSetNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail={"message": str(exc)}) from exc
    return {
        "set": request.set,
        "room": request.room,
        **series_scorer.score(series),
    }


@router.post(
    "/models/test-sets/download",
    response_class=FileResponse,
    summary="Download one test set (gzip JSON lines, one room per line)",
)
def download_test_set(request: EvaluationSetDownloadRequest) -> FileResponse:
    try:
        path = evaluation_sets.file_for(request.set)
    except EvaluationSetNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail={"message": str(exc)}) from exc
    return FileResponse(path, media_type="application/gzip", filename=path.name)
