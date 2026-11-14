"""Các đối tượng dùng chung của module anomaly.

Service chấm điểm, kho model, job train lại, job đánh giá lại, kho tập test, bộ chấm tập test,
mô tả phương pháp.
"""

from functools import partial

from app.core.settings import get_settings
from app.modules.anomaly.service import anomaly_service, model_registry
from app.modules.anomaly.training.evaluation_sets import EvaluationSetRepository, SeriesScorer
from app.modules.anomaly.training.jobs import (
    REPORT_BOOTSTRAP_ITERATIONS,
    RetrainJobManager,
    TelemetryLoader,
)
from app.modules.anomaly.training.methodology import ModelMethodology
from app.modules.anomaly.training.reevaluation import ModelReevaluator
from app.modules.anomaly.training.telemetry_data import fetch_telemetry


def _telemetry_loader() -> TelemetryLoader | None:
    """Telemetry (thật + mô phỏng) nằm trong MongoDB của IoT; mặc định dùng chung MongoDB với AI."""
    settings = get_settings()
    uri = settings.iot_mongodb_uri.get_secret_value() or settings.mongodb_uri.get_secret_value()
    database = settings.iot_mongodb_database or settings.mongodb_database
    if not uri or not database:
        return None
    return partial(fetch_telemetry, uri, database)


retrain_jobs = RetrainJobManager(model_registry, anomaly_service, _telemetry_loader())
model_reevaluator = ModelReevaluator(model_registry, anomaly_service, REPORT_BOOTSTRAP_ITERATIONS)
evaluation_sets = EvaluationSetRepository()
series_scorer = SeriesScorer(anomaly_service)
model_methodology = ModelMethodology()

__all__ = [
    "anomaly_service",
    "evaluation_sets",
    "model_methodology",
    "model_reevaluator",
    "model_registry",
    "retrain_jobs",
    "series_scorer",
]
