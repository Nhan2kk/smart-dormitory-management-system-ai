"""Các đối tượng dùng chung của module anomaly: service chấm điểm, kho model và job train lại."""

from functools import partial

from app.core.settings import get_settings
from app.modules.anomaly.service import anomaly_service, model_registry
from app.modules.anomaly.training.jobs import RetrainJobManager, TelemetryLoader
from app.modules.anomaly.training.real_data import fetch_real_samples


def _telemetry_loader() -> TelemetryLoader | None:
    """Telemetry đo được nằm trong MongoDB của IoT; mặc định dùng chung MongoDB với AI service."""
    settings = get_settings()
    uri = settings.iot_mongodb_uri.get_secret_value() or settings.mongodb_uri.get_secret_value()
    database = settings.iot_mongodb_database or settings.mongodb_database
    if not uri or not database:
        return None
    return partial(fetch_real_samples, uri, database)


retrain_jobs = RetrainJobManager(model_registry, anomaly_service, _telemetry_loader())

__all__ = ["anomaly_service", "model_registry", "retrain_jobs"]
