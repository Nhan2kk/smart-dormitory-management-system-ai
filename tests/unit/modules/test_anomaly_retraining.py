"""Train lại model từ giao diện: job nền, cổng chất lượng, kho phiên bản và API."""

import time
from datetime import timedelta
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.settings import Settings
from app.main import create_app
from app.modules.anomaly.service import BUNDLED_MODELS_DIR, AnomalyDetectionService
from app.modules.anomaly.training.jobs import (
    ACTIVATED,
    REJECTED,
    RUNNING,
    RetrainAlreadyRunningError,
    RetrainJobManager,
    RetrainUnavailableError,
    quality_gate,
)
from app.modules.anomaly.training.profile import for_hour
from app.modules.anomaly.training.registry import ModelRegistry
from app.modules.anomaly.training.synthetic import (
    NORMAL_START,
    build_sample,
    generate_anomalies,
    generate_normal,
)


def small_normal() -> list[dict]:
    """Chỉ 14 ngày dữ liệu: quá ít để hiệu chỉnh ngưỡng, model train ra có nhiều cảnh báo giả."""
    samples = []
    for occupants in range(9):
        for index, building in enumerate(("A", "B", "C")):
            room = f"{building}{occupants + 1}0{index + 1}"
            split = "holdout" if building == "C" else "train"
            for hour in range(14 * 24):
                end = NORMAL_START + timedelta(hours=hour + 1)
                usage = for_hour(room, building, occupants, end)
                samples.append(build_sample(room, occupants, end, usage, "BASELINE_V2", split))
    return samples


def small_anomalies() -> list[dict]:
    rooms = {"Z300", "Z402", "Z602"}  # phòng trống có người ở chui, quá tải, công tơ đứng
    return [sample for sample in generate_anomalies() if sample["room_code"] in rooms]


def wait_for(manager: RetrainJobManager, timeout: float = 240.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.current_job()
        if job and job["status"] != RUNNING:
            return job
        time.sleep(0.5)
    raise AssertionError("retraining job did not finish in time")


def summary(max_false: float = 0.0, before: float = 0.0, recall: float = 1.0) -> dict:
    return {
        "maxFalseAlertsPerRoomDay": max_false,
        "falseAlertsBeforeEventPerRoomDay": before,
        "eventRecall": {"OVERLOAD": recall},
        "combinedEventRecall": {"OVERLOAD": recall},
    }


def test_quality_gate_rejects_more_false_alerts_or_lower_recall() -> None:
    assert quality_gate(summary(), summary()) == []
    assert quality_gate(summary(max_false=0.5), None)
    assert quality_gate(summary(before=0.5), None)
    assert quality_gate(summary(recall=0.5), summary(recall=1.0))


def test_retrain_requires_model_store(tmp_path: Path) -> None:
    manager = RetrainJobManager(ModelRegistry(None, BUNDLED_MODELS_DIR), AnomalyDetectionService())
    with pytest.raises(RetrainUnavailableError):
        manager.start("admin")


def test_retrain_trains_evaluates_and_activates_new_model(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path, BUNDLED_MODELS_DIR)
    # Service đang chạy chưa có model hợp lệ, nên chỉ áp dụng ngưỡng tuyệt đối của cổng chất lượng.
    service = AnomalyDetectionService(models_dir=tmp_path / "missing")
    manager = RetrainJobManager(
        registry, service, normal_generator=generate_normal, anomaly_generator=small_anomalies
    )

    started = manager.start("admin@ktx")
    with pytest.raises(RetrainAlreadyRunningError):
        manager.start("admin@ktx")
    job = wait_for(manager)

    assert job["status"] == ACTIVATED, job
    assert job["requestedBy"] == "admin@ktx"
    assert job["data"] == {"samples": len(generate_normal()), "rooms": 27, "warning": None}
    assert job["metrics"]["candidate"]["eventRecall"] == {
        "OVERLOAD": 1.0,
        "SENSOR_STUCK": 1.0,
        "UNREGISTERED_OCCUPANCY": 1.0,
    }
    assert service.models_verified and service.model_version == job["candidateVersion"]
    assert registry.active_version() == job["candidateVersion"] == job["activeVersion"]
    assert registry.load_job()["id"] == started["id"]
    assert [item["version"] for item in registry.list_versions()] == [job["candidateVersion"]]

    # Khởi động lại service: nạp đúng phiên bản đã áp dụng từ kho model.
    assert (
        AnomalyDetectionService(models_dir=registry.active_dir()).model_version
        == (job["candidateVersion"])
    )


def test_retrain_keeps_current_model_when_candidate_is_worse(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path, BUNDLED_MODELS_DIR)
    service = AnomalyDetectionService()  # model đóng sẵn, đã train trên dữ liệu đầy đủ
    manager = RetrainJobManager(
        registry, service, normal_generator=small_normal, anomaly_generator=small_anomalies
    )

    manager.start("admin")
    job = wait_for(manager)

    assert job["status"] == REJECTED, job
    assert job["gateReasons"]
    assert service.model_version == job["previousVersion"]
    assert registry.active_version() is None
    assert registry.list_versions() == []


@pytest.mark.asyncio
async def test_model_status_and_retrain_endpoints() -> None:
    app = create_app(Settings(_env_file=None, app_env="test", service_auth_enabled=False))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        status = await client.post("/api/sdms/v1/anomaly/models/status")
        retrain = await client.post("/api/sdms/v1/anomaly/models/retrain", json={})

    assert status.status_code == 200
    body = status.json()
    assert body["verified"] is True
    assert body["source"] in {"BUNDLED", "RETRAINED"}
    assert "retrainEnabled" in body
    if not body["retrainEnabled"]:
        assert retrain.status_code == 503
