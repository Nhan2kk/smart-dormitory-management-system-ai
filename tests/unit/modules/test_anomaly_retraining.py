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
    FAILED,
    MIN_REAL_EVALUATED_HOURS,
    REJECTED,
    RUNNING,
    RetrainAlreadyRunningError,
    RetrainJobManager,
    RetrainUnavailableError,
    gate_checks,
    quality_gate,
)
from app.modules.anomaly.training.profile import for_hour
from app.modules.anomaly.training.registry import ModelRegistry
from app.modules.anomaly.training.synthetic import (
    NORMAL_START,
    build_sample,
    generate_anomalies,
    generate_evaluation_anomalies,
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


def evaluation_anomalies() -> list[dict]:
    """Đủ mọi loại sự cố để precision có ý nghĩa (3 phòng sự cố thì 1 lần báo nhầm đã kéo tụt)."""
    return generate_evaluation_anomalies(seed=7, events_per_kind=6, include_mild=False)


def wait_for(manager: RetrainJobManager, timeout: float = 240.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.current_job()
        if job and job["status"] != RUNNING:
            return job
        time.sleep(0.5)
    raise AssertionError("retraining job did not finish in time")


def summary(
    false_alerts: float = 0.0,
    precision: float = 1.0,
    recall: float = 1.0,
    f1: float = 1.0,
    delay: float | None = 0.0,
    real: float | None = None,
    real_hours: int = MIN_REAL_EVALUATED_HOURS,
) -> dict:
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "prAuc": 1.0,
        "falseAlertsPerRoomDay": false_alerts,
        "medianDelayHours": delay,
        "kindRecall": {"OVERLOAD": recall},
        "mildRecall": 0.5,
        "realFalseAlertsPerDay": real,
        "realEvaluatedHours": real_hours if real is not None else 0,
        "holdoutFalseAlertsPerRoomDay": None,
    }


def test_quality_gate_checks_each_criterion() -> None:
    assert quality_gate(summary(), summary()) == []
    assert quality_gate(summary(false_alerts=0.06), None)
    assert quality_gate(summary(precision=0.8), None)
    assert quality_gate(summary(recall=0.9), None)
    assert quality_gate(summary(delay=3.0), None)
    assert quality_gate(summary(real=0.2), None)
    # Không kém model đang chạy (có dung sai nhỏ).
    assert quality_gate(summary(f1=0.95), summary(f1=1.0))
    assert quality_gate(summary(f1=0.995), summary(f1=1.0)) == []
    codes = {check["code"] for check in gate_checks(summary(), summary())}
    assert {"FALSE_ALERTS", "PRECISION", "KIND_RECALL", "F1_NOT_WORSE"} <= codes


def test_real_false_alerts_need_enough_real_hours() -> None:
    # Vài giờ dữ liệu thật: 1 lần báo nhầm đã thành ~2 lần/ngày, không được chặn train lại.
    few = summary(real=1.85, real_hours=13)
    assert quality_gate(few, None) == []
    assert "REAL_FALSE_ALERTS" not in {check["code"] for check in gate_checks(few, None)}
    # Đủ 7 ngày giờ thật thì tiêu chí được áp dụng.
    enough = summary(real=0.2, real_hours=MIN_REAL_EVALUATED_HOURS)
    assert quality_gate(enough, None)


def test_retrain_fails_without_activating_when_telemetry_cannot_be_read(tmp_path: Path) -> None:
    def broken_loader(**_kwargs: object) -> list[dict]:
        raise ConnectionError("MongoDB timeout")

    registry = ModelRegistry(tmp_path, BUNDLED_MODELS_DIR)
    service = AnomalyDetectionService()
    previous = service.model_version
    manager = RetrainJobManager(registry, service, telemetry_loader=broken_loader)

    manager.start("admin")
    job = wait_for(manager)

    assert job["status"] == FAILED, job
    assert "MongoDB timeout" in job["message"]
    assert service.model_version == previous
    assert registry.active_version() is None
    assert registry.list_versions() == []


def test_retrain_requires_model_store(tmp_path: Path) -> None:
    manager = RetrainJobManager(ModelRegistry(None, BUNDLED_MODELS_DIR), AnomalyDetectionService())
    with pytest.raises(RetrainUnavailableError):
        manager.start("admin")


def test_retrain_trains_evaluates_and_activates_new_model(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path, BUNDLED_MODELS_DIR)
    # Service đang chạy chưa có model hợp lệ, nên chỉ áp dụng ngưỡng tuyệt đối của cổng chất lượng.
    service = AnomalyDetectionService(models_dir=tmp_path / "missing")
    manager = RetrainJobManager(
        registry, service, normal_generator=generate_normal, anomaly_generator=evaluation_anomalies
    )

    started = manager.start("admin@ktx")
    with pytest.raises(RetrainAlreadyRunningError):
        manager.start("admin@ktx")
    job = wait_for(manager)

    assert job["status"] == ACTIVATED, job
    assert job["requestedBy"] == "admin@ktx"
    assert job["data"]["samples"] == len(generate_normal())
    assert job["data"]["rooms"] == 27
    assert job["data"]["bySource"] == {"SYNTHETIC": len(generate_normal())}
    assert job["config"]["n_estimators"] == 200
    assert set(job["metrics"]["candidate"]["kindRecall"]) == {
        "NIGHT_LEAK",
        "OVERLOAD",
        "PIPE_BURST",
        "RUNNING_TOILET",
        "SENSOR_STUCK",
        "UNREGISTERED_OCCUPANCY",
        "VOLTAGE_DROP",
    }
    assert all(check["passed"] for check in job["gateChecks"])
    assert job["durationSeconds"] is not None
    # Model áp dụng là bản train trên 100% dữ liệu.
    manifest = registry.manifest(registry.version_dir(job["candidateVersion"]))
    assert manifest["training_mode"] == "full"
    # Hồ sơ lượt train được lưu vào lịch sử, kèm báo cáo đánh giá đầy đủ.
    history = registry.list_jobs()
    assert history[0]["id"] == started["id"]
    assert registry.get_job(started["id"])["evaluation"]["candidate"]["overall"]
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
    assert any(not check["passed"] for check in job["gateChecks"])
    assert registry.get_job(job["id"])["status"] == REJECTED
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


@pytest.mark.asyncio
async def test_training_history_endpoints() -> None:
    app = create_app(Settings(_env_file=None, app_env="test", service_auth_enabled=False))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        jobs = await client.post("/api/sdms/v1/anomaly/models/jobs", json={"limit": 5})
        missing = await client.post("/api/sdms/v1/anomaly/models/jobs/details", json={"id": "x"})

    assert jobs.status_code == 200
    assert isinstance(jobs.json(), list)
    assert all("evaluation" not in job for job in jobs.json())
    assert missing.status_code == 404
