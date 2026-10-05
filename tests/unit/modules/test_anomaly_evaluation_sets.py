"""Tập test trên giao diện: xuất/đọc file, chấm từng phòng, phương pháp, API."""

from datetime import timedelta

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.settings import Settings
from app.main import create_app
from app.modules.anomaly.service import AnomalyDetectionService
from app.modules.anomaly.training import trainer
from app.modules.anomaly.training.evaluation_sets import (
    EvaluationSetBuilder,
    EvaluationSetCatalog,
    EvaluationSetNotFoundError,
    EvaluationSetRepository,
    SeriesScorer,
)
from app.modules.anomaly.training.methodology import ModelMethodology
from app.modules.anomaly.training.profile import for_hour
from app.modules.anomaly.training.synthetic import (
    NORMAL_START,
    build_sample,
    generate_evaluation_anomalies,
)

SCENARIO_SET = EvaluationSetCatalog.SCENARIOS_A.name


def small_normal() -> list[dict]:
    samples = []
    for room, building, split in (("A101", "A", "train"), ("C101", "C", "holdout")):
        for hour in range(10 * 24):
            end = NORMAL_START + timedelta(hours=hour + 1)
            samples.append(
                build_sample(room, 0, end, for_hour(room, building, 0, end), "BASELINE_V2", split)
            )
    return samples


def small_scenarios(seed: int) -> list[dict]:
    return generate_evaluation_anomalies(seed=seed, events_per_kind=1, include_mild=False)


@pytest.fixture(scope="module")
def repository(tmp_path_factory: pytest.TempPathFactory) -> EvaluationSetRepository:
    repo = EvaluationSetRepository(tmp_path_factory.mktemp("evaluation_sets"))
    repo.export(EvaluationSetBuilder(scenario_generator=small_scenarios).build(small_normal()))
    return repo


def test_export_writes_every_set_with_room_index(repository: EvaluationSetRepository) -> None:
    manifest = repository.manifest()
    assert manifest is not None
    assert list(manifest["sets"]) == EvaluationSetCatalog.names()
    normal = manifest["sets"][EvaluationSetCatalog.NORMAL_SPLIT.name]
    # Tòa C (holdout) vào test toàn bộ, A101 chỉ phần cuối theo thời gian.
    held_out = 240 - int(240 * (trainer.TRAIN_FRACTION + trainer.CALIBRATION_FRACTION))
    assert normal["hours"] == 240 + held_out
    scenarios = manifest["sets"][SCENARIO_SET]
    assert scenarios["rooms"] == 7 and sum(scenarios["eventsByKind"].values()) == 7
    assert all(item["anomalyType"] for item in scenarios["series"])
    independent = manifest["sets"][EvaluationSetCatalog.INDEPENDENT_NORMAL.name]
    assert independent["rooms"] == 18
    # Chấm từ giờ kết thúc đúng mốc 7 ngày trở đi: 14 ngày + 1 giờ mỗi phòng.
    assert independent["evaluatedHours"] == 18 * (14 * 24 + 1)


def test_read_series_returns_only_that_room(repository: EvaluationSetRepository) -> None:
    manifest = repository.manifest()
    assert manifest is not None
    room = manifest["sets"][SCENARIO_SET]["series"][0]["room"]
    series = repository.read_series(SCENARIO_SET, room)
    assert series and {sample["room_code"] for sample in series} == {room}
    with pytest.raises(EvaluationSetNotFoundError):
        repository.read_series(SCENARIO_SET, "NOPE")
    with pytest.raises(EvaluationSetNotFoundError):
        repository.read_series("unknown_set", room)


def test_series_scorer_reports_detection_and_false_alerts(
    repository: EvaluationSetRepository,
) -> None:
    manifest = repository.manifest()
    assert manifest is not None
    overload = next(
        item
        for item in manifest["sets"][SCENARIO_SET]["series"]
        if item["anomalyType"] == "OVERLOAD"
    )
    series = repository.read_series(SCENARIO_SET, overload["room"])
    scored = SeriesScorer(AnomalyDetectionService()).score(series)

    assert len(scored["rows"]) == len(series)
    summary = scored["summary"]
    assert summary["anomalousHours"] == overload["anomalousHours"]
    assert summary["detected"] is True and summary["delayHours"] == 0
    assert summary["normalHours"] > 0
    assert all(0.0 <= row["risk"] <= 1.0 for row in scored["rows"])


def test_methodology_matches_code_constants() -> None:
    info = ModelMethodology().describe()
    assert info["training"]["gridSize"] == ModelMethodology.grid_size() == 72
    assert info["scoring"]["threshold"] == 0.70
    assert info["gate"]["minRealEvaluatedHours"] == 168
    assert info["evaluation"]["independentRooms"] == 18
    assert info["data"]["syntheticRooms"] == 27


@pytest.mark.asyncio
async def test_evaluation_set_and_methodology_endpoints() -> None:
    app = create_app(Settings(_env_file=None, app_env="test", service_auth_enabled=False))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        info = await client.post("/api/sdms/v1/anomaly/models/methodology")
        sets = await client.post("/api/sdms/v1/anomaly/models/test-sets")
        bad_set = await client.post(
            "/api/sdms/v1/anomaly/models/test-sets/download", json={"set": "../x"}
        )
        assert info.status_code == 200
        assert bad_set.status_code == 422
        # Tập test đóng gói kèm repo (scripts/iot/export_test_data.py).
        assert sets.status_code == 200
        room = sets.json()["sets"][SCENARIO_SET]["series"][0]["room"]
        series = await client.post(
            "/api/sdms/v1/anomaly/models/test-sets/series",
            json={"set": SCENARIO_SET, "room": room},
        )
        download = await client.post(
            "/api/sdms/v1/anomaly/models/test-sets/download", json={"set": SCENARIO_SET}
        )

    assert series.status_code == 200 and series.json()["rows"]
    assert download.status_code == 200
    assert download.headers["content-type"] == "application/gzip"
