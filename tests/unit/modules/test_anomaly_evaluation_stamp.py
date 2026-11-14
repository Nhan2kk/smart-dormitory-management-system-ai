"""Báo cáo đánh giá chỉ được dùng khi khớp đúng các file model đang chạy."""

import json
import shutil
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.settings import Settings
from app.main import create_app
from app.modules.anomaly.service import BUNDLED_MODELS_DIR
from app.modules.anomaly.training.evaluation_stamp import (
    STAMP_KEY,
    EvaluationModelCheck,
    EvaluationStamp,
)
from app.modules.anomaly.training.registry import EVALUATION_FILE, ModelRegistry
from app.modules.anomaly.training.trainer import MANIFEST_FILE

EVALUATION = {"summary": {"precision": 0.9}, "report": {"modelVersion": "v-test"}}


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    shutil.copy2(BUNDLED_MODELS_DIR / MANIFEST_FILE, tmp_path / MANIFEST_FILE)
    return tmp_path


def _change_artifact_hash(models_dir: Path) -> None:
    manifest = json.loads((models_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    manifest["artifacts"]["isolation_forest_water"]["sha256"] = "0" * 64
    (models_dir / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")


def test_written_evaluation_matches_its_model(models_dir: Path) -> None:
    ModelRegistry.write_evaluation(models_dir, EVALUATION)
    stored = json.loads((models_dir / EVALUATION_FILE).read_text(encoding="utf-8"))

    assert stored["summary"] == EVALUATION["summary"]
    assert stored["evaluatedAt"]
    assert EvaluationStamp.check(stored, models_dir) == EvaluationModelCheck.MATCH


def test_evaluation_of_replaced_model_is_rejected(models_dir: Path) -> None:
    ModelRegistry.write_evaluation(models_dir, EVALUATION)
    _change_artifact_hash(models_dir)
    registry = ModelRegistry(None, models_dir)

    evaluation, check = registry.checked_evaluation(models_dir)

    assert check == EvaluationModelCheck.MISMATCH
    assert evaluation is None


def test_legacy_evaluation_without_stamp_is_flagged(models_dir: Path) -> None:
    (models_dir / EVALUATION_FILE).write_text(json.dumps(EVALUATION), encoding="utf-8")

    evaluation, check = ModelRegistry(None, models_dir).checked_evaluation(models_dir)

    assert check == EvaluationModelCheck.UNSTAMPED
    assert evaluation == EVALUATION


def test_bundled_evaluation_belongs_to_bundled_model() -> None:
    """``evaluation.json`` đóng gói cùng image phải được tính trên đúng model đóng gói."""
    stored = json.loads((BUNDLED_MODELS_DIR / EVALUATION_FILE).read_text(encoding="utf-8"))

    assert STAMP_KEY in stored, "chạy lại scripts/iot/plot_evaluation.py để gắn dấu vân tay"
    assert EvaluationStamp.check(stored, BUNDLED_MODELS_DIR) == EvaluationModelCheck.MATCH
    assert stored["report"]["charts"]["rocCurve"]["ml"]["points"]


@pytest.mark.asyncio
async def test_evaluation_endpoint_reports_model_check() -> None:
    app = create_app(Settings(_env_file=None, app_env="test", service_auth_enabled=False))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/sdms/v1/anomaly/models/evaluation")

    assert response.status_code == 200
    body = response.json()
    assert body["modelCheck"] == EvaluationModelCheck.MATCH
    assert body["evaluatedModel"]["modelVersion"] == body["modelVersion"]
    assert body["report"]["charts"]["thresholdSweep"]
