from pathlib import Path
from typing import Any

import pytest

from app.modules.anomaly.training.evaluation_stamp import EvaluationModelCheck
from app.modules.anomaly.training.reevaluation import (
    AUTO_REQUESTER,
    RUNNING,
    ModelReevaluator,
    ReevaluationAlreadyRunningError,
)


class FakeService:
    models_verified = True
    models_dir = Path("models")
    model_version = "v-test"


class FakeRegistry:
    def __init__(
        self, evaluation: dict[str, Any] | None, check: EvaluationModelCheck | None
    ) -> None:
        self._result = (evaluation, check)

    def checked_evaluation(self, _models_dir: Path) -> Any:
        return self._result


def _reevaluator(evaluation: dict[str, Any] | None, check: EvaluationModelCheck | None) -> Any:
    reevaluator = ModelReevaluator(FakeRegistry(evaluation, check), FakeService(), 0)  # type: ignore[arg-type]
    started: list[Any] = []
    reevaluator._run = started.append  # type: ignore[method-assign]
    return reevaluator, started


WITH_CHARTS = {"report": {"charts": {"rocCurve": {}}}}


@pytest.mark.parametrize(
    ("evaluation", "check", "expected"),
    [
        (WITH_CHARTS, EvaluationModelCheck.MATCH, False),
        ({"report": {"overall": {}}}, EvaluationModelCheck.MATCH, True),
        (WITH_CHARTS, EvaluationModelCheck.UNSTAMPED, True),
        (None, EvaluationModelCheck.MISMATCH, True),
        (None, None, True),
    ],
)
def test_needs_refresh(
    evaluation: dict[str, Any] | None, check: EvaluationModelCheck | None, expected: bool
) -> None:
    reevaluator, _ = _reevaluator(evaluation, check)
    assert reevaluator.needs_refresh() is expected


def test_startup_refresh_runs_once_for_incomplete_report() -> None:
    reevaluator, started = _reevaluator({"report": {}}, EvaluationModelCheck.UNSTAMPED)

    assert reevaluator.ensure_current_report() is True
    job = reevaluator.current_job()
    assert job["status"] == RUNNING
    assert job["requestedBy"] == AUTO_REQUESTER
    assert job["modelVersion"] == "v-test"
    with pytest.raises(ReevaluationAlreadyRunningError):
        reevaluator.start("admin")


def test_startup_refresh_skips_complete_report() -> None:
    reevaluator, started = _reevaluator(WITH_CHARTS, EvaluationModelCheck.MATCH)

    assert reevaluator.ensure_current_report() is False
    assert reevaluator.current_job() is None
