"""Mô tả "model hoạt động thế nào", lấy thẳng từ hằng số trong code để giao diện luôn khớp thực tế.

``ModelMethodology`` cũng là nơi duy nhất định nghĩa lưới cấu hình mà
``scripts/train_best_model.py`` dò, nên tài liệu trên giao diện và quy trình train không thể
lệch nhau.
"""

from typing import Any, ClassVar

from app.modules.anomaly.feature_builder import ELECTRICITY_FEATURE_NAMES, WATER_FEATURE_NAMES
from app.modules.anomaly.service import ANOMALY_THRESHOLD, CALIBRATION_RISKS, RANGE_MARGIN
from app.modules.anomaly.training import jobs, telemetry_data, trainer
from app.modules.anomaly.training.dataset import HISTORY_HOURS
from app.modules.anomaly.training.evaluation_sets import (
    INDEPENDENT_SEED,
    SELECTION_SEED,
    EvaluationSetBuilder,
)
from app.modules.anomaly.training.metrics import POST_EVENT_HOURS
from app.modules.anomaly.training.synthetic import (
    ANOMALY_TOTAL_DAYS,
    ANOMALY_WARMUP_DAYS,
    MILD_KINDS,
    NORMAL_DAYS,
    OCCUPANCY_GROUPS,
    SCENARIOS,
)


class ModelMethodology:
    """Cách model chấm điểm, dữ liệu train, quy trình train/chọn cấu hình, cách test và cổng."""

    # Lưới cấu hình dò ở vòng 1, rồi top cấu hình được kiểm tra độ ổn định ở vòng 2.
    SEARCH_GRID: ClassVar[dict[str, tuple[Any, ...]]] = {
        "n_estimators": (200, 400),
        "max_samples": ("auto", 512, 1024),
        "max_features": (1.0, 0.8),
        "band_margin": (0.20, 0.25, 0.30),
        "real_weight": (1, 3),
    }
    QUICK_GRID: ClassVar[dict[str, tuple[Any, ...]]] = {
        "n_estimators": (200,),
        "max_samples": ("auto", 1024),
        "max_features": (1.0,),
        "band_margin": (0.25,),
        "real_weight": (1, 3),
    }
    STABILITY_SEEDS: ClassVar[tuple[int, ...]] = (42, 7, 13, 21, 99)
    TOP_FOR_STABILITY = 5
    MAX_F1_STD = 0.03
    EVENTS_PER_KIND = 24
    SYNTHETIC_ROOMS_PER_OCCUPANCY = 3

    @classmethod
    def grid_size(cls, grid: dict[str, tuple[Any, ...]] | None = None) -> int:
        size = 1
        for values in (grid or cls.SEARCH_GRID).values():
            size *= len(values)
        return size

    def describe(self) -> dict[str, Any]:
        return {
            "scoring": self._scoring(),
            "data": self._data(),
            "training": self._training(),
            "evaluation": self._evaluation(),
            "gate": self._gate(),
        }

    @staticmethod
    def _scoring() -> dict[str, Any]:
        return {
            "threshold": ANOMALY_THRESHOLD,
            "historyHours": HISTORY_HOURS,
            "calibrationRisks": CALIBRATION_RISKS,
            "rangeMargin": RANGE_MARGIN,
            "features": {"electricity": ELECTRICITY_FEATURE_NAMES, "water": WATER_FEATURE_NAMES},
        }

    def _data(self) -> dict[str, Any]:
        return {
            "sources": [
                telemetry_data.SOURCE_SYNTHETIC,
                telemetry_data.SOURCE_IOT_SIMULATED,
                telemetry_data.SOURCE_REAL,
            ],
            "syntheticRooms": len(OCCUPANCY_GROUPS) * self.SYNTHETIC_ROOMS_PER_OCCUPANCY,
            "syntheticDays": NORMAL_DAYS,
            "incidentRisk": telemetry_data.INCIDENT_RISK,
            "incidentPaddingHours": telemetry_data.INCIDENT_PADDING_HOURS,
        }

    def _training(self) -> dict[str, Any]:
        return {
            "trainFraction": trainer.TRAIN_FRACTION,
            "calibrationFraction": trainer.CALIBRATION_FRACTION,
            "testFraction": round(1 - trainer.TRAIN_FRACTION - trainer.CALIBRATION_FRACTION, 2),
            "cvFolds": trainer.CV_FOLDS,
            "grid": {name: list(values) for name, values in self.SEARCH_GRID.items()},
            "gridSize": self.grid_size(),
            "topForStability": self.TOP_FOR_STABILITY,
            "stabilitySeeds": list(self.STABILITY_SEEDS),
            "maxF1Std": self.MAX_F1_STD,
        }

    def _evaluation(self) -> dict[str, Any]:
        builder = EvaluationSetBuilder
        return {
            "selectionSeed": SELECTION_SEED,
            "independentSeed": INDEPENDENT_SEED,
            "eventsPerKind": self.EVENTS_PER_KIND,
            "kinds": [kind for kind, _ in SCENARIOS] + list(MILD_KINDS),
            "mildKinds": list(MILD_KINDS),
            "scenarioDays": ANOMALY_TOTAL_DAYS,
            "scenarioWarmupDays": ANOMALY_WARMUP_DAYS,
            "postEventIgnoredHours": POST_EVENT_HOURS,
            "independentRooms": len(OCCUPANCY_GROUPS) * builder.INDEPENDENT_ROOMS_PER_OCCUPANCY,
            "independentDays": builder.INDEPENDENT_DAYS,
            "independentWarmupDays": builder.INDEPENDENT_WARMUP_DAYS,
        }

    @staticmethod
    def _gate() -> dict[str, Any]:
        return {
            "maxFalseAlertsPerRoomDay": jobs.MAX_FALSE_ALERTS_PER_ROOM_DAY,
            "minPrecision": jobs.MIN_PRECISION,
            "minKindRecall": jobs.MIN_KIND_RECALL,
            "maxMedianDelayHours": jobs.MAX_MEDIAN_DELAY_HOURS,
            "maxNewRoomFalseAlertsPerRoomDay": jobs.MAX_NEW_ROOM_FALSE_ALERTS_PER_ROOM_DAY,
            "maxRealFalseAlertsPerDay": jobs.MAX_REAL_FALSE_ALERTS_PER_DAY,
            "minRealEvaluatedHours": jobs.MIN_REAL_EVALUATED_HOURS,
            "compareTolerance": jobs.COMPARE_TOLERANCE,
        }
