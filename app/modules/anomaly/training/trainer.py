"""Train Isolation Forest điện và nước trên dữ liệu bình thường nhiều phòng, nhiều nguồn.

Hai chế độ (``mode``):

- ``split`` (dùng để chọn cấu hình và đo chỉ số): chia theo thời gian trong từng chuỗi thiết bị
  70% train, 10% hiệu chỉnh ngưỡng, 20% test. Chuỗi ``split=holdout`` không vào train.
- ``full`` (model dùng thật): train trên **100%** dữ liệu bình thường của mọi nguồn. Ngưỡng điểm
  rủi ro được hiệu chỉnh bằng đánh giá chéo theo thời gian (``CV_FOLDS`` lát cắt liên tiếp mỗi
  chuỗi): mỗi model con train trên các lát còn lại và chấm lát bị bỏ ra, phân vị lấy trên điểm
  của các giờ mà model con chưa thấy, nên ngưỡng không lạc quan dù model cuối đã thấy mọi giờ.

Tham số ``contamination`` của Isolation Forest chỉ dời ``decision_function`` một hằng số; vì điểm
rủi ro được hiệu chỉnh theo phân vị nên nó không ảnh hưởng kết quả và được giữ cố định.
"""

import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
import sklearn  # type: ignore[import-untyped]
from sklearn.ensemble import IsolationForest  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import RobustScaler  # type: ignore[import-untyped]

from app.modules.anomaly.feature_builder import (
    ELECTRICITY_FEATURE_NAMES,
    WATER_FEATURE_NAMES,
    OccupancyBaseline,
    build_feature_vectors,
)
from app.modules.anomaly.training.dataset import group_by_series, iter_requests
from app.modules.anomaly.training.profile import PROFILE_VERSION

logger = logging.getLogger(__name__)

MANIFEST_FILE = "model_manifest.json"
TRAIN_FRACTION = 0.70
CALIBRATION_FRACTION = 0.10
RANDOM_SEED = 42
CONTAMINATION = 0.01
CV_FOLDS = 5
# Giá trị thô lớn nhất từng thấy theo số người; vượt quá là ngoài phạm vi dữ liệu bình thường.
RANGE_FIELDS = {
    "electricity": ("consumptionKwh", "peakPowerW"),
    "water": ("consumptionLiters", "peakFlowRateLpm"),
}
MODES = ("split", "full")


@dataclass(frozen=True)
class TrainConfig:
    """Tham số train; lưu nguyên vào manifest và lịch sử train."""

    n_estimators: int = 200
    max_samples: int | str = "auto"
    max_features: float = 1.0
    # Biên an toàn (log) cộng vào tỷ lệ 24h lớn nhất từng thấy của dữ liệu bình thường mỗi nhóm.
    band_margin: float = 0.25
    # Số lần lặp mẫu dữ liệu thật trong tập train (dữ liệu thật ít hơn mô phỏng rất nhiều).
    real_weight: int = 1
    seed: int = RANDOM_SEED

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "TrainConfig":
        if not data:
            return cls()
        names = cls.__dataclass_fields__.keys()
        return cls(**{key: value for key, value in data.items() if key in names})


# Giữ tên cũ cho mã bên ngoài đã import hằng số này.
BAND_MARGIN = TrainConfig.band_margin


class InsufficientTrainingDataError(ValueError):
    """Dữ liệu không đủ phòng/nhóm số người để train model dùng chung."""


def calculate_sha256(filepath: Path) -> str:
    sha = hashlib.sha256()
    with open(filepath, "rb") as file:
        while chunk := file.read(8192):
            sha.update(chunk)
    return sha.hexdigest()


def split_room(room_samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Mốc chia theo thời gian của một chuỗi; holdout thì toàn bộ là test."""
    if room_samples[0].get("split") == "holdout":
        return {
            "holdout": True,
            "calibrationStart": None,
            "testStart": room_samples[0]["timestamp"],
        }
    count = len(room_samples)
    calibration_index = int(count * TRAIN_FRACTION)
    test_index = int(count * (TRAIN_FRACTION + CALIBRATION_FRACTION))
    return {
        "holdout": False,
        "calibrationStart": room_samples[calibration_index]["timestamp"],
        "testStart": room_samples[min(test_index, count - 1)]["timestamp"],
    }


def partition(timestamp: str, split: dict[str, Any]) -> str:
    if split.get("mode") == "full":
        return "train"
    if split["holdout"] or timestamp >= split["testStart"]:
        return "test"
    if timestamp >= split["calibrationStart"]:
        return "calibration"
    return "train"


def full_split() -> dict[str, Any]:
    return {"mode": "full", "holdout": False, "calibrationStart": None, "testStart": None}


def learn_baseline(
    groups: dict[str, list[dict[str, Any]]], splits: dict[str, Any]
) -> OccupancyBaseline:
    """Trung bình kWh và lít mỗi giờ theo số người cư trú, chỉ dùng phần train."""
    kwh: dict[int, list[float]] = {}
    liters: dict[int, list[float]] = {}
    for key, room_samples in groups.items():
        split = splits[key]
        for sample in room_samples:
            if partition(sample["timestamp"], split) == "train":
                occupants = sample["occupantsCount"]
                kwh.setdefault(occupants, []).append(sample["reading"]["consumptionKwh"])
                liters.setdefault(occupants, []).append(sample["reading"]["consumptionLiters"])
    return OccupancyBaseline(
        {n: float(np.mean(values)) for n, values in kwh.items()},
        {n: float(np.mean(values)) for n, values in liters.items()},
    )


def quantiles(scores: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(scores)),
        "p001": float(np.quantile(scores, 0.001)),
        "p01": float(np.quantile(scores, 0.01)),
        "p05": float(np.quantile(scores, 0.05)),
        "p50": float(np.quantile(scores, 0.50)),
    }


def new_model(config: TrainConfig | None = None) -> Pipeline:
    config = config or TrainConfig()
    return Pipeline(
        [
            ("scaler", RobustScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=config.n_estimators,
                    max_samples=config.max_samples,
                    max_features=config.max_features,
                    contamination=CONTAMINATION,
                    random_state=config.seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _source_of(sample: dict[str, Any]) -> str:
    return str(sample.get("source") or sample.get("dataSource") or "UNKNOWN")


# Hàm tạo model cho một loại (``"electricity"``/``"water"``); model phải có ``fit`` và
# ``decision_function`` (lớn = bình thường). Dùng để so sánh thuật toán khác trên cùng pipeline.
ModelFactory = Callable[[str], Any]


def _fit(
    config: TrainConfig,
    rows: np.ndarray,
    weights: np.ndarray,
    kind: str = "",
    model_factory: ModelFactory | None = None,
) -> Any:
    """Fit trên ``rows``; mẫu có trọng số > 1 (dữ liệu thật) được lặp lại."""
    repeated = np.repeat(rows, weights, axis=0) if np.any(weights > 1) else rows
    model = model_factory(kind) if model_factory is not None else new_model(config)
    model.fit(repeated)
    return model


def train_models(
    samples: list[dict[str, Any]],
    output_dir: Path,
    model_version: str,
    config: TrainConfig | None = None,
    mode: str = "split",
    model_factory: ModelFactory | None = None,
) -> dict[str, Any]:
    """Train và ghi model + manifest vào ``output_dir``; trả về manifest.

    ``model_factory`` (mặc định: Isolation Forest theo ``config``) cho phép thay thuật toán mà vẫn
    giữ nguyên đặc trưng, cách chia dữ liệu, hiệu chỉnh phân vị và manifest.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    config = config or TrainConfig()
    samples = [sample for sample in samples if not sample.get("is_anomaly", False)]
    if not samples:
        raise InsufficientTrainingDataError("Không có dữ liệu bình thường để train")
    groups = group_by_series(samples)
    if mode == "full":
        splits = {key: full_split() for key in groups}
    else:
        splits = {key: split_room(items) for key, items in groups.items()}
    baseline = learn_baseline(groups, splits)

    parts: list[str] = []
    folds: list[int] = []
    weights: list[int] = []
    vectors: tuple[list[np.ndarray], list[np.ndarray]] = ([], [])
    band_ratios: dict[str, dict[int, list[float]]] = {"electricity": {}, "water": {}}
    observed_max: dict[str, dict[int, dict[str, float]]] = {"electricity": {}, "water": {}}
    coverage: Counter[int] = Counter()
    source_hours: Counter[str] = Counter()
    for key, room_samples in groups.items():
        split = splits[key]
        count = len(room_samples)
        for index, (sample, request) in enumerate(iter_requests(room_samples)):
            part = partition(sample["timestamp"], split)
            if part == "test":
                continue
            occupants = sample["occupantsCount"]
            elec_vec, water_vec, stats = build_feature_vectors(
                request.reading, request.history, request.masterContext, baseline
            )
            for kind, fields in RANGE_FIELDS.items():
                by_n = observed_max[kind].setdefault(occupants, {})
                for name in fields:
                    by_n[name] = max(by_n.get(name, 0.0), float(sample["reading"][name]))
            if len(request.history) >= 23:
                band_ratios["electricity"].setdefault(occupants, []).append(
                    stats["elec_24h_log_ratio"]
                )
                band_ratios["water"].setdefault(occupants, []).append(stats["water_24h_log_ratio"])
            vectors[0].append(elec_vec)
            vectors[1].append(water_vec)
            parts.append(part)
            # Lát thời gian liên tiếp trong chuỗi cho đánh giá chéo (chế độ full).
            folds.append(min(CV_FOLDS - 1, index * CV_FOLDS // count))
            weights.append(config.real_weight if _source_of(sample) == "REAL" else 1)
            if part == "train":
                coverage[occupants] += 1
                source_hours[_source_of(sample)] += 1

    train_rooms = {
        groups[key][0]["room_code"] for key, split in splits.items() if not split["holdout"]
    }
    occupancies = set(coverage)
    if len(train_rooms) < 2 or len(occupancies) < 3:
        raise InsufficientTrainingDataError(
            "Cần ít nhất 2 phòng và 3 nhóm số người cư trú để train model dùng chung"
        )
    if 0 not in occupancies:
        logger.warning("No empty-room samples; empty rooms will be out of distribution")

    part_array = np.array(parts)
    fold_array = np.array(folds)
    weight_array = np.array(weights, dtype=int)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    calibration = {}
    calibration_count = 0
    for kind, column, names in (
        ("electricity", 0, ELECTRICITY_FEATURE_NAMES),
        ("water", 1, WATER_FEATURE_NAMES),
    ):
        matrix = np.array(vectors[column], dtype=np.float32)
        if mode == "full":
            # Đánh giá chéo theo thời gian để hiệu chỉnh ngưỡng trên giờ model chưa thấy.
            held_out_scores = []
            for fold in range(CV_FOLDS):
                inside = fold_array != fold
                fold_model = _fit(config, matrix[inside], weight_array[inside], kind, model_factory)
                held_out_scores.append(fold_model.decision_function(matrix[~inside]))
            scores = np.concatenate(held_out_scores)
            model = _fit(config, matrix, weight_array, kind, model_factory)
        else:
            train_mask = part_array == "train"
            model = _fit(config, matrix[train_mask], weight_array[train_mask], kind, model_factory)
            scores = model.decision_function(matrix[part_array == "calibration"])
        logger.info("Trained %s Isolation Forest (%s) on %s rows", kind, mode, matrix.shape)
        calibration[kind] = quantiles(scores)
        calibration_count = int(scores.shape[0])
        path = output_dir / f"isolation_forest_{kind}.joblib"
        joblib.dump(model, path)
        artifacts[f"isolation_forest_{kind}"] = {
            "file": path.name,
            "sha256": calculate_sha256(path),
            "input_dim": len(names),
        }

    timestamps = sorted(sample["timestamp"] for sample in samples)
    manifest = {
        "model_version": model_version,
        "created_at": datetime.now(UTC).isoformat(),
        "profile_version": PROFILE_VERSION,
        "random_seed": config.seed,
        "training_mode": mode,
        "train_config": config.to_dict(),
        "library_versions": {
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "contamination": CONTAMINATION,
        "train_samples_count": int(np.sum(part_array == "train")),
        "calibration_samples_count": calibration_count,
        "features": {"electricity": ELECTRICITY_FEATURE_NAMES, "water": WATER_FEATURE_NAMES},
        "calibration": calibration,
        "baseline": baseline.to_manifest(),
        "observed_max": {
            kind: {str(n): values for n, values in sorted(by_n.items())}
            for kind, by_n in observed_max.items()
        },
        "baseline_band": {
            kind: {
                str(n): round(float(np.max(values)) + config.band_margin, 4)
                for n, values in sorted(by_n.items())
            }
            for kind, by_n in band_ratios.items()
        },
        "dataset": {
            "rooms": len({items[0]["room_code"] for items in groups.values()}),
            "series": len(groups),
            "samples_by_source": dict(Counter(_source_of(sample) for sample in samples)),
            "train_hours_by_source": dict(source_hours),
            "train_samples_by_occupancy": {
                str(occupants): count for occupants, count in sorted(coverage.items())
            },
            "time_range": {"from": timestamps[0], "to": timestamps[-1]},
            "splits": splits,
        },
        "artifacts": artifacts,
    }
    (output_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
