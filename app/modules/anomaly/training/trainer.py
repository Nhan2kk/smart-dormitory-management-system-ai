"""Train Isolation Forest điện và nước trên dữ liệu bình thường nhiều phòng.

- Chia theo thời gian trong từng (phòng, nguồn): 70% train, 10% hiệu chỉnh ngưỡng, 20% test.
  Phòng ``split=holdout`` không vào train, dùng toàn bộ để test khả năng áp dụng phòng mới.
- Ngưỡng rủi ro được hiệu chỉnh theo phân vị decision_function trên tập hiệu chỉnh và ghi vào
  ``model_manifest.json`` cùng checksum, feature, mức nền, dải bình thường và mốc chia dữ liệu.
"""

import hashlib
import json
import logging
from collections import Counter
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
from app.modules.anomaly.training.dataset import group_by_room, iter_requests
from app.modules.anomaly.training.profile import PROFILE_VERSION

logger = logging.getLogger(__name__)

MANIFEST_FILE = "model_manifest.json"
TRAIN_FRACTION = 0.70
CALIBRATION_FRACTION = 0.10
RANDOM_SEED = 42
# Biên an toàn (log) cộng vào tỷ lệ 24h lớn nhất từng thấy của dữ liệu bình thường mỗi nhóm.
BAND_MARGIN = 0.25
# Giá trị thô lớn nhất từng thấy theo số người; vượt quá là ngoài phạm vi dữ liệu bình thường.
RANGE_FIELDS = {
    "electricity": ("consumptionKwh", "peakPowerW"),
    "water": ("consumptionLiters", "peakFlowRateLpm"),
}


class InsufficientTrainingDataError(ValueError):
    """Dữ liệu không đủ phòng/nhóm số người để train model dùng chung."""


def calculate_sha256(filepath: Path) -> str:
    sha = hashlib.sha256()
    with open(filepath, "rb") as file:
        while chunk := file.read(8192):
            sha.update(chunk)
    return sha.hexdigest()


def split_room(room_samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Mốc chia theo thời gian của một phòng; holdout thì toàn bộ là test."""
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
        "testStart": room_samples[test_index]["timestamp"],
    }


def partition(timestamp: str, split: dict[str, Any]) -> str:
    if split["holdout"] or timestamp >= split["testStart"]:
        return "test"
    if timestamp >= split["calibrationStart"]:
        return "calibration"
    return "train"


def learn_baseline(
    groups: dict[Any, list[dict[str, Any]]], splits: dict[str, Any]
) -> OccupancyBaseline:
    """Trung bình kWh và lít mỗi giờ theo số người cư trú, chỉ dùng phần train."""
    kwh: dict[int, list[float]] = {}
    liters: dict[int, list[float]] = {}
    for (room_code, data_source), room_samples in groups.items():
        split = splits[f"{room_code}|{data_source}"]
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


def new_model() -> Pipeline:
    return Pipeline(
        [
            ("scaler", RobustScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=200,
                    max_samples="auto",
                    contamination=0.01,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_models(
    samples: list[dict[str, Any]], output_dir: Path, model_version: str
) -> dict[str, Any]:
    """Train và ghi model + manifest vào ``output_dir``; trả về manifest."""
    samples = [sample for sample in samples if not sample.get("is_anomaly", False)]
    if not samples:
        raise InsufficientTrainingDataError("Không có dữ liệu bình thường để train")
    groups = group_by_room(samples)
    splits = {f"{room}|{source}": split_room(items) for (room, source), items in groups.items()}
    baseline = learn_baseline(groups, splits)

    vectors: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {
        "train": ([], []),
        "calibration": ([], []),
    }
    band_ratios: dict[str, dict[int, list[float]]] = {"electricity": {}, "water": {}}
    observed_max: dict[str, dict[int, dict[str, float]]] = {"electricity": {}, "water": {}}
    coverage: Counter[tuple[str, int]] = Counter()
    for (room_code, data_source), room_samples in groups.items():
        split = splits[f"{room_code}|{data_source}"]
        for sample, request in iter_requests(room_samples):
            part = partition(sample["timestamp"], split)
            if part == "test":
                continue
            occupants = sample["occupantsCount"]
            elec_vec, water_vec, stats = build_feature_vectors(
                request.reading, request.history, request.masterContext, baseline
            )
            for kind, fields in RANGE_FIELDS.items():
                by_n = observed_max[kind].setdefault(occupants, {})
                for field in fields:
                    by_n[field] = max(by_n.get(field, 0.0), float(sample["reading"][field]))
            if len(request.history) >= 23:
                band_ratios["electricity"].setdefault(occupants, []).append(
                    stats["elec_24h_log_ratio"]
                )
                band_ratios["water"].setdefault(occupants, []).append(stats["water_24h_log_ratio"])
            vectors[part][0].append(elec_vec)
            vectors[part][1].append(water_vec)
            if part == "train":
                coverage[(data_source, occupants)] += 1

    train_rooms = {key.split("|")[0] for key, split in splits.items() if not split["holdout"]}
    occupancies = {occupants for (_source, occupants) in coverage}
    if len(train_rooms) < 2 or len(occupancies) < 3:
        raise InsufficientTrainingDataError(
            "Cần ít nhất 2 phòng và 3 nhóm số người cư trú để train model dùng chung"
        )
    if 0 not in occupancies:
        logger.warning("No empty-room samples; empty rooms will be out of distribution")

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    calibration = {}
    for kind, column, names in (
        ("electricity", 0, ELECTRICITY_FEATURE_NAMES),
        ("water", 1, WATER_FEATURE_NAMES),
    ):
        x_train = np.array(vectors["train"][column], dtype=np.float32)
        x_calibration = np.array(vectors["calibration"][column], dtype=np.float32)
        logger.info(
            "Training %s Isolation Forest on %s, calibrating on %s",
            kind,
            x_train.shape,
            x_calibration.shape,
        )
        model = new_model()
        model.fit(x_train)
        calibration[kind] = quantiles(model.decision_function(x_calibration))
        path = output_dir / f"isolation_forest_{kind}.joblib"
        joblib.dump(model, path)
        artifacts[f"isolation_forest_{kind}"] = {
            "file": path.name,
            "sha256": calculate_sha256(path),
            "input_dim": len(names),
        }

    manifest = {
        "model_version": model_version,
        "created_at": datetime.now(UTC).isoformat(),
        "profile_version": PROFILE_VERSION,
        "random_seed": RANDOM_SEED,
        "library_versions": {
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "contamination": 0.01,
        "train_samples_count": len(vectors["train"][0]),
        "calibration_samples_count": len(vectors["calibration"][0]),
        "features": {"electricity": ELECTRICITY_FEATURE_NAMES, "water": WATER_FEATURE_NAMES},
        "calibration": calibration,
        "baseline": baseline.to_manifest(),
        "observed_max": {
            kind: {str(n): values for n, values in sorted(by_n.items())}
            for kind, by_n in observed_max.items()
        },
        "baseline_band": {
            kind: {
                str(n): round(float(np.max(values)) + BAND_MARGIN, 4)
                for n, values in sorted(by_n.items())
            }
            for kind, by_n in band_ratios.items()
        },
        "dataset": {
            "train_samples_by_source_and_occupancy": {
                f"{source}|{occupants}": count
                for (source, occupants), count in sorted(coverage.items())
            },
            "splits": splits,
        },
        "artifacts": artifacts,
    }
    (output_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
