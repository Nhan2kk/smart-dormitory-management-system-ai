"""Thực nghiệm đánh giá mở rộng bộ phát hiện bất thường cho bài báo SSRC (mã bài 1860).

Mọi thực nghiệm dùng đúng hàm chấm điểm của dịch vụ AI (``AnomalyDetectionService``), đúng bộ
luật IoT (``rule_alert``) và đúng định nghĩa chỉ số theo sự kiện của ``metrics.method_metrics``.
Kết quả ghi vào ``docs/bao-cao-ai/paper/results/*.json`` (model đang vận hành
``v3-iforest-20261130T145728Z``) hoặc ``v2.0.0/results/*.json`` (``--model v2``); hình vẽ bằng
``paper_figures.py``.

Model được đánh giá chọn bằng ``--model`` (mặc định ``v3``):

- ``v3``: model đang vận hành. File model nằm trong kho model của máy chủ nên được dựng lại đúng
  từ bản chụp dữ liệu train (``data/iot/v3_training_telemetry.json.gz``) bằng lệnh ``rebuild-v3``;
  lệnh này tự kiểm tra kết quả chấm bộ độc lập trùng khớp số liệu của model đang chạy.
- ``v2``: model đóng sẵn ``v2.0.0-iforest`` trong repo (kết quả cũ, giữ để đối chiếu).

Lệnh (chạy từ thư mục gốc repo):

- ``baselines``   : so sánh Isolation Forest với z-score, One-Class SVM, LOF, Autoencoder và hai
  biến thể chỉ dùng luật; siêu tham số chọn trên tập 1+2, báo cáo trên bộ độc lập (tập 3+4).
- ``sensitivity`` : giữ nguyên model được đánh giá, sinh lại bộ độc lập với hồ sơ tiêu thụ đã
  đổi tham số (từng tham số một và kịch bản kết hợp), đo lại; rồi hiệu chỉnh lại phân vị, mức
  nền, dải bình thường trên 8 và 28 ngày dữ liệu của hồ sơ mới (không huấn luyện lại cây) và đo
  lần nữa.
- ``ood``         : 5 loại sự cố lệch khỏi định nghĩa gốc (không dùng lúc thiết kế).
- ``mild``        : đường đánh đổi ngưỡng cho sự cố nhẹ và nhánh CUSUM mức "theo dõi".
- ``export-real`` : đọc (chỉ đọc) telemetry thật từ MongoDB ra ``data/iot/real_telemetry.json.gz``.
- ``real``        : chấm shadow trên dữ liệu thật, so sánh phân bố thật–mô phỏng, chèn sự cố lên
  nền dữ liệu thật. Với v3 (đã học một phần giờ thật), dùng bản train lại cùng cấu hình nhưng bỏ
  mọi giờ thật được đánh giá, để không chấm lại dữ liệu model đã thấy.
- ``real-adapt``  : nửa đầu giờ thật để hiệu chỉnh theo phòng, nửa sau để đánh giá.
- ``export-v3-training`` : đọc (chỉ đọc) MongoDB, dựng lại đúng tập telemetry mà lượt train v3 dùng.
- ``rebuild-v3``  : train lại v3 từ bản chụp và kiểm tra tái lập.
- ``main-results``: bảng kết quả chính (bộ độc lập, ứng viên của cổng trên tập 1+2, bootstrap).
- ``all``         : chạy lần lượt baselines, sensitivity, ood, mild, real.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import roc_auc_score  # type: ignore  # noqa: E402

from app.modules.anomaly.feature_builder import build_feature_vectors  # noqa: E402
from app.modules.anomaly.schemas import AnomalyPredictResponse  # noqa: E402
from app.modules.anomaly.service import (  # noqa: E402
    ANOMALY_THRESHOLD,
    BUNDLED_MODELS_DIR,
    AnomalyDetectionService,
)
from app.modules.anomaly.training import baselines, profile, synthetic  # noqa: E402
from app.modules.anomaly.training import evaluation_sets as eval_sets_module  # noqa: E402
from app.modules.anomaly.training.dataset import (  # noqa: E402
    Sample,
    group_by_series,
    iter_requests,
    series_key,
)
from app.modules.anomaly.training.evaluation import rule_alert  # noqa: E402
from app.modules.anomaly.training.evaluation_sets import (  # noqa: E402
    INDEPENDENT_SEED,
    SELECTION_SEED,
    EvaluationSetBuilder,
)
from app.modules.anomaly.training.metrics import label_rows, method_metrics  # noqa: E402
from app.modules.anomaly.training.profile import VN_ZONE, HourUsage  # noqa: E402
from app.modules.anomaly.training.synthetic import (  # noqa: E402
    ANOMALY_START,
    ANOMALY_TOTAL_DAYS,
    ANOMALY_WARMUP_DAYS,
    NORMAL_DAYS,
    NORMAL_START,
    SCENARIOS,
    _with_extra_water,
    build_sample,
    generate_evaluation_anomalies,
    generate_normal,
)
from app.modules.anomaly.training.trainer import (  # noqa: E402
    TrainConfig,
    partition,
    split_room,
    train_models,
)

OUT_DIR = PROJECT_ROOT / "docs" / "bao-cao-ai" / "paper"
RESULTS_DIR = OUT_DIR / "results"
# Mọi thứ của model cũ v2.0.0 (chỉ để đối chiếu) gom trong một thư mục riêng.
V2_RESULTS_DIR = OUT_DIR / "v2.0.0" / "results"
REAL_FILE = PROJECT_ROOT / "data" / "iot" / "real_telemetry.json.gz"
MAIN_KINDS = [kind for kind, _ in SCENARIOS]
GATE = {"falseAlerts": 0.05, "precision": 0.90, "kindRecall": 0.95, "delay": 2.0}
BATCH = 4096

V3_VERSION = "v3-iforest-20261130T145728Z"
V3_DIR = PROJECT_ROOT / "artifacts" / "models" / V3_VERSION
V3_SNAPSHOT = PROJECT_ROOT / "data" / "iot" / "v3_training_telemetry.json.gz"
# Thời điểm bắt đầu lượt train v3 (21:57 30/11/2026 giờ VN): telemetry sau mốc này chưa tồn tại.
V3_JOB_START = "2026-11-30T14:57:28+00:00"
# Phản hồi của nhân viên gửi kèm lượt train v3: một sự cố thật đã xác nhận ở phòng A101.
V3_FEEDBACK = [
    {
        "verdict": "TRUE_INCIDENT",
        "deviceId": "ESP32_IOT_01",
        "start": "2026-11-03T13:00:00+00:00",
        "end": "2026-11-16T11:00:00+00:00",
    }
]
# Thống kê dữ liệu train của v3 trên trang Model AI (để kiểm tra bản chụp).
V3_EXPECTED_TELEMETRY = {
    "scanned": 44002,
    "kept": 37864,
    "keptBySource": {"REAL": 412, "IOT_SIMULATED": 37452},
}
# Kết quả "Đánh giá lại" của model đang chạy trên bộ độc lập (01/12/2026 23:53).
V3_REFERENCE = {
    "confusion": {"tp": 3163, "fp": 1, "fn": 1373, "tn": 82169},
    "prAuc": 0.826,
    "detectedEvents": 168,
}


class ExperimentContext:
    """Model được đánh giá cùng dữ liệu train của nó; mọi thực nghiệm lấy model qua lớp này."""

    MODELS = ("v2", "v3")

    def __init__(self, key: str = "v3") -> None:
        if key not in self.MODELS:
            raise ValueError(f"model must be one of {self.MODELS}")
        self.key = key
        self._normal: list[Sample] | None = None

    @property
    def models_dir(self) -> Path:
        return V3_DIR if self.key == "v3" else BUNDLED_MODELS_DIR

    @property
    def results_dir(self) -> Path:
        return RESULTS_DIR if self.key == "v3" else V2_RESULTS_DIR

    @property
    def train_mode(self) -> str:
        """v2.0.0 học 70% dữ liệu (``split``); v3 học 100% (``full``)."""
        return "full" if self.key == "v3" else "split"

    def manifest(self) -> dict[str, Any]:
        path = self.models_dir / "model_manifest.json"
        if not path.exists():
            raise SystemExit(f"Thiếu {path}; chạy 'rebuild-v3' trước")
        return dict(json.loads(path.read_text(encoding="utf-8")))

    @property
    def version(self) -> str:
        return str(self.manifest()["model_version"])

    def train_config(self) -> TrainConfig:
        return TrainConfig.from_dict(self.manifest().get("train_config"))

    def service(self) -> AnomalyDetectionService:
        service = AnomalyDetectionService(self.models_dir)
        if not service.models_verified:
            raise RuntimeError(f"Cannot load model from {self.models_dir}")
        return service

    def normal_all(self) -> list[Sample]:
        """Toàn bộ giờ bình thường mà model đã học: dữ liệu sinh (+ telemetry với v3)."""
        if self._normal is None:
            normal = generate_normal()
            if self.key == "v3":
                normal = normal + V3TrainingSnapshot().samples()
            self._normal = normal
        return self._normal

    def real_blind_service(self, exclude_from: str, workdir: Path) -> AnomalyDetectionService:
        """Model cùng quy trình nhưng chưa thấy giờ thật từ ``exclude_from`` trở đi.

        v2.0.0 chưa học giờ thật nào nên dùng nguyên model. v3 đã học 412 giờ thật trước 30/11, nên
        được train lại cùng cấu hình, cùng dữ liệu, chỉ bỏ các giờ thật sẽ được đánh giá.
        """
        if self.key == "v2":
            return self.service()
        kept = [
            s
            for s in self.normal_all()
            if not (s.get("source") == "REAL" and s["timestamp"] >= exclude_from)
        ]
        train_models(kept, workdir, f"{V3_VERSION}-realblind", self.train_config(), "full")
        service = AnomalyDetectionService(workdir)
        if not service.models_verified:
            raise RuntimeError("Real-blind model is not loadable")
        return service


class V3TrainingSnapshot:
    """Tập telemetry đúng như lượt train v3 đã đọc từ MongoDB.

    Dữ liệu sinh mô phỏng không lưu trong bản chụp vì được tạo lại y hệt (seed cố định) khi chạy.
    """

    def samples(self) -> list[Sample]:
        if not V3_SNAPSHOT.exists():
            raise SystemExit(f"Thiếu {V3_SNAPSHOT}; chạy 'export-v3-training' trước")
        with gzip.open(V3_SNAPSHOT, "rt", encoding="utf-8") as file:
            return list(json.load(file)["samples"])

    def export(self) -> None:
        from pymongo import MongoClient

        from app.core.settings import get_settings
        from app.modules.anomaly.training.telemetry_data import (
            TELEMETRY_COLLECTION,
            select_normal_samples,
            telemetry_query,
        )

        settings = get_settings()
        uri = settings.iot_mongodb_uri.get_secret_value() or settings.mongodb_uri.get_secret_value()
        database = settings.iot_mongodb_database or settings.mongodb_database
        client: MongoClient[dict[str, Any]] = MongoClient(uri, serverSelectionTimeoutMS=8000)
        try:
            documents = list(
                client[database][TELEMETRY_COLLECTION].find(telemetry_query()).sort("timestamp", 1)
            )
        finally:
            client.close()
        cutoff = datetime.fromisoformat(V3_JOB_START)
        documents = [d for d in documents if _as_aware(d["timestamp"]) <= cutoff]
        result = select_normal_samples(documents, V3_FEEDBACK)
        stats = result.stats()
        for key, expected in V3_EXPECTED_TELEMETRY.items():
            if stats[key] != expected:
                raise SystemExit(f"Bản chụp lệch lượt train v3: {key}={stats[key]} != {expected}")
        V3_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(V3_SNAPSHOT, "wt", encoding="utf-8") as file:
            json.dump(
                {
                    "modelVersion": V3_VERSION,
                    "jobStartedAt": V3_JOB_START,
                    "feedback": V3_FEEDBACK,
                    "stats": stats,
                    "samples": result.samples,
                },
                file,
                ensure_ascii=False,
                default=str,
            )
        print(f"Saved {len(result.samples)} telemetry hours to {V3_SNAPSHOT}: {stats}")

    def rebuild(self) -> dict[str, Any]:
        """Train lại v3 (seed cố định) và đối chiếu với kết quả của model đang chạy."""
        normal = generate_normal() + self.samples()
        manifest = train_models(normal, V3_DIR, V3_VERSION, TrainConfig(), "full")
        service = AnomalyDetectionService(V3_DIR)
        normal_ind, keep, scenarios = independent_sets()
        overall = summarize(evaluate_rows(service, normal_ind, keep, scenarios), "combined")[
            "overall"
        ]
        checks = {
            "confusion": overall["confusion"] == V3_REFERENCE["confusion"],
            "prAuc": round(overall["prAuc"], 3) == V3_REFERENCE["prAuc"],
            "detectedEvents": overall["detectedEvents"] == V3_REFERENCE["detectedEvents"],
        }
        data = {
            "modelVersion": V3_VERSION,
            "trainSamples": manifest["train_samples_count"],
            "dataset": manifest["dataset"]["samples_by_source"],
            "independent": overall,
            "reference": V3_REFERENCE,
            "checks": checks,
            "reproduced": all(checks.values()),
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "v3_reproduction.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[rebuild-v3] {brief({'overall': overall})} reproduced={data['reproduced']}")
        if not data["reproduced"]:
            raise SystemExit(f"Không tái lập được v3: {checks}")
        return data


def _as_aware(value: Any) -> datetime:
    from datetime import UTC

    moment = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment


CONTEXT = ExperimentContext("v3")


# ---------------------------------------------------------------------------------------------
# Chấm điểm và chỉ số
# ---------------------------------------------------------------------------------------------


class PureMLService(AnomalyDetectionService):
    """Chỉ nhánh ML (rủi ro sau hiệu chỉnh phân vị), bỏ mọi luật trong dịch vụ AI."""

    def _response(  # type: ignore[override]
        self, bundle: Any, request: Any, stats: Any, elec_risk: float, water_risk: float, fb: bool
    ) -> AnomalyPredictResponse:
        risk = max(elec_risk, water_risk)
        return AnomalyPredictResponse(
            mlElectricRisk=round(elec_risk, 3),
            mlWaterRisk=round(water_risk, 3),
            mlRiskScore=round(risk, 3),
            reasons=[],
            modelVersion=bundle.model_version,
            isAnomaly=risk >= ANOMALY_THRESHOLD,
            isFallback=fb,
        )


class RulesOnlyService(AnomalyDetectionService):
    """Chỉ các luật của dịch vụ AI (Bảng luật), điểm Isolation Forest đặt bằng 0."""

    @staticmethod
    def _model_risks(bundle, model, matrix, kind, heuristic):  # type: ignore[override]
        return np.zeros(len(matrix), dtype=float), False


def score(
    service: AnomalyDetectionService,
    samples: list[Sample],
    keep: Callable[[Sample], bool] = lambda _s: True,
    extra: bool = False,
    rule: Callable[[Any], bool] = rule_alert,
) -> list[dict[str, Any]]:
    """Giống ``metrics.score_hours`` nhưng giữ thêm cờ luật IoT riêng (``rules``)."""
    rows: list[dict[str, Any]] = []
    pending: list[tuple[Sample, Any]] = []

    def flush() -> None:
        responses = service.predict_many([request for _, request in pending])
        for (sample, request), response in zip(pending, responses, strict=True):
            rules = rule(request.reading)
            ml = float(response.mlRiskScore)
            row = {
                "series": series_key(sample),
                "room": sample["room_code"],
                "source": sample.get("source", "SYNTHETIC"),
                "split": sample.get("split") or "train",
                "timestamp": sample["timestamp"],
                "occupants": sample["occupantsCount"],
                "is_anomaly": bool(sample.get("is_anomaly", False)),
                "anomaly_type": sample.get("anomaly_type"),
                "event_id": sample.get("event_id"),
                "severity": sample.get("severity", "NORMAL"),
                "ml_score": ml,
                "ml": bool(response.isAnomaly),
                "rules_score": 1.0 if rules else 0.0,
                "rules": bool(rules),
                "combined_score": 1.0 if rules else ml,
                "combined": bool(response.isAnomaly or rules),
            }
            if extra:
                row["reasons"] = list(response.reasons)
                row["reading"] = sample["reading"]
                row["mlElectricRisk"] = float(response.mlElectricRisk)
                row["mlWaterRisk"] = float(response.mlWaterRisk)
            rows.append(row)
        pending.clear()

    for series in group_by_series(samples).values():
        for sample, request in iter_requests(series):
            if keep(sample):
                pending.append((sample, request))
                if len(pending) >= BATCH:
                    flush()
    if pending:
        flush()
    return rows


def evaluate_rows(
    service: AnomalyDetectionService,
    normal: list[Sample],
    keep_normal: Callable[[Sample], bool],
    scenarios: list[Sample],
) -> list[dict[str, Any]]:
    normal_rows = score(service, normal, keep_normal)
    for row in normal_rows:
        row["role"] = "normal"
    scenario_rows = score(service, scenarios)
    label_rows(scenario_rows)
    return normal_rows + scenario_rows


def summarize(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    gated = [row for row in rows if row["severity"] != "MILD"]
    overall = method_metrics(gated, method)
    scored = [row for row in gated if row["role"] in ("anomaly", "normal")]
    labels = np.array([row["role"] == "anomaly" for row in scored], dtype=int)
    if 0 < labels.sum() < len(labels):
        values = np.array([row[f"{method}_score"] for row in scored])
        overall["rocAuc"] = round(float(roc_auc_score(labels, values)), 4)
    mild = method_metrics(
        [row for row in rows if row["severity"] == "MILD" or row["role"] == "normal"], method
    )
    by_kind: dict[str, Any] = {}
    for kind in sorted({row["anomaly_type"] for row in rows if row["role"] == "anomaly"}):
        events = [
            {**row, "role": "anomaly"}
            for row in rows
            if row["role"] == "anomaly" and row["anomaly_type"] == kind
        ]
        metrics = method_metrics(events, method)
        by_kind[kind] = {
            "events": metrics["events"],
            "detected": metrics["detectedEvents"],
            "recall": metrics["recall"],
            "hourRecall": metrics["hourRecall"],
            "medianDelayHours": metrics["medianDelayHours"],
        }
    passing = [k for k in MAIN_KINDS if by_kind.get(k, {}).get("recall", 0.0) >= GATE["kindRecall"]]
    overall["kindsPassing"] = len(passing)
    overall["kindsTotal"] = sum(1 for k in MAIN_KINDS if k in by_kind)
    overall["passesGate"] = bool(
        overall["falseAlertsPerRoomDay"] <= GATE["falseAlerts"]
        and overall["precision"] >= GATE["precision"]
        and len(passing) == overall["kindsTotal"]
        and (overall["medianDelayHours"] or 0.0) <= GATE["delay"]
    )
    return {"overall": overall, "mild": mild, "byKind": by_kind}


def independent_sets() -> tuple[list[Sample], Callable[[Sample], bool], list[Sample]]:
    normal, evaluate_from = EvaluationSetBuilder().independent_normal()
    scenarios = generate_evaluation_anomalies(seed=INDEPENDENT_SEED)
    return normal, (lambda s: bool(s["timestamp"] >= evaluate_from)), scenarios


def selection_sets(
    normal_all: list[Sample],
) -> tuple[list[Sample], Callable[[Sample], bool], list[Sample]]:
    normal = EvaluationSetBuilder.normal_test_split(normal_all)
    return normal, (lambda _s: True), generate_evaluation_anomalies(seed=SELECTION_SEED)


def write_result(name: str, data: Any) -> Path:
    CONTEXT.results_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(data, dict):
        data = {"modelVersion": CONTEXT.version, **data}
    path = CONTEXT.results_dir / f"{name}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"-> {path.relative_to(PROJECT_ROOT)}")
    return path


def brief(summary: dict[str, Any]) -> str:
    o = summary["overall"]
    return (
        f"R={o['detectedEvents']}/{o['events']} P={o['precision']:.4f} F1={o['f1']:.4f} "
        f"FA={o['falseAlertsPerRoomDay']:.4f} delay={o['medianDelayHours']} "
        f"PR-AUC={o['prAuc']:.3f} kinds={o['kindsPassing']}/{o['kindsTotal']} "
        f"gate={'Y' if o['passesGate'] else 'N'}"
    )


# ---------------------------------------------------------------------------------------------
# 1. So sánh thuật toán
# ---------------------------------------------------------------------------------------------


class BaselineFactory:
    """Tạo model cho một loại (điện/nước) với tham số cố định; dùng làm ``model_factory``."""

    def __init__(self, build: Callable[..., Any], **params: Any) -> None:
        self.build = build
        self.params = params

    def __call__(self, _kind: str) -> Any:
        return self.build(**self.params)


BASELINE_GRID: dict[str, list[tuple[str, Callable[[str], Any]]]] = {
    "ZScore": [("zscore", BaselineFactory(baselines.zscore))],
    "OCSVM": [(f"ocsvm_nu{nu}", BaselineFactory(baselines.ocsvm, nu=nu)) for nu in (0.01, 0.05)],
    "LOF": [(f"lof_k{k}", BaselineFactory(baselines.lof, n_neighbors=k)) for k in (20, 50)],
    "Autoencoder": [
        (f"ae_{'-'.join(map(str, h))}", BaselineFactory(baselines.autoencoder, hidden=h))
        for h in ((16, 8, 16), (32, 16, 32))
    ],
}


def _feature_sample(normal_all: list[Sample], service: AnomalyDetectionService) -> np.ndarray:
    """10.000 vector đặc trưng điện (để đo thời gian chấm của riêng thuật toán)."""
    vectors = []
    for series in list(group_by_series(normal_all).values())[:9]:
        for _sample, request in iter_requests(series):
            vectors.append(
                build_feature_vectors(
                    request.reading, request.history, request.masterContext, service.baseline
                )[0]
            )
    return np.array(vectors[:10000], dtype=np.float32)


def run_baselines() -> dict[str, Any]:
    normal_all = CONTEXT.normal_all()
    sel = selection_sets(normal_all)
    ind = independent_sets()
    deployed = CONTEXT.service()
    mode = CONTEXT.train_mode
    features = _feature_sample(normal_all, deployed)
    workdir = Path(tempfile.mkdtemp(prefix="sdms-baselines-"))
    results: dict[str, Any] = {"selection": {}, "independent": {}, "timing": {}}

    def timing(service: AnomalyDetectionService, train_seconds: float | None) -> dict[str, Any]:
        model = service.bundle.elec_model
        start = time.perf_counter()
        for _ in range(3):
            model.decision_function(features)
        per_hour = (time.perf_counter() - start) / 3 / len(features)
        return {
            "trainSeconds": round(train_seconds, 2) if train_seconds is not None else None,
            "scoreMicrosecondsPerHour": round(per_hour * 1e6, 2),
        }

    # Isolation Forest: huấn luyện lại qua cùng đường để đo thời gian và kiểm tra tái lập.
    start = time.perf_counter()
    manifest = train_models(
        normal_all, workdir / "iforest", "iforest-retrain", CONTEXT.train_config(), mode=mode
    )
    if_seconds = time.perf_counter() - start
    bundled = CONTEXT.manifest()
    results["reproducibility"] = {
        "calibrationRetrained": manifest["calibration"],
        "calibrationDeployed": bundled["calibration"],
        "trainSamples": manifest["train_samples_count"],
        "calibrationSamples": manifest["calibration_samples_count"],
    }
    results["timing"]["IsolationForest"] = timing(deployed, if_seconds)

    chosen: dict[str, AnomalyDetectionService] = {"IsolationForest": deployed}
    for algo, grid in BASELINE_GRID.items():
        best: tuple[float, float, str, AnomalyDetectionService, float] | None = None
        for name, factory in grid:
            start = time.perf_counter()
            train_models(normal_all, workdir / name, name, mode="split", model_factory=factory)
            seconds = time.perf_counter() - start
            service = AnomalyDetectionService(workdir / name)
            if not service.models_verified:
                raise RuntimeError(f"Cannot load {name}")
            summary = summarize(evaluate_rows(service, *sel[:2], sel[2]), "combined")
            results["selection"][name] = summary["overall"]
            print(f"[select] {name:<18} {brief(summary)}  train={seconds:.1f}s")
            key = (summary["overall"]["f1"], -summary["overall"]["falseAlertsPerRoomDay"])
            if best is None or key > (best[0], best[1]):
                best = (key[0], key[1], name, service, seconds)
        assert best is not None
        if mode == "split":
            chosen[algo], final_seconds = best[3], best[4]
        else:
            # Cấu hình thắng được train lại trên 100% dữ liệu như model đang vận hành.
            factory = dict(grid)[best[2]]
            start = time.perf_counter()
            train_models(
                normal_all, workdir / f"{best[2]}-full", best[2], mode=mode, model_factory=factory
            )
            final_seconds = time.perf_counter() - start
            chosen[algo] = AnomalyDetectionService(workdir / f"{best[2]}-full")
        results["timing"][algo] = {**timing(chosen[algo], final_seconds), "config": best[2]}

    for algo, service in chosen.items():
        rows = evaluate_rows(service, *ind[:2], ind[2])
        combined = summarize(rows, "combined")
        pure_rows = evaluate_rows(PureMLService(service.models_dir), *ind[:2], ind[2])
        pure = summarize(pure_rows, "ml")
        results["independent"][algo] = {"mlPlusRules": combined, "mlOnly": pure}
        print(f"[indep] {algo:<16} ML+luật {brief(combined)}")
        print(f"[indep] {algo:<16} chỉ ML  {brief(pure)}")

    rules_rows = evaluate_rows(RulesOnlyService(CONTEXT.models_dir), *ind[:2], ind[2])
    results["independent"]["RulesIoT"] = {"rulesOnly": summarize(rules_rows, "rules")}
    results["independent"]["RulesAll"] = {"rulesOnly": summarize(rules_rows, "combined")}
    print(f"[indep] Luật IoT          {brief(results['independent']['RulesIoT']['rulesOnly'])}")
    print(f"[indep] Luật IoT + AI     {brief(results['independent']['RulesAll']['rulesOnly'])}")
    shutil.rmtree(workdir, ignore_errors=True)
    write_result("baselines", results)
    return results


# ---------------------------------------------------------------------------------------------
# 2. Độ nhạy theo tham số hồ sơ mô phỏng
# ---------------------------------------------------------------------------------------------

WATER_RATE_NAMES = (
    "SHOWERS_PER_DAY",
    "TOILET_PER_DAY",
    "SINK_PER_DAY",
    "LAUNDRY_PER_DAY",
    "OCCUPIED_CLEANING_PER_DAY",
)
WATER_EVENT_NAMES = ("SHOWER", "TOILET", "SINK", "LAUNDRY", "CLEANING")
HOURLY_NAMES = ("P_HOUR_STUDY", "P_HOUR_OFF", "W_PERSONAL_STUDY", "W_PERSONAL_OFF", "W_SHARED")

# Mỗi cấu hình: tên, nhãn tiếng Việt, các thay đổi.
SENSITIVITY_CONFIGS: list[tuple[str, str, dict[str, Any]]] = [
    ("base", "Gốc (hồ sơ huấn luyện)", {}),
    ("elec_x0.7", "Điện/người ×0,7", {"elec": 0.7}),
    ("elec_x1.3", "Điện/người ×1,3", {"elec": 1.3}),
    ("elec_x1.5", "Điện/người ×1,5", {"elec": 1.5}),
    ("standby_3_10W", "Điện chờ 3–10 W", {"standby": (3.0, 10.0)}),
    ("water_rate_x0.7", "Tần suất dùng nước ×0,7", {"water_rate": 0.7}),
    ("water_rate_x1.3", "Tần suất dùng nước ×1,3", {"water_rate": 1.3}),
    ("water_rate_x1.5", "Tần suất dùng nước ×1,5", {"water_rate": 1.5}),
    ("water_volume_x1.2", "Lượng nước mỗi lần ×1,2", {"water_volume": 1.2}),
    ("shift_+2h", "Lịch sinh hoạt muộn 2 giờ", {"shift": 2}),
    ("exam_evening", "Mùa thi: điện tối +20%", {"exam": 1.2}),
    ("noise_5pct", "Nhiễu cảm biến 5% + mất 2% giờ", {"noise": 0.05, "missing": 0.02}),
    ("aircon", "Phòng có điều hòa", {"aircon": True}),
    (
        "combined",
        "Kết hợp: điện ×1,3, nước ×1,3, muộn 2 giờ, nhiễu 5%",
        {"elec": 1.3, "water_rate": 1.3, "shift": 2, "noise": 0.05, "missing": 0.02},
    ),
]


def _unit(*parts: object) -> random.Random:
    seed = int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")
    return random.Random(seed)


def _noisy(sigma: float) -> Callable[[str, int, datetime, HourUsage], HourUsage]:
    def apply(room: str, _occupants: int, end: datetime, usage: HourUsage) -> HourUsage:
        rng = _unit(room, end.isoformat(), "noise")
        e = max(0.0, 1.0 + rng.gauss(0.0, sigma))
        w = max(0.0, 1.0 + rng.gauss(0.0, sigma))
        return usage.with_values(
            electricity_kwh=round(usage.electricity_kwh * e, 3),
            avg_power_w=round(usage.avg_power_w * e, 1),
            peak_power_w=round(usage.peak_power_w * e, 1),
            max_current_a=round(usage.max_current_a * e, 2),
            water_liters=round(usage.water_liters * w, 1),
            avg_flow_rate_lpm=round(usage.avg_flow_rate_lpm * w, 2),
            peak_flow_rate_lpm=round(usage.peak_flow_rate_lpm * w, 2),
        )

    return apply


def _aircon(room: str, _occupants: int, end: datetime, usage: HourUsage) -> HourUsage:
    """Điều hòa 0,8–1,2 kW, chạy 50–90% thời gian lúc 12h–16h và 21h–6h khi có người."""
    hour = (end - timedelta(hours=1)).astimezone(VN_ZONE).hour
    if usage.present_residents == 0 or not (12 <= hour <= 15 or hour >= 21 or hour <= 5):
        return usage
    rng = _unit(room, end.isoformat(), "aircon")
    extra = rng.uniform(800.0, 1200.0) * rng.uniform(0.5, 0.9)
    avg = usage.avg_power_w + extra
    peak = min(max(usage.peak_power_w + extra * 1.1, avg * 1.1), 1950.0)
    return usage.with_values(
        electricity_kwh=round(avg / 1000.0, 3),
        avg_power_w=round(avg, 1),
        peak_power_w=round(peak, 1),
        max_current_a=round(peak / usage.min_voltage_v, 2),
    )


@contextmanager
def perturbed_profile(changes: dict[str, Any]) -> Iterator[None]:
    """Tạm đổi tham số module ``profile`` (và bọc ``for_hour`` để thêm nhiễu/điều hòa)."""
    saved: list[tuple[Any, str, Any]] = []

    def put(module: Any, name: str, value: Any) -> None:
        saved.append((module, name, getattr(module, name)))
        setattr(module, name, value)

    try:
        if "elec" in changes:
            put(profile, "PERSONAL_DAILY_KWH", profile.PERSONAL_DAILY_KWH * changes["elec"])
        if "standby" in changes:
            put(profile, "BASE_MIN_W", changes["standby"][0])
            put(profile, "BASE_MAX_W", changes["standby"][1])
        if "water_rate" in changes:
            for name in WATER_RATE_NAMES:
                put(profile, name, getattr(profile, name) * changes["water_rate"])
        if "water_volume" in changes:
            factor = changes["water_volume"]
            for name in WATER_EVENT_NAMES:
                low, high, fmin, fmax = getattr(profile, name)
                put(profile, name, (low * factor, high * factor, fmin, fmax))
        if "shift" in changes:
            k = changes["shift"]
            for name in HOURLY_NAMES:
                values = list(getattr(profile, name))
                put(profile, name, values[-k:] + values[:-k])
        if "exam" in changes:
            for name in ("W_PERSONAL_STUDY", "W_PERSONAL_OFF"):
                values = list(getattr(profile, name))
                put(
                    profile,
                    name,
                    [v * changes["exam"] if h >= 18 else v for h, v in enumerate(values)],
                )
        hooks: list[Callable[[str, int, datetime, HourUsage], HourUsage]] = []
        if changes.get("noise"):
            hooks.append(_noisy(changes["noise"]))
        if changes.get("aircon"):
            hooks.append(_aircon)
        if hooks:
            original = profile.for_hour

            def wrapped(
                room_code: str,
                building_code: str,
                occupants: int,
                interval_end: datetime,
                leak_scenario: bool = False,
            ) -> HourUsage:
                usage = original(room_code, building_code, occupants, interval_end, leak_scenario)
                for hook in hooks:
                    usage = hook(room_code, occupants, interval_end, usage)
                return usage

            for module in (profile, synthetic, eval_sets_module):
                put(module, "for_hour", wrapped)
        yield
    finally:
        for module, name, value in reversed(saved):
            setattr(module, name, value)


def _drop_missing(samples: list[Sample], fraction: float) -> list[Sample]:
    if not fraction:
        return samples
    return [
        s
        for s in samples
        if s.get("is_anomaly")
        or _unit(s["room_code"], s["timestamp"], "missing").random() >= fraction
    ]


def _recalibration_data(days: int = 8) -> list[Sample]:
    """``days`` ngày ngay trước bộ độc lập của 18 phòng tòa A, B (giống dữ liệu thật mới thu)."""
    start = NORMAL_START + timedelta(days=NORMAL_DAYS - days)
    samples = []
    for occupants in range(9):
        for index, building in enumerate(("A", "B")):
            room = f"{building}{occupants + 1}0{index + 1}"
            for hour in range(days * 24):
                end = start + timedelta(hours=hour + 1)
                usage = synthetic.for_hour(room, building, occupants, end)
                samples.append(build_sample(room, occupants, end, usage, "RECAL", "train"))
    return samples


def _sensitivity_one(config: tuple[str, str, dict[str, Any], int, str]) -> dict[str, Any]:
    name, label, changes, recal_days, model_key = config
    deployed = ExperimentContext(model_key).service()
    with perturbed_profile(changes):
        normal, keep, scenarios = independent_sets()
        recal_samples = _recalibration_data(recal_days)
    missing = changes.get("missing", 0.0)
    normal, scenarios = _drop_missing(normal, missing), _drop_missing(scenarios, missing)
    rows = evaluate_rows(deployed, normal, keep, scenarios)
    before = summarize(rows, "combined")
    recal_samples = _drop_missing(recal_samples, missing)
    workdir = Path(tempfile.mkdtemp(prefix=f"sdms-recal-{name}-"))
    frozen = {
        "electricity": deployed.bundle.elec_model,
        "water": deployed.bundle.water_model,
    }
    train_models(
        recal_samples,
        workdir,
        f"recal-{name}",
        mode="full",
        model_factory=lambda kind: baselines.FrozenModel(frozen[kind]),
    )
    recal = AnomalyDetectionService(workdir)
    after = summarize(evaluate_rows(recal, normal, keep, scenarios), "combined")
    shutil.rmtree(workdir, ignore_errors=True)
    stats = {
        "meanKwhPerHour": round(
            float(np.mean([s["reading"]["consumptionKwh"] for s in normal])), 4
        ),
        "meanLitersPerHour": round(
            float(np.mean([s["reading"]["consumptionLiters"] for s in normal])), 3
        ),
    }
    print(f"[sens] {name:<18} before {brief(before)}")
    print(f"[sens] {name:<18} recal  {brief(after)}")
    return {
        "name": name,
        "label": label,
        "changes": changes,
        "normalStats": stats,
        "before": before,
        "recalibrated": after,
        "recalibrationHours": len(recal_samples),
        "recalibrationDays": recal_days,
    }


def run_sensitivity(workers: int, recal_days: tuple[int, ...] = (8, 28)) -> dict[str, Any]:
    jobs = [(*config, days, CONTEXT.key) for days in recal_days for config in SENSITIVITY_CONFIGS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_sensitivity_one, jobs))
    data = {
        "recalibrationDays": list(recal_days),
        "configs": [r for r in results if r["recalibrationDays"] == recal_days[0]],
        "recalibratedByDays": {
            str(days): {
                r["name"]: r["recalibrated"] for r in results if r["recalibrationDays"] == days
            }
            for days in recal_days
        },
    }
    write_result("sensitivity", data)
    return data


# ---------------------------------------------------------------------------------------------
# 3. Sự cố lệch khỏi định nghĩa gốc
# ---------------------------------------------------------------------------------------------

OOD_KINDS = {
    "WEAK_NIGHT_LEAK": list(range(0, 9)),
    "DAYTIME_LEAK": list(range(0, 9)),
    "INTERMITTENT_OVERLOAD": list(range(1, 9)),
    "STUCK_NONZERO": list(range(1, 9)),
    "LOW_USE_SQUATTER": [0],
}


def _scale_usage(usage: HourUsage, factor: float) -> HourUsage:
    return usage.with_values(
        electricity_kwh=round(usage.electricity_kwh * factor, 3),
        avg_power_w=round(usage.avg_power_w * factor, 1),
        peak_power_w=round(usage.peak_power_w * factor, 1),
        max_current_a=round(usage.max_current_a * factor, 2),
        water_liters=round(usage.water_liters * factor, 1),
        water_active_seconds=int(usage.water_active_seconds * factor),
        avg_flow_rate_lpm=usage.avg_flow_rate_lpm,
        peak_flow_rate_lpm=usage.peak_flow_rate_lpm,
    )


def generate_ood(seed: int = INDEPENDENT_SEED, events_per_kind: int = 24) -> list[Sample]:
    rng = random.Random(seed + 101)
    samples: list[Sample] = []
    for kind_index, (kind, allowed) in enumerate(OOD_KINDS.items()):
        for case in range(events_per_kind):
            occupants = allowed[case % len(allowed)]
            room = f"O{seed % 100:02d}{kind_index}{case:02d}"
            start_hour = {"WEAK_NIGHT_LEAK": 0, "DAYTIME_LEAK": 10}.get(kind, rng.randrange(24))
            event_start = (ANOMALY_START + timedelta(days=ANOMALY_WARMUP_DAYS)).replace(
                hour=start_hour
            )
            overload_hours = set(rng.sample(range(24), rng.randint(3, 5)))
            frozen: HourUsage | None = None
            for hour in range(ANOMALY_TOTAL_DAYS * 24):
                end = ANOMALY_START + timedelta(hours=hour + 1)
                offset = int((end - timedelta(hours=1) - event_start).total_seconds() // 3600)
                local_hour = (end - timedelta(hours=1)).astimezone(VN_ZONE).hour
                usage = profile.for_hour(room, "Z", occupants, end)
                anomalous = False
                if offset == -1:
                    frozen = usage
                if offset >= 0:
                    if kind == "WEAK_NIGHT_LEAK" and offset < 48 and 1 <= local_hour <= 4:
                        minutes, flow = rng.uniform(45, 60), rng.uniform(0.10, 0.25)
                        usage = _with_extra_water(usage, minutes * flow, minutes, flow)
                        anomalous = True
                    elif kind == "DAYTIME_LEAK" and offset < 30 and 10 <= local_hour <= 15:
                        minutes, flow = rng.uniform(45, 60), rng.uniform(0.3, 1.5)
                        usage = _with_extra_water(usage, minutes * flow, minutes, flow)
                        anomalous = True
                    elif (
                        kind == "INTERMITTENT_OVERLOAD" and offset < 24 and offset in overload_hours
                    ):
                        peak, minutes = rng.uniform(1700.0, 2300.0), rng.uniform(10, 15)
                        avg = usage.avg_power_w + peak * minutes / 60.0
                        usage = usage.with_values(
                            peak_power_w=round(max(usage.peak_power_w, peak), 1),
                            avg_power_w=round(avg, 1),
                            electricity_kwh=round(avg / 1000.0, 3),
                            max_current_a=round(peak / usage.min_voltage_v, 2),
                        )
                        anomalous = True
                    elif kind == "STUCK_NONZERO" and offset < 8 and frozen is not None:
                        usage = frozen.with_values(
                            min_voltage_v=usage.min_voltage_v, avg_voltage_v=usage.avg_voltage_v
                        )
                        anomalous = True
                    elif kind == "LOW_USE_SQUATTER" and offset < 96:
                        usage = _scale_usage(profile.for_hour(f"{room}-X", "Z", 1, end), 0.5)
                        anomalous = True
                sample = build_sample(room, occupants, end, usage, f"OOD_{kind}", "test")
                if anomalous:
                    sample.update(is_anomaly=True, anomaly_type=kind, event_id=f"{kind}-{room}")
                samples.append(sample)
    return samples


def run_ood() -> dict[str, Any]:
    service = CONTEXT.service()
    normal, keep, _ = independent_sets()
    rows = evaluate_rows(service, normal, keep, generate_ood())
    data = {
        "combined": summarize(rows, "combined"),
        "aiOnly": summarize(rows, "ml"),
        "iotRulesOnly": summarize(rows, "rules"),
    }
    for kind, item in data["combined"]["byKind"].items():
        print(
            f"[ood] {kind:<22} combined {item['detected']}/{item['events']} "
            f"delay={item['medianDelayHours']} hourRecall={item['hourRecall']} | "
            f"rules {data['iotRulesOnly']['byKind'][kind]['detected']} "
            f"AI {data['aiOnly']['byKind'][kind]['detected']}"
        )
    write_result("ood", data)
    return data


# ---------------------------------------------------------------------------------------------
# 4. Sự cố nhẹ: đường đánh đổi ngưỡng và CUSUM mức "theo dõi"
# ---------------------------------------------------------------------------------------------


def _event_recall(rows: list[dict[str, Any]], flag: Callable[[dict[str, Any]], bool], kind: str):
    events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["role"] == "anomaly" and row["anomaly_type"] == kind:
            events[row["event_id"]].append(row)
    detected, delays = 0, []
    for items in events.values():
        items.sort(key=lambda r: r["timestamp"])
        hits = [r for r in items if flag(r)]
        if hits:
            detected += 1
            t0 = datetime.fromisoformat(items[0]["timestamp"])
            delays.append(
                (datetime.fromisoformat(hits[0]["timestamp"]) - t0).total_seconds() / 3600
            )
    return detected, len(events), (float(np.median(delays)) if delays else None)


def _with_ratios(
    service: AnomalyDetectionService, samples: list[Sample], keep: Callable[[Sample], bool]
) -> dict[tuple[str, str], dict[str, float]]:
    """``elec/water_24h_log_ratio`` (d_24h) và số giờ lịch sử cho từng giờ được chọn."""
    out: dict[tuple[str, str], dict[str, float]] = {}
    for series in group_by_series(samples).values():
        for sample, request in iter_requests(series):
            if not keep(sample):
                continue
            _e, _w, stats = build_feature_vectors(
                request.reading, request.history, request.masterContext, service.baseline
            )
            out[(series_key(sample), sample["timestamp"])] = {
                "e": float(stats["elec_24h_log_ratio"]),
                "w": float(stats["water_24h_log_ratio"]),
                "h": float(stats["history_hours"]),
            }
    return out


def _cusum_flags(
    rows: list[dict[str, Any]],
    ratios: dict[tuple[str, str], dict[str, float]],
    norm: dict[str, dict[int, tuple[float, float]]],
    k: float,
    h: float,
) -> None:
    """Gắn ``cusum`` cho mỗi giờ: CUSUM một phía trên z của d_24h (điện, nước), reset sau báo."""
    by_series: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_series[row["series"]].append(row)
    for items in by_series.values():
        items.sort(key=lambda r: r["timestamp"])
        s = {"e": 0.0, "w": 0.0}
        for row in items:
            row["cusum"] = False
            ratio = ratios.get((row["series"], row["timestamp"]))
            if ratio is None or ratio["h"] < 23:
                continue
            for key in ("e", "w"):
                groups = norm[key]
                n = min(groups, key=lambda g: abs(g - row["occupants"]))
                mean, std = groups[n]
                z = (ratio[key] - mean) / std
                s[key] = max(0.0, s[key] + z - k)
                if s[key] > h:
                    row["cusum"] = True
                    s[key] = 0.0


class ThresholdFlag:
    """Cờ cảnh báo của điểm kết hợp tại một ngưỡng cố định."""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def __call__(self, row: dict[str, Any]) -> bool:
        return bool(row["combined_score"] >= self.threshold)


def run_mild() -> dict[str, Any]:
    service = CONTEXT.service()
    normal_all = CONTEXT.normal_all()
    # Trung bình, độ lệch chuẩn của d_24h theo số người trên phần train (70% đầu tòa A, B).
    train = []
    for series in group_by_series(normal_all).values():
        split = split_room(series)
        train.extend(s for s in series if partition(s["timestamp"], split) == "train")
    train_ratios = _with_ratios(service, train, lambda _s: True)
    occupancy = {(series_key(s), s["timestamp"]): s["occupantsCount"] for s in train}
    values: dict[str, dict[int, list[float]]] = {"e": defaultdict(list), "w": defaultdict(list)}
    for key, ratio in train_ratios.items():
        if ratio["h"] >= 23:
            for kind in ("e", "w"):
                values[kind][occupancy[key]].append(ratio[kind])
    norm = {
        kind: {n: (float(np.mean(v)), max(float(np.std(v)), 1e-3)) for n, v in groups.items()}
        for kind, groups in values.items()
    }

    def scored(sets: tuple[list[Sample], Callable[[Sample], bool], list[Sample]]):
        normal, keep, scenarios = sets
        mild = [s for s in scenarios if s.get("severity") == "MILD"]
        rows = evaluate_rows(service, normal, keep, mild)
        ratios = _with_ratios(service, normal, keep)
        ratios.update(_with_ratios(service, mild, lambda _s: True))
        return rows, ratios

    sel_rows, sel_ratios = scored(selection_sets(normal_all))
    ind_rows, ind_ratios = scored(independent_sets())

    def fa_per_room_day(rows: list[dict[str, Any]], flag: Callable[[dict[str, Any]], bool]):
        normal = [r for r in rows if r["role"] == "normal"]
        return sum(flag(r) for r in normal) / (len(normal) / 24.0)

    # Đường đánh đổi theo ngưỡng của điểm kết hợp (bộ độc lập).
    sweep = []
    for t in np.round(np.arange(0.30, 0.951, 0.05), 2):
        flag = ThresholdFlag(float(t))
        e = _event_recall(ind_rows, flag, "MILD_ELECTRICITY")
        w = _event_recall(ind_rows, flag, "MILD_WATER")
        sweep.append(
            {
                "threshold": float(t),
                "elecDetected": e[0],
                "waterDetected": w[0],
                "events": e[1] + w[1],
                "recall": round((e[0] + w[0]) / (e[1] + w[1]), 4),
                "elecDelay": e[2],
                "waterDelay": w[2],
                "falseAlertsPerRoomDay": round(fa_per_room_day(ind_rows, flag), 4),
            }
        )
        print(
            f"[mild] t={t:.2f} recall={sweep[-1]['recall']} FA={sweep[-1]['falseAlertsPerRoomDay']}"
        )

    # CUSUM: chọn (k, h) trên tập 1+2 sao cho báo "theo dõi" ≤ 0,02/phòng/ngày, recall lớn nhất.
    best = None
    grid = []
    for k in (0.25, 0.5, 1.0):
        for h in (5, 10, 20, 40, 80, 160):
            _cusum_flags(sel_rows, sel_ratios, norm, k, h)
            fa = fa_per_room_day(sel_rows, lambda r: r["cusum"])
            flag = lambda r: r["cusum"] or r["combined"]  # noqa: E731
            e = _event_recall(sel_rows, flag, "MILD_ELECTRICITY")
            w = _event_recall(sel_rows, flag, "MILD_WATER")
            recall = (e[0] + w[0]) / (e[1] + w[1])
            grid.append({"k": k, "h": h, "watchFA": round(fa, 4), "recall": round(recall, 4)})
            if fa <= 0.02 and (best is None or recall > best[0]):
                best = (recall, k, h)
    assert best is not None, "Không có cấu hình CUSUM nào đạt ràng buộc báo nhầm"
    _, k, h = best
    _cusum_flags(ind_rows, ind_ratios, norm, k, h)
    variants = {
        "current": lambda r: r["combined"],
        "cusumOnly": lambda r: r["cusum"],
        "currentPlusCusum": lambda r: r["combined"] or r["cusum"],
    }
    cusum = {}
    for name, flag in variants.items():
        e = _event_recall(ind_rows, flag, "MILD_ELECTRICITY")
        w = _event_recall(ind_rows, flag, "MILD_WATER")
        cusum[name] = {
            "elecDetected": e[0],
            "waterDetected": w[0],
            "eventsPerKind": e[1],
            "elecDelay": e[2],
            "waterDelay": w[2],
            "falseAlertsPerRoomDay": round(fa_per_room_day(ind_rows, flag), 4),
        }
        print(f"[mild] {name:<18} {cusum[name]}")
    data = {
        "thresholdSweep": sweep,
        "cusum": {"k": k, "h": h, "selectionGrid": grid, "independent": cusum},
        "normStats": {kind: {str(n): v for n, v in g.items()} for kind, g in norm.items()},
    }
    write_result("mild", data)
    return data


# ---------------------------------------------------------------------------------------------
# 5. Dữ liệu thật
# ---------------------------------------------------------------------------------------------


def run_export_real() -> None:
    from pymongo import MongoClient

    from app.core.settings import get_settings
    from app.modules.anomaly.training.telemetry_data import (
        TELEMETRY_COLLECTION,
        _source,
        exclusion_reason,
        to_sample,
    )

    settings = get_settings()
    uri = settings.iot_mongodb_uri.get_secret_value() or settings.mongodb_uri.get_secret_value()
    database = settings.iot_mongodb_database or settings.mongodb_database
    client: MongoClient[dict[str, Any]] = MongoClient(uri, serverSelectionTimeoutMS=8000)
    try:
        documents = list(
            client[database][TELEMETRY_COLLECTION].find({"dataSource": "REAL"}).sort("timestamp", 1)
        )
    finally:
        client.close()
    documents = [d for d in documents if _source(d) == "REAL"]
    reasons = Counter(exclusion_reason(d) or "KEPT" for d in documents)
    samples, seen = [], set()
    for document in documents:
        if exclusion_reason(document) is not None:
            continue
        sample = to_sample(document, "REAL")
        key = (sample["deviceId"], sample["timestamp"])
        if key in seen:
            continue
        seen.add(key)
        risk = document.get("riskProcessing") or {}
        sample["stored"] = {
            "finalRiskScore": risk.get("finalRiskScore"),
            "ruleRisk": risk.get("ruleRisk"),
            "modelVersion": risk.get("modelVersion"),
            "incidentCreated": risk.get("incidentCreated"),
        }
        samples.append(sample)
    REAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(REAL_FILE, "wt", encoding="utf-8") as file:
        json.dump(
            {"exportedAt": datetime.now().isoformat(), "scan": dict(reasons), "samples": samples},
            file,
            ensure_ascii=False,
        )
    print(f"Saved {len(samples)} real hours to {REAL_FILE} (scan: {dict(reasons)})")


INJECT_KINDS = {
    "NIGHT_LEAK": 48,
    "RUNNING_TOILET": 72,
    "PIPE_BURST": 1,
    "UNREGISTERED_OCCUPANCY": 96,
    "OVERLOAD": 1,
    "VOLTAGE_DROP": 3,
    "SENSOR_STUCK": 8,
}


def _add_water(reading: dict[str, Any], liters: float, minutes: float, flow: float) -> None:
    reading["consumptionLiters"] = round(reading["consumptionLiters"] + liters, 1)
    reading["consumptionM3"] = round(reading["consumptionLiters"] / 1000.0, 4)
    reading["activeMinutes"] = min(60.0, max(reading["activeMinutes"], minutes))
    avg = reading["consumptionLiters"] / reading["activeMinutes"] if reading["activeMinutes"] else 0
    reading["avgFlowRateLpm"] = round(avg, 2)
    reading["peakFlowRateLpm"] = round(max(reading["peakFlowRateLpm"], flow, avg), 2)


def _inject(kind: str, sample: Sample, offset: int, rng: random.Random) -> bool:
    """Chèn sự cố như ``synthetic._scenario_hour`` nhưng lên một giờ đo thật."""
    r = sample["reading"]
    start_hour = (
        (datetime.fromisoformat(sample["timestamp"]) - timedelta(hours=1)).astimezone(VN_ZONE).hour
    )
    if kind == "NIGHT_LEAK":
        if 1 <= start_hour <= 4:
            minutes, flow = rng.uniform(45, 60), rng.uniform(0.3, 1.5)
            _add_water(r, minutes * flow, minutes, flow)
            return True
        return False
    if kind == "RUNNING_TOILET":
        flow = rng.uniform(0.3, 0.6)
        _add_water(r, flow * 60, 60, flow)
        return True
    if kind == "PIPE_BURST":
        flow, minutes = rng.uniform(15.0, 25.0), rng.uniform(20, 60)
        _add_water(r, flow * minutes, minutes, flow)
        return True
    if kind == "UNREGISTERED_OCCUPANCY":
        sample["occupantsCount"] = 0
        return True
    if kind == "OVERLOAD":
        peak = rng.uniform(2300.0, 3600.0)
        avg = r["avgPowerW"] + rng.uniform(600.0, 1200.0)
        r.update(
            peakPowerW=round(peak, 1),
            avgPowerW=round(avg, 1),
            consumptionKwh=round(avg / 1000.0, 3),
            maxCurrentA=round(peak / max(r["minVoltageV"], 1.0), 2),
        )
        return True
    if kind == "VOLTAGE_DROP":
        low = rng.uniform(160.0, 188.0)
        r.update(minVoltageV=round(low, 1), avgVoltageV=round(low + rng.uniform(1.0, 5.0), 1))
        return True
    if kind == "SENSOR_STUCK":
        for name in (
            "consumptionKwh",
            "avgPowerW",
            "peakPowerW",
            "maxCurrentA",
            "consumptionLiters",
            "consumptionM3",
            "activeMinutes",
            "avgFlowRateLpm",
            "peakFlowRateLpm",
        ):
            r[name] = 0.0
        return True
    return False


def _event_windows(
    series: list[Sample],
    kind: str,
    count: int,
    rng: random.Random,
    min_start: str | None = None,
) -> list[int]:
    """Chỉ số giờ bắt đầu sự cố: đủ 7 ngày lịch sử, rải đều trên chuỗi thật."""
    times = [datetime.fromisoformat(s["timestamp"]) for s in series]
    first = times[0] + timedelta(days=7)
    if min_start is not None:
        first = max(first, datetime.fromisoformat(min_start))
    length = INJECT_KINDS[kind]
    candidates = []
    for i, t in enumerate(times):
        if t < first:
            continue
        local = (t - timedelta(hours=1)).astimezone(VN_ZONE).hour
        if kind == "NIGHT_LEAK" and local != 0:
            continue
        end = t + timedelta(hours=length + 24)
        if end > times[-1]:
            continue
        if kind == "UNREGISTERED_OCCUPANCY":
            window = [s for s in series[i : i + length] if s["occupantsCount"] > 0]
            if len(window) < length * 0.8:
                continue
        if kind in ("OVERLOAD", "SENSOR_STUCK") and series[i]["occupantsCount"] == 0:
            continue
        candidates.append(i)
    if not candidates:
        return []
    if len(candidates) <= count:
        return candidates
    step = len(candidates) / count
    return [candidates[int(j * step + rng.random() * step)] for j in range(count)]


def build_semi_synthetic(
    real: list[Sample],
    events_per_kind: int = 24,
    inject: bool = True,
    min_start: str | None = None,
) -> list[Sample]:
    series = sorted(real, key=lambda s: s["timestamp"])
    rng = random.Random(INDEPENDENT_SEED)
    samples: list[Sample] = []
    for kind, length in INJECT_KINDS.items():
        starts = _event_windows(series, kind, events_per_kind, rng, min_start)
        for number, start_index in enumerate(starts):
            t0 = datetime.fromisoformat(series[start_index]["timestamp"])
            device = f"REALINJ-{kind}-{number:02d}"
            for sample in series:
                t = datetime.fromisoformat(sample["timestamp"])
                offset = int((t - t0).total_seconds() // 3600)
                if offset < -168 or offset >= length + 24:
                    continue
                copy = json.loads(json.dumps(sample))
                copy["deviceId"] = device
                copy["room_code"] = f"A101-{kind[:3]}{number:02d}"
                copy["is_anomaly"] = False
                if 0 <= offset < length:
                    hit = (
                        _inject(kind, copy, offset, rng)
                        if inject
                        else (
                            kind != "NIGHT_LEAK"
                            or 1 <= (t - timedelta(hours=1)).astimezone(VN_ZONE).hour <= 4
                        )
                    )
                    if hit:
                        copy.update(is_anomaly=True, anomaly_type=kind, event_id=device)
                samples.append(copy)
    return samples


def _profile_comparison(real: list[Sample], normal_all: list[Sample]) -> dict[str, Any]:
    from scipy.stats import ks_2samp, wasserstein_distance  # type: ignore

    out: dict[str, Any] = {}
    for n in sorted({s["occupantsCount"] for s in real}):
        real_n = [s for s in real if s["occupantsCount"] == n]
        sim_n = [s for s in normal_all if s["occupantsCount"] == n]
        if len(real_n) < 48:
            continue
        item: dict[str, Any] = {"realHours": len(real_n), "simHours": len(sim_n)}
        for field, key in (("consumptionKwh", "kwh"), ("consumptionLiters", "liters")):
            rv = np.array([s["reading"][field] for s in real_n])
            sv = np.array([s["reading"][field] for s in sim_n])
            hourly = {"real": [], "sim": []}
            for hour in range(24):
                for label, data in (("real", real_n), ("sim", sim_n)):
                    vals = [
                        s["reading"][field]
                        for s in data
                        if (datetime.fromisoformat(s["timestamp"]) - timedelta(hours=1))
                        .astimezone(VN_ZONE)
                        .hour
                        == hour
                    ]
                    hourly[label].append(float(np.mean(vals)) if vals else None)
            ks = ks_2samp(rv, sv)
            item[key] = {
                "realMean": round(float(rv.mean()), 4),
                "simMean": round(float(sv.mean()), 4),
                "realP95": round(float(np.quantile(rv, 0.95)), 4),
                "simP95": round(float(np.quantile(sv, 0.95)), 4),
                "realZeroShare": round(float(np.mean(rv == 0)), 4),
                "simZeroShare": round(float(np.mean(sv == 0)), 4),
                "wasserstein": round(float(wasserstein_distance(rv, sv)), 4),
                "ksStatistic": round(float(ks.statistic), 4),
                "ksPValue": float(ks.pvalue),
                "hourlyMean": hourly,
            }
        out[str(n)] = item
    return out


def run_real() -> dict[str, Any]:
    if not REAL_FILE.exists():
        run_export_real()
    with gzip.open(REAL_FILE, "rt", encoding="utf-8") as file:
        payload = json.load(file)
    real: list[Sample] = payload["samples"]
    times = sorted(s["timestamp"] for s in real)
    blind_dir = Path(tempfile.mkdtemp(prefix="sdms-real-blind-"))
    service = CONTEXT.real_blind_service(times[0], blind_dir)
    days = (datetime.fromisoformat(times[-1]) - datetime.fromisoformat(times[0])).days + 1

    # (a) Chấm shadow toàn bộ giờ thật bằng model chưa từng thấy các giờ này.
    rows = score(service, real, extra=True)
    for row in rows:
        row["role"] = "normal"
    reason_counts: Counter[str] = Counter()
    for row in rows:
        if row["ml"]:
            for reason in row["reasons"]:
                reason_counts[reason.split("(")[0].split(":")[0].strip()[:60]] += 1
    rule_parts: Counter[str] = Counter()
    for row in rows:
        r = row["reading"]
        if r["peakFlowRateLpm"] >= 12.0:
            rule_parts["peakFlow>=12"] += 1
            if r["peakFlowRateLpm"] > 30.0:
                rule_parts["peakFlow>30(vượt dải cảm biến)"] += 1
        if 1 <= r["hourOfDay"] <= 5 and r["avgFlowRateLpm"] >= 0.2 and r["activeMinutes"] >= 15:
            rule_parts["nightFlow"] += 1
        if r["peakPowerW"] >= 2000:
            rule_parts["overload"] += 1
        if 0 < r["minVoltageV"] < 190 or r["avgVoltageV"] > 242:
            rule_parts["voltage"] += 1
    shadow = {
        "hours": len(rows),
        "days": days,
        "roomDays": round(len(rows) / 24.0, 2),
        "from": times[0],
        "to": times[-1],
        "occupancyHours": dict(Counter(str(s["occupantsCount"]) for s in real)),
        "scan": payload.get("scan"),
        "ai": method_metrics(rows, "ml"),
        "iotRules": method_metrics(rows, "rules"),
        "combined": method_metrics(rows, "combined"),
        "aiAlertReasons": dict(reason_counts.most_common()),
        "iotRuleBreakdown": dict(rule_parts),
        "aiElectricAlertHours": sum(r["mlElectricRisk"] >= ANOMALY_THRESHOLD for r in rows),
        "aiWaterAlertHours": sum(r["mlWaterRisk"] >= ANOMALY_THRESHOLD for r in rows),
        "peakFlowQuantiles": {
            q: round(float(np.quantile([r["reading"]["peakFlowRateLpm"] for r in rows], q)), 2)
            for q in (0.5, 0.9, 0.99)
        },
    }
    for key in ("ai", "iotRules", "combined"):
        shadow[key] = {
            "alertHours": shadow[key]["confusion"]["fp"],
            "alertEpisodes": shadow[key]["alertEpisodes"],
            "alertHoursPerDay": shadow[key]["falseAlertsPerRoomDay"],
        }
    print("[real] shadow", json.dumps({k: shadow[k] for k in ("hours", "ai", "iotRules")}))

    # (b) So sánh phân bố thật và mô phỏng theo cùng số người.
    comparison = _profile_comparison(real, generate_normal())

    # (c) Chèn sự cố lên nền dữ liệu thật (và bản đối chứng không chèn, cùng cửa sổ).
    injected = build_semi_synthetic(real)
    inj_rows = score(service, injected)
    label_rows(inj_rows)
    control = build_semi_synthetic(real, inject=False)
    ctrl_rows = score(service, control)
    label_rows(ctrl_rows)
    semi: dict[str, Any] = {}
    for kind in INJECT_KINDS:
        item = {}
        for method in ("combined", "ml", "rules"):
            for label, data in (("injected", inj_rows), ("control", ctrl_rows)):
                detected, total, delay = _event_recall(data, lambda r, m=method: r[m], kind)
                item[f"{label}_{method}"] = {"detected": detected, "events": total, "delay": delay}
        semi[kind] = item
        print(
            f"[real] inject {kind:<22} AI {item['injected_ml']['detected']}/"
            f"{item['injected_ml']['events']} (control {item['control_ml']['detected']}) | "
            f"AI+IoT {item['injected_combined']['detected']} "
            f"(control {item['control_combined']['detected']})"
        )
    data = {
        "evaluatedModel": service.model_version,
        "shadow": shadow,
        "profileComparison": comparison,
        "semiSynthetic": semi,
    }
    if CONTEXT.key == "v3":
        # Kiểm tra phụ: model đang chạy nguyên bản trên các giờ thật sau lượt train v3.
        exact_rows = score(CONTEXT.service(), real, lambda s: s["timestamp"] > V3_JOB_START)
        for row in exact_rows:
            row["role"] = "normal"
        exact = method_metrics(exact_rows, "combined") if exact_rows else None
        data["deployedAfterTraining"] = {
            "hours": len(exact_rows),
            "alertHours": exact["confusion"]["fp"] if exact else 0,
            "alertHoursPerDay": exact["falseAlertsPerRoomDay"] if exact else None,
        }
    shutil.rmtree(blind_dir, ignore_errors=True)
    write_result("real", data)
    return data


def _reason_group(text: str) -> str:
    groups = (
        ("Lưu lượng nước đỉnh", "peakFlowOutOfRange"),
        ("Lượng nước", "waterOutOfRange"),
        ("Điện năng", "kwhOutOfRange"),
        ("Công suất đỉnh", "peakPowerOutOfRange"),
        ("Nước 24h", "waterBand"),
        ("Điện 24h", "elecBand"),
        ("Dòng nước chảy liên tục", "nightFlow"),
        ("Phát hiện dòng nước duy trì", "continuousFlow"),
        ("Điện áp thấp", "voltage"),
        ("Không ghi nhận điện", "stuck"),
    )
    for prefix, group in groups:
        if text.startswith(prefix):
            return group
    return "other"


SENSOR_MAX_FLOW_LPM = 30.0  # dải đo danh định của YF-S201 (1–30 L/phút)


def _clip_flow(samples: list[Sample]) -> list[Sample]:
    """Giới hạn lưu lượng đỉnh theo dải đo cảm biến (loại xung nhiễu của bộ đếm xung)."""
    out = []
    for sample in samples:
        copy = json.loads(json.dumps(sample))
        reading = copy["reading"]
        reading["peakFlowRateLpm"] = min(reading["peakFlowRateLpm"], SENSOR_MAX_FLOW_LPM)
        reading["avgFlowRateLpm"] = min(reading["avgFlowRateLpm"], SENSOR_MAX_FLOW_LPM)
        out.append(copy)
    return out


def _recalibrate_room(
    deployed: AnomalyDetectionService, train: list[Sample], workdir: Path, margin: float = 0.25
) -> AnomalyDetectionService:
    """Hiệu chỉnh lại cho một phòng thật, giữ nguyên hai Isolation Forest đã train.

    Tính lại trên ``train`` (giờ thật đầu tiên): mức nền B(n), dải bình thường theo số người,
    giá trị lớn nhất từng thấy và bảng phân vị của ``decision_function``. Nhóm số người không có
    trong ``train`` giữ giá trị của model gốc.
    """
    from app.modules.anomaly.feature_builder import OccupancyBaseline
    from app.modules.anomaly.training.trainer import RANGE_FIELDS, quantiles

    source_dir = deployed.models_dir
    manifest = json.loads((source_dir / "model_manifest.json").read_text(encoding="utf-8"))
    kwh: dict[int, list[float]] = defaultdict(list)
    liters: dict[int, list[float]] = defaultdict(list)
    for s in train:
        kwh[s["occupantsCount"]].append(s["reading"]["consumptionKwh"])
        liters[s["occupantsCount"]].append(s["reading"]["consumptionLiters"])
    base_kwh = {int(k): float(v) for k, v in manifest["baseline"]["kwh_per_hour"].items()}
    base_l = {int(k): float(v) for k, v in manifest["baseline"]["liters_per_hour"].items()}
    for n in kwh:
        base_kwh[n] = max(float(np.mean(kwh[n])), 1e-4)
        base_l[n] = max(float(np.mean(liters[n])), 1e-2)
    baseline = OccupancyBaseline(base_kwh, base_l)

    vectors: tuple[list[np.ndarray], list[np.ndarray]] = ([], [])
    band: dict[str, dict[int, list[float]]] = {
        "electricity": defaultdict(list),
        "water": defaultdict(list),
    }
    observed: dict[str, dict[int, dict[str, float]]] = {"electricity": {}, "water": {}}
    for series in group_by_series(train).values():
        for sample, request in iter_requests(series):
            e, w, stats = build_feature_vectors(
                request.reading, request.history, request.masterContext, baseline
            )
            vectors[0].append(e)
            vectors[1].append(w)
            n = sample["occupantsCount"]
            if len(request.history) >= 23:
                band["electricity"][n].append(stats["elec_24h_log_ratio"])
                band["water"][n].append(stats["water_24h_log_ratio"])
            for kind, fields in RANGE_FIELDS.items():
                by_n = observed[kind].setdefault(n, {})
                for name in fields:
                    by_n[name] = max(by_n.get(name, 0.0), float(sample["reading"][name]))
    calibration = {
        "electricity": quantiles(
            deployed.bundle.elec_model.decision_function(np.array(vectors[0], dtype=np.float32))
        ),
        "water": quantiles(
            deployed.bundle.water_model.decision_function(np.array(vectors[1], dtype=np.float32))
        ),
    }
    manifest["model_version"] = f"{manifest['model_version']}-recal-A101"
    manifest["calibration"] = calibration
    manifest["baseline"] = baseline.to_manifest()
    for kind in ("electricity", "water"):
        for n, values in band[kind].items():
            manifest["baseline_band"][kind][str(n)] = round(float(np.max(values)) + margin, 4)
        for n, values in observed[kind].items():
            manifest["observed_max"][kind][str(n)] = values
    workdir.mkdir(parents=True, exist_ok=True)
    for artifact in manifest["artifacts"].values():
        shutil.copy(source_dir / artifact["file"], workdir / artifact["file"])
    (workdir / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    service = AnomalyDetectionService(workdir)
    if not service.models_verified:
        raise RuntimeError("Recalibrated bundle is not loadable")
    return service


def run_real_adapt(train_fraction: float = 0.5) -> dict[str, Any]:
    """Chia thời gian dữ liệu thật: nửa đầu để hiệu chỉnh, nửa sau để đánh giá.

    Ba biến thể trên cùng nửa sau: (V0) model được đánh giá (chưa thấy nửa sau) nguyên bản;
    (V1) thêm giới hạn lưu lượng
    đỉnh theo dải đo cảm biến; (V2) V1 + hiệu chỉnh lại theo phòng trên nửa đầu. Mỗi biến thể đo
    số giờ cảnh báo/ngày (chưa có nhãn) và recall khi chèn sự cố lên nền thật của nửa sau, kèm
    bản đối chứng không chèn ở cùng cửa sổ.
    """
    with gzip.open(REAL_FILE, "rt", encoding="utf-8") as file:
        real: list[Sample] = sorted(json.load(file)["samples"], key=lambda s: s["timestamp"])
    cut = real[int(len(real) * train_fraction)]["timestamp"]
    blind_dir = Path(tempfile.mkdtemp(prefix="sdms-real-blind-"))
    deployed = CONTEXT.real_blind_service(cut, blind_dir)
    workdir = Path(tempfile.mkdtemp(prefix="sdms-real-recal-"))
    clipped = _clip_flow(real)
    recal = _recalibrate_room(deployed, [s for s in clipped if s["timestamp"] < cut], workdir)
    # Ngưỡng luật lưu lượng IoT theo phòng: lưu lượng đỉnh lớn nhất của giờ thật dùng hiệu chỉnh.
    room_flow = max(
        12.0, max(s["reading"]["peakFlowRateLpm"] for s in clipped if s["timestamp"] < cut)
    )

    def room_rule(reading: Any) -> bool:
        return (
            reading.peakPowerW >= 2000.0
            or (0 < reading.minVoltageV < 190.0)
            or reading.avgVoltageV > 242.0
            or reading.peakFlowRateLpm > room_flow
            or (
                1 <= reading.hourOfDay <= 5
                and reading.avgFlowRateLpm >= 0.2
                and reading.activeMinutes >= 15
            )
        )

    variants = {
        "V0_original": (deployed, real, rule_alert),
        "V1_clipFlow": (deployed, clipped, rule_alert),
        "V2_clipFlow_recal": (recal, clipped, rule_alert),
        "V3_clipFlow_recal_roomRule": (recal, clipped, room_rule),
    }
    results: dict[str, Any] = {
        "evaluatedModel": deployed.model_version,
        "cut": cut,
        "trainHours": sum(s["timestamp"] < cut for s in real),
        "evalHours": sum(s["timestamp"] >= cut for s in real),
        "variants": {},
    }
    results["roomFlowThreshold"] = room_flow
    for name, (service, data, rule) in variants.items():
        rows = score(service, data, lambda s: s["timestamp"] >= cut, extra=True, rule=rule)
        reasons: Counter[str] = Counter()
        for row in rows:
            if row["ml"]:
                reasons.update({_reason_group(text) for text in row["reasons"]})
        for row in rows:
            row["role"] = "normal"
        shadow = {
            m: {
                "alertHours": method_metrics(rows, m)["confusion"]["fp"],
                "alertEpisodes": method_metrics(rows, m)["alertEpisodes"],
                "alertHoursPerDay": method_metrics(rows, m)["falseAlertsPerRoomDay"],
            }
            for m in ("ml", "rules", "combined")
        }
        injected = build_semi_synthetic(data, min_start=cut)
        control = build_semi_synthetic(data, inject=False, min_start=cut)
        inj_rows = score(service, injected, rule=rule)
        ctrl_rows = score(service, control, rule=rule)
        label_rows(inj_rows)
        label_rows(ctrl_rows)
        semi = {}
        for kind in INJECT_KINDS:
            semi[kind] = {}
            for method in ("combined", "ml"):
                d, t, delay = _event_recall(inj_rows, lambda r, m=method: r[m], kind)
                c, _, _ = _event_recall(ctrl_rows, lambda r, m=method: r[m], kind)
                semi[kind][method] = {"detected": d, "events": t, "delay": delay, "control": c}
        results["variants"][name] = {
            "shadow": shadow,
            "aiAlertReasons": dict(reasons.most_common()),
            "semiSynthetic": semi,
        }
        line = " ".join(
            f"{k[:6]}={v['ml']['detected']}/{v['ml']['events']}(c{v['ml']['control']})"
            for k, v in semi.items()
        )
        print(
            f"[adapt] {name:<20} AI/day={shadow['ml']['alertHoursPerDay']} "
            f"IoT/day={shadow['rules']['alertHoursPerDay']} "
            f"all/day={shadow['combined']['alertHoursPerDay']} | {line} | {dict(reasons)}"
        )
    shutil.rmtree(workdir, ignore_errors=True)
    shutil.rmtree(blind_dir, ignore_errors=True)
    write_result("real_adapt", results)
    return results


# ---------------------------------------------------------------------------------------------


class MainResults:
    """Bảng kết quả chính: model được đánh giá trên bộ độc lập và ứng viên của cổng trên tập 1+2.

    Model v3 học 100% dữ liệu nên đã thấy tập 1; số trên tập 1+2 vì vậy lấy từ ứng viên ``split``
    (cùng dữ liệu, cùng cấu hình) đúng như cổng chất lượng của lượt train đã dùng.
    """

    BOOTSTRAP = 200

    @staticmethod
    def _slim(report: dict[str, Any]) -> dict[str, Any]:
        charts = report.get("charts", {})
        return {
            "overall": report["overall"],
            "mildSensitivity": report["mildSensitivity"],
            "byKind": report["byKind"],
            "falseAlertsByOccupancy": report["falseAlertsByOccupancy"],
            "falseAlertsBySplit": report["falseAlertsBySplit"],
            "evaluatedHours": report["evaluatedHours"],
            "confidence": charts.get("confidence"),
            "scoreHistogram": charts.get("scoreHistogram"),
            "thresholdSweep": charts.get("thresholdSweep"),
        }

    def run(self) -> dict[str, Any]:
        from app.modules.anomaly.training.jobs import held_out_filter
        from app.modules.anomaly.training.metrics import evaluate_detailed

        normal, keep, scenarios = independent_sets()
        independent = evaluate_detailed(CONTEXT.service(), normal, scenarios, keep, self.BOOTSTRAP)
        normal_all = CONTEXT.normal_all()
        workdir = Path(tempfile.mkdtemp(prefix="sdms-main-split-"))
        manifest = train_models(
            normal_all, workdir, "selection-candidate", CONTEXT.train_config(), "split"
        )
        selection = evaluate_detailed(
            AnomalyDetectionService(workdir),
            normal_all,
            generate_evaluation_anomalies(seed=SELECTION_SEED),
            held_out_filter(manifest),
            self.BOOTSTRAP,
        )
        shutil.rmtree(workdir, ignore_errors=True)
        data = {
            "trainingMode": CONTEXT.train_mode,
            "trainHours": CONTEXT.manifest()["train_samples_count"],
            "trainHoursBySource": CONTEXT.manifest()["dataset"]["samples_by_source"],
            "independent": self._slim(independent),
            "selectionCandidate": self._slim(selection),
        }
        for name in ("independent", "selectionCandidate"):
            combined = data[name]["overall"]["combined"]
            print(
                f"[main] {name:<18} R={combined['detectedEvents']}/{combined['events']} "
                f"P={combined['precision']:.4f} F1={combined['f1']:.4f} "
                f"FA={combined['falseAlertsPerRoomDay']:.4f} PR-AUC={combined['prAuc']:.3f}"
            )
        write_result("main", data)
        return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "baselines",
            "sensitivity",
            "ood",
            "mild",
            "export-real",
            "real",
            "real-adapt",
            "export-v3-training",
            "rebuild-v3",
            "main-results",
            "all",
        ],
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--model", choices=ExperimentContext.MODELS, default="v3")
    args = parser.parse_args()
    # Log có tiếng Việt; trên Windows stdout ghi ra file mặc định là cp1252 và in sẽ lỗi.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", line_buffering=True)
    global CONTEXT
    CONTEXT = ExperimentContext(args.model)
    start = time.time()
    if args.command == "export-v3-training":
        V3TrainingSnapshot().export()
    if args.command == "rebuild-v3":
        V3TrainingSnapshot().rebuild()
    if args.command in ("main-results", "all"):
        MainResults().run()
    if args.command in ("baselines", "all"):
        run_baselines()
    if args.command in ("sensitivity", "all"):
        run_sensitivity(args.workers)
    if args.command in ("ood", "all"):
        run_ood()
    if args.command in ("mild", "all"):
        run_mild()
    if args.command == "export-real":
        run_export_real()
    if args.command in ("real", "all"):
        run_real()
    if args.command in ("real-adapt", "all"):
        run_real_adapt()
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
