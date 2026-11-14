"""Anomaly detection service evaluating Isolation Forest models and generating XAI explanations."""

import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.modules.anomaly.feature_builder import (
    ELECTRICITY_FEATURE_NAMES,
    WATER_FEATURE_NAMES,
    OccupancyBaseline,
    build_feature_vectors,
)
from app.modules.anomaly.schemas import (
    AnomalyPredictRequest,
    AnomalyPredictResponse,
)
from app.modules.anomaly.training.registry import ModelRegistry

logger = logging.getLogger(__name__)

BUNDLED_MODELS_DIR = Path(__file__).parent / "models"

ANOMALY_THRESHOLD = 0.70
# Dải bình thường theo số người chỉ đánh giá khi đã có gần đủ 24 giờ lịch sử.
BAND_MIN_HISTORY_HOURS = 23
# Giá trị vượt quá giá trị lớn nhất từng thấy của nhóm cùng số người x hệ số này thì coi là ngoài
# phạm vi.
RANGE_MARGIN = 1.15
RANGE_LABELS = {
    "consumptionKwh": ("điện năng", "kWh"),
    "peakPowerW": ("công suất đỉnh", "W"),
    "consumptionLiters": ("lượng nước", "L"),
    "peakFlowRateLpm": ("lưu lượng nước đỉnh", "L/phút"),
}
# Điểm rủi ro gán cho các phân vị của decision_function trên tập hiệu chỉnh (dữ liệu bình thường):
# p50 -> 0.05, p5 -> 0.20, p1 -> 0.35, p0.1 -> 0.55; chỉ khi thấp hơn mọi mẫu bình thường đã thấy
# mới chạm ngưỡng cảnh báo 0.70, càng xa càng tiến về 1.0. Giữ cảnh báo giả ở mức vài phần trăm
# phòng/ngày.
CALIBRATION_RISKS = {"p50": 0.05, "p05": 0.20, "p01": 0.35, "p001": 0.55, "min": ANOMALY_THRESHOLD}


def decision_to_risk(scores: np.ndarray, calibration: dict[str, float] | None) -> np.ndarray:
    """Đổi decision_function (lớn = bình thường) sang rủi ro 0..1 theo phân vị đã hiệu chỉnh."""
    scores = np.asarray(scores, dtype=float)
    if not calibration:
        # Artifact cũ không có hiệu chỉnh: giữ ánh xạ sigmoid trước đây.
        return 1.0 / (1.0 + np.exp((scores - 0.02) * 35.0))
    names = ["min", "p001", "p01", "p05", "p50"]
    knots_x = np.array([calibration[name] for name in names], dtype=float)
    knots_y = np.array([CALIBRATION_RISKS[name] for name in names], dtype=float)
    knots_x = np.maximum.accumulate(knots_x)  # np.interp cần x tăng dần
    risk = np.interp(scores, knots_x, knots_y)
    below = scores < knots_x[0]
    span = max(knots_x[2] - knots_x[0], 1e-6)
    risk[below] = CALIBRATION_RISKS["min"] + 0.30 * np.minimum(
        1.0, (knots_x[0] - scores[below]) / span
    )
    clipped: np.ndarray = np.clip(risk, 0.0, 1.0)
    return clipped


@dataclass(frozen=True)
class ModelBundle:
    """Toàn bộ trạng thái của một phiên bản model; được thay nguyên khối khi áp dụng model mới."""

    models_dir: Path
    elec_model: Any = None
    water_model: Any = None
    calibration: dict[str, dict[str, float]] = field(default_factory=dict)
    baseline: OccupancyBaseline | None = None
    baseline_band: dict[str, dict[int, float]] = field(default_factory=dict)
    observed_max: dict[str, dict[int, dict[str, float]]] = field(default_factory=dict)
    model_version: str = "fallback_rules_only"
    created_at: str | None = None
    verified: bool = False
    error: str | None = None


def load_bundle(models_dir: Path) -> ModelBundle:
    """Nạp và kiểm tra model trong ``models_dir``; lỗi thì trả về bundle dự phòng chỉ dùng luật."""
    try:
        import joblib  # type: ignore[import-untyped]

        manifest_path = models_dir / "model_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError("model_manifest.json is required")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("features", {}).get("electricity") != ELECTRICITY_FEATURE_NAMES
            or manifest.get("features", {}).get("water") != WATER_FEATURE_NAMES
        ):
            raise ValueError("Model feature schema differs from the current feature builder")

        def verified_artifact(name: str) -> Path:
            metadata = manifest["artifacts"][name]
            path: Path = models_dir / metadata["file"]
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != metadata["sha256"]:
                raise ValueError(f"Checksum mismatch for {path.name}")
            return path

        elec_model = joblib.load(verified_artifact("isolation_forest_electricity"))
        water_model = joblib.load(verified_artifact("isolation_forest_water"))
        _warn_on_library_mismatch(manifest.get("library_versions", {}))
        return ModelBundle(
            models_dir=models_dir,
            elec_model=elec_model,
            water_model=water_model,
            calibration=manifest.get("calibration", {}),
            baseline=OccupancyBaseline.from_manifest(manifest.get("baseline")),
            baseline_band={
                kind: {int(n): float(limit) for n, limit in limits.items()}
                for kind, limits in manifest.get("baseline_band", {}).items()
            },
            observed_max={
                kind: {int(n): values for n, values in by_n.items()}
                for kind, by_n in manifest.get("observed_max", {}).items()
            },
            model_version=manifest["model_version"],
            created_at=manifest.get("created_at"),
            verified=True,
        )
    except Exception as exc:
        logger.error("Could not load verified anomaly models from %s: %s", models_dir, exc)
        return ModelBundle(models_dir=models_dir, error=str(exc))


def _warn_on_library_mismatch(trained_with: dict[str, str]) -> None:
    """Model pickle có thể sai lệch nếu chạy bằng phiên bản thư viện khác lúc train."""
    import joblib
    import sklearn  # type: ignore[import-untyped]

    running = {
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }
    for name, version in trained_with.items():
        if running.get(name) != version:
            logger.warning(
                "Model trained with %s %s but running %s; retrain or pin requirements",
                name,
                version,
                running.get(name),
            )


class AnomalyDetectionService:
    def __init__(self, models_dir: Path | None = None) -> None:
        self._bundle = load_bundle(models_dir if models_dir is not None else BUNDLED_MODELS_DIR)

    @property
    def bundle(self) -> ModelBundle:
        return self._bundle

    @property
    def models_dir(self) -> Path:
        return self._bundle.models_dir

    @property
    def models_verified(self) -> bool:
        return self._bundle.verified

    @property
    def model_version(self) -> str:
        return self._bundle.model_version

    @property
    def baseline(self) -> OccupancyBaseline | None:
        return self._bundle.baseline

    def reload(self, models_dir: Path) -> bool:
        """Áp dụng model trong ``models_dir`` nếu nạp và kiểm tra được; không thì giữ model cũ.

        Request đang chấm dở vẫn dùng bundle cũ vì mỗi lượt chấm lấy bundle một lần ở đầu.
        """
        bundle = load_bundle(models_dir)
        if not bundle.verified:
            return False
        self._bundle = bundle
        logger.info("Activated anomaly model %s from %s", bundle.model_version, models_dir)
        return True

    def predict(self, request: AnomalyPredictRequest) -> AnomalyPredictResponse:
        return self.predict_many([request])[0]

    def predict_many(self, requests: list[AnomalyPredictRequest]) -> list[AnomalyPredictResponse]:
        """Chấm nhiều bản ghi một lượt (dùng cho đánh giá).

        Kết quả giống gọi ``predict`` cho từng bản ghi.
        """
        if not requests:
            return []
        bundle = self._bundle  # cố định một phiên bản model cho cả lượt chấm
        built = [
            build_feature_vectors(
                request.reading, request.history, request.masterContext, bundle.baseline
            )
            for request in requests
        ]
        elec_risks, elec_fallback = self._model_risks(
            bundle,
            bundle.elec_model,
            np.stack([item[0] for item in built]),
            "electricity",
            lambda i: self._heuristic_electric_risk(built[i][2], requests[i].reading),
        )
        water_risks, water_fallback = self._model_risks(
            bundle,
            bundle.water_model,
            np.stack([item[1] for item in built]),
            "water",
            lambda i: self._heuristic_water_risk(built[i][2]),
        )
        used_fallback = not bundle.verified or elec_fallback or water_fallback
        return [
            self._response(
                bundle,
                request,
                built[i][2],
                float(elec_risks[i]),
                float(water_risks[i]),
                used_fallback,
            )
            for i, request in enumerate(requests)
        ]

    @staticmethod
    def _model_risks(
        bundle: ModelBundle,
        model: Any,
        matrix: np.ndarray,
        kind: str,
        heuristic: Callable[[int], float],
    ) -> tuple[np.ndarray, bool]:
        if model is not None:
            try:
                scores = model.decision_function(matrix)
                return decision_to_risk(scores, bundle.calibration.get(kind)), False
            except Exception as exc:
                logger.warning("%s model scoring failed, using heuristic: %s", kind, exc)
        return np.array([heuristic(i) for i in range(len(matrix))], dtype=float), True

    def _response(
        self,
        bundle: ModelBundle,
        request: AnomalyPredictRequest,
        stats: dict[str, Any],
        elec_risk: float,
        water_risk: float,
        used_fallback: bool,
    ) -> AnomalyPredictResponse:
        reading = request.reading
        reasons: list[str] = []

        # Domain-informed guardrails
        if reading.minVoltageV > 0 and reading.minVoltageV < 190.0:
            elec_risk = max(elec_risk, 0.75)
            reasons.append(
                f"Điện áp thấp bất thường ({reading.minVoltageV:.1f}V < 190V) "
                "gây nguy cơ sụt áp hệ thống."
            )

        elec_band_risk = self._band_risk(
            bundle,
            "electricity",
            stats["occupants"],
            stats["elec_24h_log_ratio"],
            stats["elec_1h_log_ratio"],
            stats,
        )
        if elec_band_risk > 0:
            elec_risk = max(elec_risk, elec_band_risk)
            reasons.append(
                f"Điện 24h qua gấp {stats['elec_24h_vs_expected']:.1f} lần mức nền của phòng "
                f"{stats['occupants']} người, vượt dải bình thường đã học"
                + (
                    " (phòng không có sinh viên cư trú nhưng có tiêu thụ)."
                    if stats["occupants"] == 0
                    else "."
                )
            )
        water_band_risk = self._band_risk(
            bundle,
            "water",
            stats["occupants"],
            stats["water_24h_log_ratio"],
            stats["water_1h_log_ratio"],
            stats,
        )
        if water_band_risk > 0:
            water_risk = max(water_risk, water_band_risk)
            reasons.append(
                f"Nước 24h qua gấp {stats['water_24h_vs_expected']:.1f} lần mức nền của phòng "
                f"{stats['occupants']} người, vượt dải bình thường đã học"
                + (
                    " (phòng không có sinh viên cư trú nhưng có dùng nước)."
                    if stats["occupants"] == 0
                    else "."
                )
            )

        for kind, name, value in self._out_of_range(bundle, stats["occupants"], reading):
            label, unit = RANGE_LABELS[name]
            if kind == "electricity":
                elec_risk = max(elec_risk, 0.80)
            else:
                water_risk = max(water_risk, 0.80)
            reasons.append(
                f"{label.capitalize()} {value:.2f} {unit} vượt mức cao nhất từng ghi nhận "
                f"của phòng {stats['occupants']} người trong dữ liệu bình thường."
            )

        if reading.consumptionKwh == 0 and reading.avgPowerW == 0 and reading.peakPowerW == 0:
            # Phòng nào cũng có điện chờ vài W; bằng 0 tuyệt đối là dấu hiệu công tơ/cảm biến đứng.
            elec_risk = max(elec_risk, 0.75)
            reasons.append(
                "Không ghi nhận điện năng, kể cả điện chờ: nghi công tơ hoặc cảm biến bị đứng."
            )

        if (
            (1 <= reading.hourOfDay <= 5)
            and reading.avgFlowRateLpm >= 0.2
            and reading.activeMinutes >= 15
        ):
            water_risk = max(water_risk, 0.80)
            reasons.append(
                f"Dòng nước chảy liên tục ({reading.activeMinutes} phút, "
                f"{reading.avgFlowRateLpm:.2f} L/phút) trong khung giờ đêm (1h-5h)."
            )

        elec_risk = float(np.clip(elec_risk, 0.0, 1.0))
        water_risk = float(np.clip(water_risk, 0.0, 1.0))
        ml_risk_score = max(elec_risk, water_risk)

        # Explainable AI (XAI) reasons
        if elec_risk >= 0.65:
            ratio = stats["elec_ratio_24h"]
            # Trung bình 24h gần 0 (phòng trống) làm tỷ lệ vô nghĩa; khi đó dùng lý do theo mức nền.
            if ratio >= 2.0 and stats["elec_24h_mean"] >= 0.01:
                reasons.append(
                    f"Điện năng tiêu thụ ({stats['elec_consumption']:.2f} kWh) gấp {ratio:.1f} lần "
                    f"mức trung bình 24h qua ({stats['elec_24h_mean']:.2f} kWh)."
                )
            if reading.peakPowerW >= 1800.0:
                reasons.append(
                    f"Công suất đỉnh {reading.peakPowerW:.0f}W đạt mức cao bất thường "
                    f"đối với phòng {stats['occupants']} người."
                )

        if water_risk >= 0.65:
            ratio = stats["water_ratio_24h"]
            if ratio >= 2.0 and stats["water_24h_mean"] >= 1.0:
                reasons.append(
                    f"Lượng nước tiêu thụ ({stats['water_consumption']:.1f} Lít) "
                    f"gấp {ratio:.1f} lần "
                    f"mức trung bình 24h qua ({stats['water_24h_mean']:.1f} Lít)."
                )
            # Phòng có người thì giờ nào cũng có thể dùng nước; "chảy liên tục" chỉ đáng ngờ
            # khi phòng trống hoặc vào ban đêm (1h-5h), lúc bình thường gần như không ai dùng nước.
            night = 1 <= reading.hourOfDay <= 5
            if stats["consecutive_water_hours"] >= 2 and (stats["occupants"] == 0 or night):
                reasons.append(
                    f"Phát hiện dòng nước duy trì liên tục qua "
                    f"{stats['consecutive_water_hours']} giờ (nguy cơ rò rỉ van/bồn cầu)."
                )

        return AnomalyPredictResponse(
            mlElectricRisk=round(elec_risk, 3),
            mlWaterRisk=round(water_risk, 3),
            mlRiskScore=round(ml_risk_score, 3),
            reasons=reasons,
            modelVersion=bundle.model_version,
            isAnomaly=ml_risk_score >= ANOMALY_THRESHOLD,
            isFallback=used_fallback,
        )

    @staticmethod
    def _out_of_range(
        bundle: ModelBundle, occupants: int, reading: Any
    ) -> list[tuple[str, str, float]]:
        hits = []
        for kind, by_n in bundle.observed_max.items():
            if not by_n:
                continue
            nearest = min(by_n, key=lambda n: (abs(n - occupants), -n))
            for name, maximum in by_n[nearest].items():
                value = float(getattr(reading, name))
                if maximum > 0 and value > maximum * RANGE_MARGIN:
                    hits.append((kind, name, value))
        return hits

    @staticmethod
    def _band_risk(
        bundle: ModelBundle,
        kind: str,
        occupants: int,
        log_ratio: float,
        hour_log_ratio: float,
        stats: dict[str, Any],
    ) -> float:
        """Rủi ro khi tiêu thụ 24h vượt dải bình thường của nhóm cùng số người (0 nếu trong dải).

        Chỉ tính khi giờ hiện tại cũng cao hơn mức nền, để cảnh báo không kéo dài cả ngày
        sau khi sự cố đã hết.
        """
        limits = bundle.baseline_band.get(kind)
        if not limits or stats["history_hours"] < BAND_MIN_HISTORY_HOURS or hour_log_ratio <= 0:
            return 0.0
        nearest = min(limits, key=lambda n: (abs(n - occupants), n))
        excess = log_ratio - limits[nearest]
        if excess <= 0:
            return 0.0
        return min(0.95, 0.75 + 0.2 * excess / 0.7)

    @staticmethod
    def _heuristic_electric_risk(stats: dict[str, Any], reading: Any) -> float:
        ratio = stats["elec_ratio_24h"]
        peak = reading.peakPowerW
        risk = 0.1
        if ratio >= 3.0:
            risk = max(risk, 0.85)
        elif ratio >= 2.0:
            risk = max(risk, 0.65)
        elif ratio >= 1.5:
            risk = max(risk, 0.40)

        if peak >= 2200.0:
            risk = max(risk, 0.90)
        elif peak >= 1800.0:
            risk = max(risk, 0.70)
        return risk

    @staticmethod
    def _heuristic_water_risk(stats: dict[str, Any]) -> float:
        ratio = stats["water_ratio_24h"]
        consecutive = stats["consecutive_water_hours"]
        risk = 0.1
        if ratio >= 3.0:
            risk = max(risk, 0.85)
        elif ratio >= 2.0:
            risk = max(risk, 0.65)

        if consecutive >= 3:
            risk = max(risk, 0.80)
        elif consecutive >= 2:
            risk = max(risk, 0.60)
        return risk


def _create_registry() -> ModelRegistry:
    from app.core.settings import get_settings

    store = get_settings().anomaly_model_store_dir.strip()
    return ModelRegistry(Path(store) if store else None, BUNDLED_MODELS_DIR)


def _startup_service(registry: ModelRegistry) -> AnomalyDetectionService:
    """Ưu tiên model đã train lại và đang áp dụng; không nạp được thì dùng model đóng sẵn."""
    service = AnomalyDetectionService()
    active_dir = registry.active_dir()
    if active_dir != BUNDLED_MODELS_DIR and not service.reload(active_dir):
        logger.error("Active retrained model is not loadable; using bundled model instead")
    return service


model_registry = _create_registry()
anomaly_service = _startup_service(model_registry)
