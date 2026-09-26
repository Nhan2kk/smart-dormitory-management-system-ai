"""Anomaly detection service evaluating Isolation Forest models and generating XAI explanations."""

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any
import numpy as np

from app.modules.anomaly.feature_builder import (
    ELECTRICITY_FEATURE_NAMES, WATER_FEATURE_NAMES, build_feature_vectors,
)
from app.modules.anomaly.schemas import (
    AnomalyPredictRequest,
    AnomalyPredictResponse,
)

logger = logging.getLogger(__name__)


class AnomalyDetectionService:
    def __init__(self, models_dir: Path | None = None) -> None:
        if models_dir is None:
            self.models_dir = Path(__file__).parent / "models"
        else:
            self.models_dir = models_dir

        self.elec_model = None
        self.water_model = None
        self.model_version = "fallback_rules_only"
        self.models_verified = False
        self._load_models()

    def _load_models(self) -> None:
        try:
            import joblib

            manifest_path = self.models_dir / "model_manifest.json"
            if not manifest_path.exists():
                raise FileNotFoundError("model_manifest.json is required")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest.get("features", {}).get("electricity") != ELECTRICITY_FEATURE_NAMES
                    or manifest.get("features", {}).get("water") != WATER_FEATURE_NAMES):
                raise ValueError("Model feature schema differs from the current feature builder")
            self.model_version = manifest["model_version"]

            def verified_artifact(name: str) -> Path:
                metadata = manifest["artifacts"][name]
                path = self.models_dir / metadata["file"]
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual != metadata["sha256"]:
                    raise ValueError(f"Checksum mismatch for {path.name}")
                return path

            elec_path = verified_artifact("isolation_forest_electricity")
            water_path = verified_artifact("isolation_forest_water")
            self.elec_model = joblib.load(elec_path)
            self.water_model = joblib.load(water_path)
            self.models_verified = True
        except Exception as exc:
            logger.error("Could not load verified anomaly models: %s", exc)
            self.elec_model = None
            self.water_model = None
            self.models_verified = False

    def predict(self, request: AnomalyPredictRequest) -> AnomalyPredictResponse:
        elec_vec, water_vec, stats = build_feature_vectors(
            request.reading, request.history, request.masterContext
        )

        reasons: list[str] = []
        used_fallback = not self.models_verified

        # 1. Electricity ML Risk
        if self.elec_model is not None:
            try:
                dec_score = float(self.elec_model.decision_function(elec_vec.reshape(1, -1))[0])
                # decision_function > 0 is inlier (normal), < 0 is outlier (anomaly)
                elec_risk = 1.0 / (1.0 + np.exp((dec_score - 0.02) * 35.0))
            except Exception:
                used_fallback = True
                elec_risk = self._heuristic_electric_risk(stats, request.reading)
        else:
            elec_risk = self._heuristic_electric_risk(stats, request.reading)

        # 2. Water ML Risk
        if self.water_model is not None:
            try:
                dec_score = float(self.water_model.decision_function(water_vec.reshape(1, -1))[0])
                water_risk = 1.0 / (1.0 + np.exp((dec_score - 0.02) * 35.0))
            except Exception:
                used_fallback = True
                water_risk = self._heuristic_water_risk(stats, request.reading)
        else:
            water_risk = self._heuristic_water_risk(stats, request.reading)

        # Domain-informed guardrails
        if request.reading.minVoltageV > 0 and request.reading.minVoltageV < 190.0:
            elec_risk = max(elec_risk, 0.75)
            reasons.append(f"Điện áp thấp bất thường ({request.reading.minVoltageV:.1f}V < 190V) gây nguy cơ sụt áp hệ thống.")

        if (1 <= request.reading.hourOfDay <= 5) and request.reading.avgFlowRateLpm >= 0.2 and request.reading.activeMinutes >= 15:
            water_risk = max(water_risk, 0.80)
            reasons.append(f"Dòng nước chảy liên tục ({request.reading.activeMinutes} phút, {request.reading.avgFlowRateLpm:.2f} L/phút) trong khung giờ đêm (1h-5h).")

        # Clamp risks to [0.0, 1.0]
        elec_risk = float(np.clip(elec_risk, 0.0, 1.0))
        water_risk = float(np.clip(water_risk, 0.0, 1.0))

        # Overall ML Risk Score
        ml_risk_score = float(max(elec_risk, water_risk))

        # 3. Generate Explainable AI (XAI) Reasons
        if elec_risk >= 0.65:
            ratio = stats["elec_ratio_24h"]
            if ratio >= 2.0:
                reasons.append(
                    f"Điện năng tiêu thụ ({stats['elec_consumption']:.2f} kWh) gấp {ratio:.1f} lần "
                    f"mức trung bình 24h qua ({stats['elec_24h_mean']:.2f} kWh)."
                )
            if request.reading.peakPowerW >= 1800.0:
                reasons.append(
                    f"Công suất đỉnh {request.reading.peakPowerW:.0f}W đạt mức cao bất thường đối với phòng {stats['occupants']} người."
                )

        if water_risk >= 0.65:
            ratio = stats["water_ratio_24h"]
            if ratio >= 2.0:
                reasons.append(
                    f"Lượng nước tiêu thụ ({stats['water_consumption']:.1f} Lít) gấp {ratio:.1f} lần "
                    f"mức trung bình 24h qua ({stats['water_24h_mean']:.1f} Lít)."
                )
            if stats["consecutive_water_hours"] >= 2:
                reasons.append(
                    f"Phát hiện dòng nước duy trì liên tục qua {stats['consecutive_water_hours']} giờ (nguy cơ rò rỉ van/bồn cầu)."
                )

        is_anomaly = ml_risk_score >= 0.70

        return AnomalyPredictResponse(
            mlElectricRisk=round(elec_risk, 3),
            mlWaterRisk=round(water_risk, 3),
            mlRiskScore=round(ml_risk_score, 3),
            reasons=reasons,
            modelVersion=self.model_version,
            isAnomaly=is_anomaly,
            isFallback=used_fallback,
        )

    def _heuristic_electric_risk(self, stats: dict[str, Any], reading: Any) -> float:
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

    def _heuristic_water_risk(self, stats: dict[str, Any], reading: Any) -> float:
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


anomaly_service = AnomalyDetectionService()
