"""Evaluation script for IoT Anomaly Models.

Evaluates trained Isolation Forest models against:
1. Held-out UNSEEN normal test samples from data/iot/synthetic_test_normal.json
2. Synthetic anomaly test samples from data/iot/synthetic_anomalies.json

Features:
- Builds historical rolling windows (up to 168 hours) to prevent training-serving skew
- Generates TWO distinct metric tables: REAL (A101 hardware) vs. SIMULATED fleet
- Reports Confusion Matrix, Precision, Recall, F1-Score, and Anomaly Type Breakdown
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.anomaly.service import AnomalyDetectionService
from app.modules.anomaly.schemas import (
    AnomalyPredictRequest,
    ReadingPayload,
    HistoryItem,
    MasterContext,
)
from scripts.iot.provenance import verified_source

DATA_DIR = PROJECT_ROOT / "data" / "iot"
MODELS_DIR = PROJECT_ROOT / "app" / "modules" / "anomaly" / "models"


def sample_source_is_real(sample: dict) -> bool:
    """Only measured hardware records may enter the REAL metrics table."""
    return (sample.get("dataSource") == "REAL"
            and sample.get("deviceId") == "ESP32_IOT_01"
            and sample.get("room_code") == "A101"
            and "simulationSeed" not in sample
            and "scenarioId" not in sample)


def calculate_metrics(y_true, y_pred, label="Evaluation"):
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)

    total = len(y_true)
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"\n=======================================================")
    print(f" METRIC TABLE: {label.upper()}")
    print(f"=======================================================")
    print(f" Total Samples Evaluated : {total}")
    print(f" True Positives (TP)     : {tp}")
    print(f" False Positives (FP)    : {fp}")
    print(f" True Negatives (TN)     : {tn}")
    print(f" False Negatives (FN)    : {fn}")
    print(f"-------------------------------------------------------")
    print(f" Accuracy                : {accuracy * 100:.2f}%")
    print(f" Precision               : {precision * 100:.2f}%")
    print(f" Recall                  : {recall * 100:.2f}%")
    print(f" F1-Score                : {f1:.4f}")
    print(f"=======================================================\n")
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def evaluate():
    service = AnomalyDetectionService(models_dir=MODELS_DIR)
    if not service.models_verified:
        raise RuntimeError("No model with the current feature schema is available; retrain before evaluation")

    # 1. Load held-out test normal samples (strictly unseen during train)
    test_normal_file = DATA_DIR / "synthetic_test_normal.json"
    if not test_normal_file.exists():
        print("Missing synthetic_test_normal.json! Run train.py first to create the split.")
        return

    with open(test_normal_file, "r", encoding="utf-8") as f:
        test_normal_samples = json.load(f)
    for sample in test_normal_samples:
        if "simulationSeed" in sample or "scenarioId" in sample:
            sample["dataSource"] = "SIMULATED"
        elif sample.get("dataSource") == "REAL":
            sample["dataSource"] = verified_source(sample, "real_normal.json")

    # 2. Load anomaly samples
    anomalies_file = DATA_DIR / "synthetic_anomalies.json"
    if not anomalies_file.exists():
        print("Missing synthetic_anomalies.json!")
        return

    with open(anomalies_file, "r", encoding="utf-8") as f:
        anomaly_samples = json.load(f)

    print(f"Evaluating {len(test_normal_samples)} held-out normal samples and {len(anomaly_samples)} anomaly samples...")

    # Group normal test samples by room to maintain historical rolling window
    room_groups = defaultdict(list)
    for s in test_normal_samples:
        if s.get("room_code") != "A101":
            continue
        room_groups[(s["room_code"], s.get("dataSource", "SIMULATED"))].append(s)

    # Buckets for separate evaluation: REAL (A101) vs SIMULATED (others)
    real_y_true, real_y_pred = [], []
    sim_y_true, sim_y_pred = [], []

    # 1. Evaluate Normal Test Samples with rolling historical context
    for (room_code, data_source), room_samples in room_groups.items():
        room_samples.sort(key=lambda x: x["timestamp"])
        is_real = data_source == "REAL"

        for i, sample in enumerate(room_samples):
            # Preceding samples in test set form the history
            history_samples = room_samples[max(0, i - 168):i]
            history_samples.reverse()
            history_payload = [
                HistoryItem(
                    timestamp=h["timestamp"],
                    consumptionKwh=h["reading"]["consumptionKwh"],
                    peakPowerW=h["reading"]["peakPowerW"],
                    consumptionLiters=h["reading"]["consumptionLiters"],
                    avgFlowRateLpm=h["reading"]["avgFlowRateLpm"],
                )
                for h in history_samples
            ]

            req = AnomalyPredictRequest(
                reading=ReadingPayload(**sample["reading"]),
                history=history_payload,
                masterContext=MasterContext(
                    roomCode=room_code,
                    occupantsCount=sample.get("occupantsCount", 4),
                ),
            )
            res = service.predict(req)
            pred = 1 if res.isAnomaly else 0

            if is_real:
                real_y_true.append(0)
                real_y_pred.append(pred)
            else:
                sim_y_true.append(0)
                sim_y_pred.append(pred)

    # 2. Evaluate Anomaly Samples
    anomaly_breakdown = {}
    for sample in anomaly_samples:
        room_code = sample.get("room_code", "A101")
        if room_code != "A101":
            continue
        # This file contains injected scenarios, never measured hardware anomalies.
        is_real = False

        req = AnomalyPredictRequest(
            reading=ReadingPayload(**sample["reading"]),
            history=[], # Standalone anomaly scenarios
            masterContext=MasterContext(
                roomCode=room_code,
                occupantsCount=sample.get("occupantsCount", 4),
            ),
        )
        res = service.predict(req)
        pred = 1 if res.isAnomaly else 0

        if is_real:
            real_y_true.append(1)
            real_y_pred.append(pred)
        else:
            sim_y_true.append(1)
            sim_y_pred.append(pred)

        atype = sample.get("anomaly_type", "UNKNOWN")
        if atype not in anomaly_breakdown:
            anomaly_breakdown[atype] = {"total": 0, "detected": 0}
        anomaly_breakdown[atype]["total"] += 1
        if pred == 1:
            anomaly_breakdown[atype]["detected"] += 1

    # Output TWO Separate Metric Tables
    if real_y_true:
        calculate_metrics(real_y_true, real_y_pred, label="Real Hardware Benchmark (Room A101 / ESP32_IOT_01)")
    else:
        print("REAL benchmark unavailable: no verified held-out A101 measurements.")
    calculate_metrics(sim_y_true, sim_y_pred, label="Simulated A101 Scenarios")

    # Overall Breakdown by Anomaly Scenario
    print("-------------------------------------------------------")
    print(" DETECTION RECALL BY SCENARIO TYPE:")
    print("-------------------------------------------------------")
    for atype, stats in anomaly_breakdown.items():
        recall = (stats["detected"] / stats["total"]) * 100 if stats["total"] > 0 else 0
        print(f" • {atype:<30}: {stats['detected']}/{stats['total']} ({recall:.1f}%)")
    print("=======================================================\n")


if __name__ == "__main__":
    evaluate()
