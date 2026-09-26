"""Isolation Forest Training Script for IoT Telemetry Risk Models.

Trains Isolation Forest strictly on clean normal data with an 80/20 train/test split.
Guarantees zero data leakage by saving held-out test data to data/iot/synthetic_test_normal.json.
Generates model registry metadata in models/model_manifest.json with SHA256 checksums.
"""

import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from app.modules.anomaly.feature_builder import (
    ELECTRICITY_FEATURE_NAMES, WATER_FEATURE_NAMES, build_feature_vectors,
)
from app.modules.anomaly.schemas import ReadingPayload, HistoryItem, MasterContext
from scripts.iot.provenance import verified_source

DATA_DIR = PROJECT_ROOT / "data" / "iot"
MODELS_DIR = PROJECT_ROOT / "app" / "modules" / "anomaly" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def calculate_sha256(filepath: Path) -> str:
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha.update(chunk)
    return sha.hexdigest()


def load_and_split_data():
    """Loads normal telemetry and creates a strict 80/20 chronological train/test split per room."""
    data = []

    synthetic_file = DATA_DIR / "synthetic_normal.json"
    if synthetic_file.exists():
        with open(synthetic_file, "r", encoding="utf-8") as f:
            samples = json.load(f)
            for sample in samples:
                sample["dataSource"] = verified_source(sample, synthetic_file.name)
                data.append(sample)
            print(f"Loaded {len(samples)} total samples from synthetic_normal.json")

    real_file = DATA_DIR / "real_normal.json"
    if real_file.exists():
        with open(real_file, "r", encoding="utf-8") as f:
            samples = json.load(f)
            try:
                for sample in samples:
                    sample["dataSource"] = verified_source(sample, real_file.name)
            except ValueError as exc:
                print(f"WARNING: {exc}; ignoring the entire real export")
            else:
                data.extend(samples)
                print(f"Loaded {len(samples)} verified REAL samples from real_normal.json")

    # Proof-of-concept model is room-specific; other rooms need a separate profile/model.
    clean_normal = [d for d in data if d.get("room_code") == "A101" and not d.get("is_anomaly", False)]
    print(f"Total clean normal samples: {len(clean_normal)}")

    # Group chronologically by room
    room_groups = defaultdict(list)
    for s in clean_normal:
        room_groups[(s["room_code"], s.get("dataSource", "SIMULATED"))].append(s)

    train_data = []
    test_data = []

    for (_room_code, _data_source), room_samples in room_groups.items():
        room_samples.sort(key=lambda x: x["timestamp"])
        split_idx = int(len(room_samples) * 0.80)
        train_data.extend(room_samples[:split_idx])
        test_data.extend(room_samples[split_idx:])

    # Save held-out test data to prevent data leakage during evaluation
    test_file = DATA_DIR / "synthetic_test_normal.json"
    with open(test_file, "w", encoding="utf-8") as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)

    print(f"Train split: {len(train_data)} samples | Test held-out split: {len(test_data)} samples")
    print(f"Saved held-out test partition to: {test_file}")
    return train_data


def train():
    samples = load_and_split_data()
    if not samples:
        print("No training data found! Run synthetic_generator.py first.")
        return

    room_groups = defaultdict(list)
    for s in samples:
        room_groups[(s["room_code"], s.get("dataSource", "SIMULATED"))].append(s)

    elec_vectors = []
    water_vectors = []

    for (room_code, _data_source), room_samples in room_groups.items():
        room_samples.sort(key=lambda x: x["timestamp"])

        for i, sample in enumerate(room_samples):
            reading_dict = sample["reading"]
            reading_payload = ReadingPayload(**reading_dict)

            # Build history list from preceding samples up to 168 hours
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

            master_ctx = MasterContext(
                roomCode=room_code,
                occupantsCount=sample.get("occupantsCount", 4),
            )

            elec_vec, water_vec, _ = build_feature_vectors(
                reading_payload, history_payload, master_ctx
            )
            elec_vectors.append(elec_vec)
            water_vectors.append(water_vec)

    X_elec = np.array(elec_vectors, dtype=np.float32)
    X_water = np.array(water_vectors, dtype=np.float32)

    print(f"\nTraining Electricity Isolation Forest on shape {X_elec.shape}...")
    elec_model = Pipeline([
        ("scaler", RobustScaler()),
        ("isolation_forest", IsolationForest(
            n_estimators=100,
            max_samples="auto",
            contamination=0.01,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    elec_model.fit(X_elec)
    elec_model_path = MODELS_DIR / "isolation_forest_electricity.joblib"
    joblib.dump(elec_model, elec_model_path)
    elec_sha = calculate_sha256(elec_model_path)
    print(f"Saved Electricity Model to: {elec_model_path} (SHA256: {elec_sha[:16]}...)")

    print(f"\nTraining Water Isolation Forest on shape {X_water.shape}...")
    water_model = Pipeline([
        ("scaler", RobustScaler()),
        ("isolation_forest", IsolationForest(
            n_estimators=100,
            max_samples="auto",
            contamination=0.01,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    water_model.fit(X_water)
    water_model_path = MODELS_DIR / "isolation_forest_water.joblib"
    joblib.dump(water_model, water_model_path)
    water_sha = calculate_sha256(water_model_path)
    print(f"Saved Water Model to: {water_model_path} (SHA256: {water_sha[:16]}...)")

    # Generate Model Manifest & Registry
    manifest = {
        "model_version": "v1.2.0-iforest",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "train_samples_count": len(samples),
        "random_seed": 42,
        "contamination": 0.01,
        "features": {
            "electricity": ELECTRICITY_FEATURE_NAMES,
            "water": WATER_FEATURE_NAMES,
        },
        "artifacts": {
            "isolation_forest_electricity": {
                "file": "isolation_forest_electricity.joblib",
                "sha256": elec_sha,
                "input_dim": X_elec.shape[1]
            },
            "isolation_forest_water": {
                "file": "isolation_forest_water.joblib",
                "sha256": water_sha,
                "input_dim": X_water.shape[1]
            }
        }
    }

    manifest_path = MODELS_DIR / "model_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Generated Model Manifest: {manifest_path}")
    print("\nTraining and registry packaging completed successfully!")


if __name__ == "__main__":
    train()
