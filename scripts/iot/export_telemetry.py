"""Export clean real telemetry from MongoDB for model retraining.

Implements Section 9.1 of IOT_AI_RISK_MODEL_PLAN.md:
Extracts normal real telemetry (risk_score < 0.50) from MongoDB collection `iot_hourly_telemetry`
and exports to Parquet (`real_normal.parquet`) and JSON (`real_normal.json`),
generating a comprehensive `dataset_manifest.json` with cryptographic SHA-256 checksums.
"""

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
from pymongo import MongoClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "iot"
DATA_DIR.mkdir(parents=True, exist_ok=True)

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB = os.getenv("MONGODB_DATABASE", "smart_dormitory_management_system")


def compute_sha256(filepath: Path) -> str:
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()


def export_clean_real_telemetry(room_code: str = "A101"):
    print(f"Connecting to MongoDB at {MONGODB_URI}...")
    clean_records = []
    try:
        client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=2000)
        db = client.get_default_database(default=MONGODB_DB)
        collection = db["iot_hourly_telemetry"]

        query = {
            "roomCode": room_code.upper(),
            "dataSource": "REAL",
            "deviceId": "ESP32_IOT_01",
            "riskProcessing.status": "PROCESSED",
            "riskProcessing.finalRiskScore": {"$lt": 0.50},
            "sensorReadOk": True,
            "qualityFlags": {"$nin": ["PARTIAL_INTERVAL", "LONG_INTERVAL"]},
        }

        docs = list(collection.find(query).sort("timestamp", 1))
        print(f"Found {len(docs)} clean normal records for room {room_code} in MongoDB.")

        for d in docs:
            elec = d.get("electricity", {}) or {}
            water = d.get("water", {}) or {}

            clean_records.append(
                {
                    "room_code": d.get("roomCode"),
                    "deviceId": d.get("deviceId"),
                    "dataSource": "REAL",
                    "occupantsCount": d.get("occupantsCount", 0),
                    "schemaVersion": d.get("schemaVersion", "1.0.0"),
                    "timestamp": d.get("timestamp").isoformat() if hasattr(d.get("timestamp"), "isoformat") else str(d.get("timestamp")),
                    "is_anomaly": False,
                    "consumptionKwh": float(elec.get("consumptionKwh", 0.0)),
                    "peakPowerW": float(elec.get("peakPowerW", 0.0)),
                    "avgPowerW": float(elec.get("avgPowerW", 0.0)),
                    "minVoltageV": float(elec.get("minVoltageV", 220.0)),
                    "avgVoltageV": float(elec.get("avgVoltageV", 220.0)),
                    "maxCurrentA": float(elec.get("maxCurrentA", 0.0)),
                    "consumptionM3": float(water.get("consumptionM3", 0.0)),
                    "consumptionLiters": float(water.get("consumptionLiters", 0.0)),
                    "activeMinutes": float(water.get("activeMinutes", 0.0)),
                    "avgFlowRateLpm": float(water.get("avgFlowRateLpm", 0.0)),
                    "peakFlowRateLpm": float(water.get("peakFlowRateLpm", 0.0)),
                }
            )
    except Exception as e:
        raise RuntimeError("Cannot export verified REAL telemetry from MongoDB") from e

    if not clean_records:
        print("No verified REAL A101 telemetry found; existing exports were not changed.")
        return

    # Convert to DataFrame
    df = pd.DataFrame(clean_records)

    # 1. Save JSON
    json_path = DATA_DIR / "real_normal.json"
    training_records = []
    for row in clean_records:
        local_time = datetime.fromisoformat(row["timestamp"]).astimezone(ZoneInfo("Asia/Ho_Chi_Minh"))
        training_records.append({
            "room_code": row["room_code"],
            "deviceId": row["deviceId"],
            "dataSource": "REAL",
            "timestamp": row["timestamp"],
            "occupantsCount": row["occupantsCount"],
            "schemaVersion": row["schemaVersion"],
            "is_anomaly": False,
            "reading": {
                **{name: row[name] for name in (
                    "consumptionKwh", "peakPowerW", "avgPowerW", "minVoltageV",
                    "avgVoltageV", "maxCurrentA", "consumptionM3", "consumptionLiters",
                    "activeMinutes", "avgFlowRateLpm", "peakFlowRateLpm")},
                "hourOfDay": local_time.hour,
                "dayOfWeek": local_time.isoweekday(),
                "isWeekend": local_time.isoweekday() >= 6,
            },
        })
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(training_records, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(clean_records)} records to JSON: {json_path}")

    # 2. Save Parquet
    parquet_path = DATA_DIR / "real_normal.parquet"
    df.to_parquet(parquet_path, engine="pyarrow", index=False)
    print(f"Saved {len(clean_records)} records to Parquet: {parquet_path}")

    # 3. Export all synthetic dataset to parquet as well for enterprise analytics
    synthetic_path = DATA_DIR / "synthetic_normal.json"
    if synthetic_path.exists():
        with open(synthetic_path, "r", encoding="utf-8") as f:
            all_synthetic = json.load(f)
        flattened_all = []
        for d in all_synthetic:
            r = d.get("reading", {})
            flattened_all.append(
                {
                    "room_code": d.get("room_code"),
                    "deviceId": d.get("deviceId", "ESP32_IOT_01"),
                    "dataSource": "SIMULATED",
                    "simulationSeed": d.get("simulationSeed"),
                    "timestamp": d.get("timestamp"),
                    "is_anomaly": False,
                    "consumptionKwh": float(r.get("consumptionKwh", 0.0)),
                    "peakPowerW": float(r.get("peakPowerW", 0.0)),
                    "avgPowerW": float(r.get("avgPowerW", 0.0)),
                    "minVoltageV": float(r.get("minVoltageV", 220.0)),
                    "avgVoltageV": float(r.get("avgVoltageV", 220.0)),
                    "maxCurrentA": float(r.get("maxCurrentA", 0.0)),
                    "consumptionM3": float(r.get("consumptionM3", 0.0)),
                    "consumptionLiters": float(r.get("consumptionLiters", 0.0)),
                    "activeMinutes": float(r.get("activeMinutes", 0.0)),
                    "avgFlowRateLpm": float(r.get("avgFlowRateLpm", 0.0)),
                    "peakFlowRateLpm": float(r.get("peakFlowRateLpm", 0.0)),
                }
            )
        all_df = pd.DataFrame(flattened_all)
        telemetry_parquet = DATA_DIR / "telemetry_export.parquet"
        all_df.to_parquet(telemetry_parquet, engine="pyarrow", index=False)
        print(f"Saved complete telemetry catalog ({len(flattened_all)} records) to: {telemetry_parquet}")

    # 4. Generate dataset_manifest.json
    manifest = {
        "schemaVersion": "1.0.0",
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "totalRecords": len(clean_records),
        "targetRoom": room_code,
        "format": "parquet + json",
        "files": {
            "real_normal_json": {
                "path": str(json_path.name),
                "records": len(clean_records),
                "sha256": compute_sha256(json_path),
                "sizeBytes": json_path.stat().st_size,
            },
            "real_normal_parquet": {
                "path": str(parquet_path.name),
                "records": len(df),
                "sha256": compute_sha256(parquet_path),
                "sizeBytes": parquet_path.stat().st_size,
            },
        },
        "columns": list(df.columns),
        "summary": {
            "minTimestamp": str(df["timestamp"].min()),
            "maxTimestamp": str(df["timestamp"].max()),
            "meanElectricityKwh": float(df["consumptionKwh"].mean()),
            "meanWaterLiters": float(df["consumptionLiters"].mean()),
        },
    }

    manifest_path = DATA_DIR / "dataset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Generated Dataset Manifest with SHA256 at: {manifest_path}")


if __name__ == "__main__":
    export_clean_real_telemetry()
