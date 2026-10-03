"""Đọc telemetry REAL bình thường từ MongoDB của IoT service để train lại model.

Chỉ lấy bản ghi từ thiết bị thật (không phải ``SIM_``), đã chấm rủi ro thấp, cảm biến đọc tốt,
khoảng đo đầy đủ và có số người cư trú. Lưu ý: việc chọn "bình thường" dựa trên điểm rủi ro của
hệ thống hiện tại, nên sự cố chưa được phát hiện vẫn có thể lọt vào dữ liệu train.
"""

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from pymongo import MongoClient

from app.modules.anomaly.training.provenance import verified_source

VN_ZONE = ZoneInfo("Asia/Ho_Chi_Minh")
TELEMETRY_COLLECTION = "iot_hourly_telemetry"
READING_FIELDS = {
    "electricity": (
        "consumptionKwh",
        "peakPowerW",
        "avgPowerW",
        "minVoltageV",
        "avgVoltageV",
        "maxCurrentA",
    ),
    "water": (
        "consumptionM3",
        "consumptionLiters",
        "activeMinutes",
        "avgFlowRateLpm",
        "peakFlowRateLpm",
    ),
}
DEFAULTS = {"minVoltageV": 220.0, "avgVoltageV": 220.0}


def normal_real_query(room_code: str | None = None) -> dict[str, Any]:
    query: dict[str, Any] = {
        "dataSource": "REAL",
        "deviceId": {"$not": {"$regex": "^SIM_"}},
        "occupantsCount": {"$type": "int"},
        "riskProcessing.status": "PROCESSED",
        "riskProcessing.finalRiskScore": {"$lt": 0.50},
        "sensorReadOk": True,
        "qualityFlags": {"$nin": ["PARTIAL_INTERVAL", "LONG_INTERVAL"]},
    }
    if room_code:
        query["roomCode"] = room_code.upper()
    return query


def to_sample(document: dict[str, Any]) -> dict[str, Any]:
    """Đổi một ``HourlyTelemetryDocument`` thành mẫu train có ``reading`` như IoT gửi sang AI."""
    timestamp = document["timestamp"]
    if not isinstance(timestamp, datetime):
        timestamp = datetime.fromisoformat(str(timestamp))
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=ZoneInfo("UTC"))
    local_end = timestamp.astimezone(VN_ZONE)
    reading: dict[str, Any] = {}
    for section, fields in READING_FIELDS.items():
        values = document.get(section) or {}
        for field in fields:
            value = values.get(field)
            reading[field] = float(value) if value is not None else DEFAULTS.get(field, 0.0)
    reading["activeMinutes"] = min(60.0, reading["activeMinutes"])
    reading.update(
        hourOfDay=local_end.hour,
        dayOfWeek=local_end.isoweekday(),
        isWeekend=local_end.isoweekday() >= 6,
        timestamp=timestamp.isoformat(),
    )
    return {
        "room_code": document["roomCode"],
        "deviceId": document["deviceId"],
        "dataSource": "REAL",
        "timestamp": timestamp.isoformat(),
        "occupantsCount": int(document["occupantsCount"]),
        "schemaVersion": document.get("schemaVersion", "1.0.0"),
        "is_anomaly": False,
        "reading": reading,
    }


def fetch_real_samples(
    mongodb_uri: str, database: str, room_code: str | None = None
) -> list[dict[str, Any]]:
    client: MongoClient[dict[str, Any]] = MongoClient(mongodb_uri, serverSelectionTimeoutMS=5000)
    try:
        collection = client[database][TELEMETRY_COLLECTION]
        documents = collection.find(normal_real_query(room_code)).sort("timestamp", 1)
        samples = [to_sample(document) for document in documents]
    finally:
        client.close()
    for sample in samples:
        verified_source(sample, "iot_hourly_telemetry")
    return samples
